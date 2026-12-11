//! Two-Mac uneven TP and draft/loop policy for GLM-5.3 MLX 4-bit (#5921) via dyadic canon.reduce.
const std = @import("std");
const canon = @import("canon");
const mesh = @import("mesh");
const shard = mesh.shard;

pub const GlmDims = struct {
    heads: u32 = 64,
    routed_inter: u32 = 2048,
    shared_inter: u32 = 2048,
    dense_inter: u32 = 12288,
    unit: u32 = 64,
};

pub const max_cover = 16;

pub const RankPlan = struct {
    rank: u32,
    heads: shard.Range,
    routed_inter: shard.Range,
    shared_inter: shard.Range,
    dense_inter: shard.Range,
    routed_cover: [max_cover]canon.Range = @splat(.{}),
    routed_cover_len: usize = 0,

    pub fn routedIntervals(self: *const RankPlan) []const canon.Range {
        return self.routed_cover[0..self.routed_cover_len];
    }
};

pub const PairPlan = struct {
    dims: GlmDims,
    weights: [2]u64,
    ranks: [2]RankPlan,

    /// Plans 2-Mac even heads (32/32) and weighted intermediate channels with dyadic canon intervals.
    pub fn init(weights: [2]u64, dims: GlmDims) shard.WeightsError!PairPlan {
        const head_decl: shard.Decl = .{ .kind = .column, .unit = 1, .rule = .even };
        const inter_decl: shard.Decl = .{ .kind = .row, .unit = dims.unit };
        var ranks: [2]RankPlan = undefined;
        for (0..2) |r| {
            const g = mesh.tensorGroup(@intCast(r), 2);
            const heads = try shard.range(head_decl, dims.heads, g);
            const routed = try shard.rangeWeighted(inter_decl, dims.routed_inter, g, &weights);
            const shared = try shard.rangeWeighted(inter_decl, dims.shared_inter, g, &weights);
            const dense = try shard.rangeWeighted(inter_decl, dims.dense_inter, g, &weights);
            var cov: [max_cover]canon.Range = @splat(.{});
            const n = try shard.coverWeighted(inter_decl, dims.routed_inter, g, &weights, &cov);
            ranks[r] = .{
                .rank = @intCast(r),
                .heads = heads,
                .routed_inter = routed,
                .shared_inter = shared,
                .dense_inter = dense,
                .routed_cover = cov,
                .routed_cover_len = n,
            };
        }
        return .{ .dims = dims, .weights = weights, .ranks = ranks };
    }

    pub fn totalExchangedIntervals(self: *const PairPlan) usize {
        return self.ranks[0].routed_cover_len + self.ranks[1].routed_cover_len;
    }
};

pub const DraftMode = enum { none, mtp, dspark_mtp };

pub const PolicyError = error{
    NonCanonicalRankSum,
    LoopedInferenceUnsupported,
    PairDraftBatchingRequired,
    PairDraftPrefixReuseRequired,
    PairDraftLogprobsRequired,
};

pub const PairServePolicy = struct {
    draft: DraftMode = .mtp,
    rank_order_sum: bool = false,
    looped_adapter: ?[]const u8 = null,
    batch_streams: u32 = 4,
    prefix_reuse: bool = true,
    logprobs_supported: bool = true,
};

/// Enforces #5921 pair policy: canonical reductions, MTP default or opt-in DSpark+MTP, LoopCD+ refusal.
pub fn validatePolicy(p: PairServePolicy) PolicyError!void {
    if (p.rank_order_sum) return error.NonCanonicalRankSum;
    if (p.looped_adapter != null) return error.LoopedInferenceUnsupported;
    if (p.draft == .dspark_mtp) {
        if (p.batch_streams < 4) return error.PairDraftBatchingRequired;
        if (!p.prefix_reuse) return error.PairDraftPrefixReuseRequired;
        if (!p.logprobs_supported) return error.PairDraftLogprobsRequired;
    }
}

/// Evaluates canonical reduction across arbitrary uneven ranks from per-unit partials.
fn reduceFromUnits(
    a: std.mem.Allocator,
    units: u32,
    unit_partials: []const []const f32,
    weights: []const u64,
    out: []f32,
) !void {
    const world = weights.len;
    var ranges: [shard.max_world]canon.Range = undefined;
    canon.partition(units, weights, ranges[0..world]);
    var parts: std.ArrayList(canon.Part) = .empty;
    defer {
        for (parts.items) |pt| a.free(pt.data);
        parts.deinit(a);
    }
    var cov: [max_cover]canon.Range = undefined;
    for (0..world) |r| {
        const n = canon.cover(ranges[r], &cov);
        for (cov[0..n]) |iv| {
            const buf = try a.alloc(f32, out.len);
            for (buf, 0..) |*dst, col| {
                dst.* = canon.subtree(unit_partials[ranges[r].begin..ranges[r].end], ranges[r].begin, iv.begin, iv.end, col);
            }
            try parts.append(a, .{ .range = iv, .data = buf });
        }
    }
    if (!canon.tiles(units, parts.items)) return error.InvalidCanonicalTiling;
    canon.reduce(units, parts.items, out);
}

test "glm_ax pair 1152/896 uneven split produces 5 dyadic intervals and bit-exact 0-ULP reduction vs one Mac" {
    const a = std.testing.allocator;
    const plan = try PairPlan.init(.{ 9, 7 }, .{});
    try std.testing.expectEqual(shard.Range{ .lo = 0, .hi = 32 }, plan.ranks[0].heads);
    try std.testing.expectEqual(shard.Range{ .lo = 32, .hi = 64 }, plan.ranks[1].heads);
    try std.testing.expectEqual(shard.Range{ .lo = 0, .hi = 1152 }, plan.ranks[0].routed_inter);
    try std.testing.expectEqual(shard.Range{ .lo = 1152, .hi = 2048 }, plan.ranks[1].routed_inter);
    try std.testing.expectEqual(@as(usize, 5), plan.totalExchangedIntervals());

    // Build 32 unit partials (each 16 hidden outputs) with severe non-associative fp32 cancellation.
    const units: u32 = 32;
    const width: usize = 16;
    var backing: [units][width]f32 = undefined;
    var slices: [units][]const f32 = undefined;
    var prng = std.Random.DefaultPrng.init(5921);
    for (0..units) |u| {
        for (0..width) |c| {
            const base: f32 = switch (u) {
                0 => 16777216.0,
                17 => -16777216.0,
                18 => 0.125 * @as(f32, @floatFromInt(c + 1)),
                else => (prng.random().float(f32) - 0.5) * 4.0,
            };
            backing[u][c] = base;
        }
        slices[u] = &backing[u];
    }

    var solo: [width]f32 = undefined;
    try reduceFromUnits(a, units, &slices, &.{1}, &solo);

    // Every uneven split (1152/896, 1344/704, 1024/1024, 4-rank uneven) must equal solo bit-for-bit.
    const weight_sets = [_][]const u64{
        &.{ 9, 7 },
        &.{ 2, 1 },
        &.{ 1, 1 },
        &.{ 5, 3, 2, 2 },
    };
    for (weight_sets) |ws| {
        var got: [width]f32 = undefined;
        try reduceFromUnits(a, units, &slices, ws, &got);
        for (solo, got) |want_v, got_v| {
            try std.testing.expectEqual(@as(u32, @bitCast(want_v)), @as(u32, @bitCast(got_v)));
        }
    }

    // Planted control: naive rank-order (sum rank 0 then add rank 1) on 1152/896 drifts from solo.
    var naive: [width]f32 = undefined;
    for (0..width) |c| {
        var r0: f32 = 0;
        for (0..18) |u| r0 += backing[u][c];
        var r1: f32 = 0;
        for (18..32) |u| r1 += backing[u][c];
        naive[c] = r0 + r1;
    }
    var diffs: usize = 0;
    for (solo, naive) |want_v, bad_v| {
        if (@as(u32, @bitCast(want_v)) != @as(u32, @bitCast(bad_v))) diffs += 1;
    }
    try std.testing.expect(diffs > 0);
}

test "glm_ax pair policy: MTP default, validated DSpark+MTP opt-in, and named LoopCD+ refusal" {
    try validatePolicy(.{});
    try validatePolicy(.{ .draft = .dspark_mtp, .batch_streams = 4, .prefix_reuse = true, .logprobs_supported = true });
    try std.testing.expectError(error.NonCanonicalRankSum, validatePolicy(.{ .rank_order_sum = true }));
    try std.testing.expectError(error.LoopedInferenceUnsupported, validatePolicy(.{ .looped_adapter = "loopcd.safetensors" }));
    try std.testing.expectError(error.PairDraftBatchingRequired, validatePolicy(.{ .draft = .dspark_mtp, .batch_streams = 2 }));
    try std.testing.expectError(error.PairDraftPrefixReuseRequired, validatePolicy(.{ .draft = .dspark_mtp, .prefix_reuse = false }));
    try std.testing.expectError(error.PairDraftLogprobsRequired, validatePolicy(.{ .draft = .dspark_mtp, .logprobs_supported = false }));
}
