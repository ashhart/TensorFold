//! Two-Mac uneven split (176/80 experts) and split-invariant canonical reduction for Ergo (#5951).
const std = @import("std");
const canon = @import("canon");
const Config = @import("config.zig").Config;

pub const max_cover = 16;

pub const RankShare = struct {
    rank: u32,
    q_heads: canon.Range,
    kv_heads: canon.Range,
    experts: canon.Range,
    expert_cover: [max_cover]canon.Range = @splat(.{}),
    expert_cover_len: usize = 0,

    pub fn expertIntervals(self: *const RankShare) []const canon.Range {
        return self.expert_cover[0..self.expert_cover_len];
    }
};

pub const PairPlan = struct {
    weights: [2]u64,
    ranks: [2]RankShare,

    pub fn init(cfg: Config, weights: [2]u64) !PairPlan {
        try cfg.validate();
        if (weights[0] == 0 or weights[1] == 0) return error.BadErgoPairWeights;
        if (cfg.heads % 2 != 0 or cfg.kv_heads % 2 != 0) return error.BadErgoHeads;
        var exp_ranges: [2]canon.Range = undefined;
        canon.partition(cfg.experts, &weights, &exp_ranges);
        if (exp_ranges[0].len() == 0 or exp_ranges[1].len() == 0) return error.EmptyExpertShare;
        var ranks: [2]RankShare = undefined;
        const q_half = cfg.heads / 2;
        const kv_half = cfg.kv_heads / 2;
        for (0..2) |r| {
            var cov: [max_cover]canon.Range = @splat(.{});
            const n = canon.cover(exp_ranges[r], &cov);
            ranks[r] = .{
                .rank = @intCast(r),
                .q_heads = .{ .begin = @intCast(r * q_half), .end = @intCast((r + 1) * q_half) },
                .kv_heads = .{ .begin = @intCast(r * kv_half), .end = @intCast((r + 1) * kv_half) },
                .experts = exp_ranges[r],
                .expert_cover = cov,
                .expert_cover_len = n,
            };
        }
        return .{ .weights = weights, .ranks = ranks };
    }

    pub fn totalExpertIntervals(self: *const PairPlan) usize {
        return self.ranks[0].expert_cover_len + self.ranks[1].expert_cover_len;
    }
};

/// Synthetic-only admission guard, not a served admission: the sample geometry's estimate refuses one host by name.
pub fn checkAdmission(cfg: Config, host_ram_bytes: []const u64) !void {
    try cfg.validate();
    if (host_ram_bytes.len == 0) return error.NoHostsAvailable;
    const need = cfg.estimatedWeightBytes();
    var total_usable: u128 = 0;
    for (host_ram_bytes) |ram| total_usable += (ram * 3) / 4;
    if (host_ram_bytes.len == 1 and total_usable < need) return error.ErgoRequiresPair;
    if (total_usable < need) return error.InsufficientPairMemory;
}

/// Reduces per-expert weighted outputs across arbitrary rank splits in canonical binary-tree order over [0, experts).
pub fn reduceExpertsCanonical(
    a: std.mem.Allocator,
    experts: u32,
    expert_outputs: []const []const f32,
    weights: []const u64,
    out: []f32,
) !void {
    if (!std.math.isPowerOfTwo(experts) or expert_outputs.len != experts) return error.BadErgoExperts;
    const world = weights.len;
    var ranges: [256]canon.Range = undefined;
    canon.partition(experts, weights, ranges[0..world]);
    var parts: std.ArrayList(canon.Part) = .empty;
    defer {
        for (parts.items) |p| a.free(p.data);
        parts.deinit(a);
    }
    var cov: [max_cover]canon.Range = undefined;
    for (0..world) |r| {
        const n = canon.cover(ranges[r], &cov);
        for (cov[0..n]) |iv| {
            const buf = try a.alloc(f32, out.len);
            for (buf, 0..) |*dst, col| {
                dst.* = canon.subtree(expert_outputs[ranges[r].begin..ranges[r].end], ranges[r].begin, iv.begin, iv.end, col);
            }
            try parts.append(a, .{ .range = iv, .data = buf });
        }
    }
    if (!canon.tiles(experts, parts.items)) return error.InvalidCanonicalTiling;
    canon.reduce(experts, parts.items, out);
}

test "ergo 176/80 pair split tiles 256 experts in 5 dyadic intervals and stays 0-ULP split-invariant" {
    const a = std.testing.allocator;
    const cfg = Config{};
    // 11:5 weights yield exact 176 / 80 expert split on a 512 GB + 256 GB M5 Ultra pair.
    const plan = try PairPlan.init(cfg, .{ 11, 5 });
    try std.testing.expectEqual(canon.Range{ .begin = 0, .end = 176 }, plan.ranks[0].experts);
    try std.testing.expectEqual(canon.Range{ .begin = 176, .end = 256 }, plan.ranks[1].experts);
    try std.testing.expectEqual(canon.Range{ .begin = 0, .end = 32 }, plan.ranks[0].q_heads);
    try std.testing.expectEqual(canon.Range{ .begin = 32, .end = 64 }, plan.ranks[1].q_heads);
    try std.testing.expectEqual(canon.Range{ .begin = 0, .end = 4 }, plan.ranks[0].kv_heads);
    try std.testing.expectEqual(canon.Range{ .begin = 4, .end = 8 }, plan.ranks[1].kv_heads);
    try std.testing.expectEqual(@as(usize, 5), plan.totalExpertIntervals());

    // Build sparse top-8 active expert outputs over 256 experts with severe fp32 cancellation across split boundary.
    const experts: u32 = 256;
    const width: usize = 16;
    var backing: [experts][width]f32 = @splat(@splat(0.0));
    var slices: [experts][]const f32 = undefined;
    const active = [_]struct { id: u32, scale: f32 }{
        .{ .id = 3, .scale = 16777216.0 },
        .{ .id = 41, .scale = 1.75 },
        .{ .id = 127, .scale = -0.375 },
        .{ .id = 175, .scale = -16777216.0 },
        .{ .id = 176, .scale = 0.125 },
        .{ .id = 191, .scale = 2.5 },
        .{ .id = 210, .scale = -1.25 },
        .{ .id = 254, .scale = 0.0625 },
    };
    for (active) |e| {
        for (0..width) |c| backing[e.id][c] = e.scale * (if (e.id == 3 or e.id == 175) 1.0 else @as(f32, @floatFromInt(c + 1)));
    }
    for (0..experts) |e| slices[e] = &backing[e];

    var ref_solo: [width]f32 = undefined;
    try reduceExpertsCanonical(a, experts, &slices, &.{1}, &ref_solo);

    // 176/80, 128/128, 192/64, and 4-rank uneven splits must all match solo bit-for-bit (0 ULP).
    for ([_][]const u64{ &.{ 11, 5 }, &.{ 1, 1 }, &.{ 3, 1 }, &.{ 3, 2, 2, 1 } }) |ws| {
        var got: [width]f32 = undefined;
        try reduceExpertsCanonical(a, experts, &slices, ws, &got);
        for (ref_solo, got) |want_v, got_v| {
            try std.testing.expectEqual(@as(u32, @bitCast(want_v)), @as(u32, @bitCast(got_v)));
        }
    }

    // Planted control: naive rank-order sum (rank 0 [0..176) + rank 1 [176..256)) drifts from 128/128!
    var naive_176: [width]f32 = undefined;
    var naive_128: [width]f32 = undefined;
    for (0..width) |c| {
        var a0: f32 = 0;
        for (0..176) |e| a0 += backing[e][c];
        var a1: f32 = 0;
        for (176..256) |e| a1 += backing[e][c];
        naive_176[c] = a0 + a1;
        var b0: f32 = 0;
        for (0..128) |e| b0 += backing[e][c];
        var b1: f32 = 0;
        for (128..256) |e| b1 += backing[e][c];
        naive_128[c] = b0 + b1;
    }
    var diffs: usize = 0;
    for (naive_176, naive_128) |x, y| {
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) diffs += 1;
    }
    try std.testing.expect(diffs > 0);
}

test "ergo admission: single 512 GiB Mac refuses by name; 512 + 256 GiB pair fits" {
    const gib: u64 = 1 << 30;
    const cfg = Config{};
    try std.testing.expectError(error.ErgoRequiresPair, checkAdmission(cfg, &.{512 * gib}));
    try std.testing.expectError(error.InsufficientPairMemory, checkAdmission(cfg, &.{ 256 * gib, 256 * gib }));
    // 512 + 256 GiB pair yields 576 GiB usable (>= ~570 GiB footprint) and passes admission.
    try checkAdmission(cfg, &.{ 512 * gib, 256 * gib });
}
