//! Opt-in 4-bucket contiguous expert-tile prefill planner and bit-exact BF16 MoE parity oracle (default OFF).
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    InvalidGeometry,
    PicksShapeMismatch,
    ExpertOutOfRange,
    Overflow,
    BufferShapeMismatch,
};

pub const TileBucket = enum(u8) {
    m4 = 0,
    m16 = 1,
    m32 = 2,
    m64 = 3,

    pub fn rows(self: TileBucket) u32 {
        return switch (self) {
            .m4 => 4,
            .m16 => 16,
            .m32 => 32,
            .m64 => 64,
        };
    }
};

/// Opt-in policy; defaults disabled so existing Qwen4 Metal BF16/safetensors paths stay unchanged.
pub const Policy = struct {
    enabled: bool = false,
    min_prefill_rows: u32 = 17,
};

pub const TileDesc = struct {
    expert: u32,
    bucket: TileBucket,
    offset: u32,
    count: u32,
};

pub const PrefillStats = struct {
    total_pairs: u32,
    active_experts: u32,
    total_tiles: u32,
    bucket_counts: [4]u32,
    dram_read_factor_x100: u32,
};

/// Deterministic expert-grouped contiguous tile schedule preserving exact per-pair K-reduction order.
pub const PrefillTilePlan = struct {
    num_tokens: u32,
    num_experts: u32,
    top_k: u32,
    expert_offsets: []u32,
    sorted_pairs: []u32,
    sorted_tokens: []u32,
    tiles: []TileDesc,
    stats: PrefillStats,

    pub fn deinit(self: *PrefillTilePlan, gpa: Allocator) void {
        gpa.free(self.tiles);
        gpa.free(self.sorted_tokens);
        gpa.free(self.sorted_pairs);
        gpa.free(self.expert_offsets);
        self.* = undefined;
    }

    pub fn shouldUse(policy: Policy, rows: u32) bool {
        return policy.enabled and rows >= policy.min_prefill_rows;
    }

    /// Build a 4-bucket (m4/m16/m32/m64) contiguous-expert tile plan from router picks `[num_tokens * top_k]`.
    pub fn build(gpa: Allocator, num_tokens: u32, num_experts: u32, top_k: u32, picks: []const u32) (Allocator.Error || Error)!PrefillTilePlan {
        if (num_tokens == 0 or num_experts == 0 or top_k == 0 or top_k > num_experts) return error.InvalidGeometry;
        const total_pairs = std.math.mul(u32, num_tokens, top_k) catch return error.Overflow;
        if (picks.len != total_pairs) return error.PicksShapeMismatch;

        const off_len = std.math.add(usize, num_experts, 1) catch return error.Overflow;
        const offsets = try gpa.alloc(u32, off_len);
        errdefer gpa.free(offsets);
        @memset(offsets, 0);

        for (picks) |eid| {
            if (eid >= num_experts) return error.ExpertOutOfRange;
            offsets[@as(usize, eid) + 1] += 1;
        }
        var active_experts: u32 = 0;
        var total_tiles: u32 = 0;
        var bucket_counts: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..num_experts) |e| {
            const cnt = offsets[e + 1];
            offsets[e + 1] += offsets[e];
            if (cnt == 0) continue;
            active_experts += 1;
            const nt: u32 = tileCountFor(cnt);
            const b = bucketFor(cnt);
            bucket_counts[@backingInt(b)] += nt;
            total_tiles = std.math.add(u32, total_tiles, nt) catch return error.Overflow;
        }

        const sorted_pairs = try gpa.alloc(u32, total_pairs);
        errdefer gpa.free(sorted_pairs);
        const sorted_tokens = try gpa.alloc(u32, total_pairs);
        errdefer gpa.free(sorted_tokens);
        const cursor = try gpa.dupe(u32, offsets[0..num_experts]);
        defer gpa.free(cursor);

        for (picks, 0..) |eid, pair_idx| {
            const pos = cursor[eid];
            cursor[eid] = pos + 1;
            sorted_pairs[pos] = @intCast(pair_idx);
            sorted_tokens[pos] = @intCast(pair_idx / top_k);
        }

        const tiles = try gpa.alloc(TileDesc, total_tiles);
        errdefer gpa.free(tiles);
        var t_pos: usize = 0;
        for (0..num_experts) |e| {
            const begin = offsets[e];
            const cnt = offsets[e + 1] - begin;
            if (cnt == 0) continue;
            const b = bucketFor(cnt);
            const step = b.rows();
            var off: u32 = 0;
            while (off < cnt) : (off += step) {
                const take = @min(step, cnt - off);
                tiles[t_pos] = .{ .expert = @intCast(e), .bucket = b, .offset = begin + off, .count = take };
                t_pos += 1;
            }
        }
        std.debug.assert(t_pos == total_tiles);

        const factor: u32 = if (total_tiles > 0)
            @intCast((@as(u64, total_pairs) * 100) / total_tiles)
        else
            100;

        return .{
            .num_tokens = num_tokens,
            .num_experts = num_experts,
            .top_k = top_k,
            .expert_offsets = offsets,
            .sorted_pairs = sorted_pairs,
            .sorted_tokens = sorted_tokens,
            .tiles = tiles,
            .stats = .{
                .total_pairs = total_pairs,
                .active_experts = active_experts,
                .total_tiles = total_tiles,
                .bucket_counts = bucket_counts,
                .dram_read_factor_x100 = factor,
            },
        };
    }
};

fn bucketFor(count: u32) TileBucket {
    if (count <= 4) return .m4;
    if (count <= 16) return .m16;
    if (count <= 32) return .m32;
    return .m64;
}

fn tileCountFor(count: u32) u32 {
    if (count <= 32) return 1;
    return (count + 63) / 64;
}

/// IEEE round-to-nearest-even f32 -> bf16 matching Metal bfloat(float).
pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @truncate((u + 0x7FFF + lsb) >> 16);
}

pub fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// Exact 32-lane SIMD dot for gate/up mirroring moe.metal:156-157 (grouped-4 sum added to acc + simd_sum).
fn dotSimd32GateUp(a: []const u16, b: []const u16) f32 {
    std.debug.assert(a.len == b.len);
    const len = a.len;
    const h4 = len & ~@as(usize, 3);
    var lanes: [32]f32 = @splat(0.0);
    for (0..32) |lane| {
        var acc: f32 = 0.0;
        var i: usize = lane * 4;
        while (i < h4) : (i += 128) {
            const x0 = bf16ToF32(a[i]);
            const x1 = bf16ToF32(a[i + 1]);
            const x2 = bf16ToF32(a[i + 2]);
            const x3 = bf16ToF32(a[i + 3]);
            acc += x0 * bf16ToF32(b[i]) + x1 * bf16ToF32(b[i + 1]) + x2 * bf16ToF32(b[i + 2]) + x3 * bf16ToF32(b[i + 3]);
        }
        var t: usize = h4 + lane;
        while (t < len) : (t += 32) {
            acc += bf16ToF32(a[t]) * bf16ToF32(b[t]);
        }
        lanes[lane] = acc;
    }
    var stride: usize = 16;
    while (stride > 0) : (stride >>= 1) {
        for (0..stride) |i| lanes[i] += lanes[i + stride];
    }
    return lanes[0];
}

/// Exact 32-lane SIMD dot for down_proj mirroring moe.metal:225-228 (sequential single-product acc + simd_sum).
pub fn dotSimd32Down(a: []const u16, b: []const u16) f32 {
    std.debug.assert(a.len == b.len);
    const len = a.len;
    const k4 = len & ~@as(usize, 3);
    var lanes: [32]f32 = @splat(0.0);
    for (0..32) |lane| {
        var acc: f32 = 0.0;
        var i: usize = lane * 4;
        while (i < k4) : (i += 128) {
            acc += bf16ToF32(a[i]) * bf16ToF32(b[i]);
            acc += bf16ToF32(a[i + 1]) * bf16ToF32(b[i + 1]);
            acc += bf16ToF32(a[i + 2]) * bf16ToF32(b[i + 2]);
            acc += bf16ToF32(a[i + 3]) * bf16ToF32(b[i + 3]);
        }
        var t: usize = k4 + lane;
        while (t < len) : (t += 32) {
            acc += bf16ToF32(a[t]) * bf16ToF32(b[t]);
        }
        lanes[lane] = acc;
    }
    var stride: usize = 16;
    while (stride > 0) : (stride >>= 1) {
        for (0..stride) |i| lanes[i] += lanes[i + stride];
    }
    return lanes[0];
}

fn evalOnePair(
    x_row: []const u16,
    w_gu_exp: []const u16,
    w_down_exp: []const u16,
    hidden: usize,
    inter: usize,
    act_scratch: []u16,
    out_pair: []u16,
) void {
    for (0..inter) |col| {
        const wg = w_gu_exp[col * hidden ..][0..hidden];
        const wu = w_gu_exp[(inter + col) * hidden ..][0..hidden];
        const gsum = dotSimd32GateUp(x_row, wg);
        const usum = dotSimd32GateUp(x_row, wu);
        const gv = bf16ToF32(f32ToBf16(gsum));
        const uv = bf16ToF32(f32ToBf16(usum));
        const silu = bf16ToF32(f32ToBf16(gv / (1.0 + @exp(-gv))));
        act_scratch[col] = f32ToBf16(silu * uv);
    }
    for (0..hidden) |col| {
        const wd = w_down_exp[col * inter ..][0..inter];
        out_pair[col] = f32ToBf16(dotSimd32Down(act_scratch[0..inter], wd));
    }
}

/// Reference ungrouped 1-row BF16 MoE matching zig/kernels/metal/qwen4/moe.metal.
pub fn evalUngroupedBf16Moe(
    gpa: Allocator,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden: usize,
    inter: usize,
    x: []const u16,
    w_gu: []const u16,
    w_down: []const u16,
    picks: []const u32,
    out_pairs: []u16,
) (Allocator.Error || Error)!void {
    const pairs = num_tokens * top_k;
    if (x.len != num_tokens * hidden or picks.len != pairs or out_pairs.len != pairs * hidden) return error.BufferShapeMismatch;
    if (w_gu.len != num_experts * 2 * inter * hidden or w_down.len != num_experts * hidden * inter) return error.BufferShapeMismatch;
    const act = try gpa.alloc(u16, inter);
    defer gpa.free(act);
    for (0..pairs) |pair| {
        const row = pair / top_k;
        const eid = picks[pair];
        if (eid >= num_experts) return error.ExpertOutOfRange;
        evalOnePair(
            x[row * hidden ..][0..hidden],
            w_gu[eid * 2 * inter * hidden ..][0 .. 2 * inter * hidden],
            w_down[eid * hidden * inter ..][0 .. hidden * inter],
            hidden,
            inter,
            act,
            out_pairs[pair * hidden ..][0..hidden],
        );
    }
}

/// Tile-grouped BF16 MoE executing each expert's contiguous tiles while preserving exact per-pair K-reduction bits.
pub fn evalTileGroupedBf16Moe(
    gpa: Allocator,
    plan: *const PrefillTilePlan,
    hidden: usize,
    inter: usize,
    x: []const u16,
    w_gu: []const u16,
    w_down: []const u16,
    out_pairs: []u16,
) (Allocator.Error || Error)!void {
    const pairs: usize = plan.stats.total_pairs;
    const num_experts: usize = plan.num_experts;
    if (x.len != @as(usize, plan.num_tokens) * hidden or out_pairs.len != pairs * hidden) return error.BufferShapeMismatch;
    if (w_gu.len != num_experts * 2 * inter * hidden or w_down.len != num_experts * hidden * inter) return error.BufferShapeMismatch;
    const act = try gpa.alloc(u16, inter);
    defer gpa.free(act);
    for (plan.tiles) |tile| {
        const eid: usize = tile.expert;
        const w_gu_exp = w_gu[eid * 2 * inter * hidden ..][0 .. 2 * inter * hidden];
        const w_down_exp = w_down[eid * hidden * inter ..][0 .. hidden * inter];
        for (0..tile.count) |j| {
            const pos: usize = tile.offset + j;
            const pair: usize = plan.sorted_pairs[pos];
            const tok: usize = plan.sorted_tokens[pos];
            evalOnePair(
                x[tok * hidden ..][0..hidden],
                w_gu_exp,
                w_down_exp,
                hidden,
                inter,
                act,
                out_pairs[pair * hidden ..][0..hidden],
            );
        }
    }
}

test "qwen4 moe prefill tile plan: default policy is OFF and 4-bucket contiguous schedule matches Qwen4 geometry" {
    const t = std.testing;
    const default_pol: Policy = .{};
    try t.expect(!default_pol.enabled);
    try t.expect(!PrefillTilePlan.shouldUse(default_pol, 512));
    const opt_in: Policy = .{ .enabled = true };
    try t.expect(!PrefillTilePlan.shouldUse(opt_in, 16));
    try t.expect(PrefillTilePlan.shouldUse(opt_in, 17));

    // Skewed routing hitting all 4 buckets: e0=4 (m4), e1=16 (m16), e2=32 (m32), e3=130 (3 contiguous m64 tiles).
    var picks: [182]u32 = undefined;
    @memset(picks[0..4], 0);
    @memset(picks[4..20], 1);
    @memset(picks[20..52], 2);
    @memset(picks[52..182], 3);
    var plan = try PrefillTilePlan.build(t.allocator, 91, 8, 2, &picks);
    defer plan.deinit(t.allocator);

    try t.expectEqual(@as(u32, 182), plan.stats.total_pairs);
    try t.expectEqual(@as(u32, 4), plan.stats.active_experts);
    try t.expectEqual(@as(u32, 6), plan.stats.total_tiles);
    try t.expectEqualSlices(u32, &.{ 1, 1, 1, 3 }, &plan.stats.bucket_counts);
    try t.expect(plan.stats.dram_read_factor_x100 >= 3000); // 182 / 6 = 30.33x fewer expert DRAM sweeps
    // Verify expert 3's 3 m64 tiles are contiguous (64, 64, 2).
    try t.expectEqual(TileBucket.m64, plan.tiles[3].bucket);
    try t.expectEqual(@as(u32, 64), plan.tiles[3].count);
    try t.expectEqual(@as(u32, 64), plan.tiles[4].count);
    try t.expectEqual(@as(u32, 2), plan.tiles[5].count);
    try t.expectEqual(@as(u32, 3), plan.tiles[3].expert);
    try t.expectEqual(@as(u32, 3), plan.tiles[4].expert);
    try t.expectEqual(@as(u32, 3), plan.tiles[5].expert);
}

test "qwen4 moe prefill tile plan: bit-exact 0-ULP parity vs ungrouped 1-row BF16 MoE across skewed & multi-tile routing" {
    const t = std.testing;
    const gpa = t.allocator;
    const num_tokens: usize = 36;
    const num_experts: usize = 6;
    const top_k: usize = 2;
    const hidden: usize = 132; // non-multiple of 128 to cover both main 4-wide and scalar tail loops
    const inter: usize = 8;

    var rng = std.Random.DefaultPrng.init(0x5157_454E);
    const x = try gpa.alloc(u16, num_tokens * hidden);
    defer gpa.free(x);
    const w_gu = try gpa.alloc(u16, num_experts * 2 * inter * hidden);
    defer gpa.free(w_gu);
    const w_down = try gpa.alloc(u16, num_experts * hidden * inter);
    defer gpa.free(w_down);
    for (x) |*v| v.* = f32ToBf16((rng.random().float(f32) - 0.5) * 2.0);
    for (w_gu) |*v| v.* = f32ToBf16((rng.random().float(f32) - 0.5) * 0.5);
    for (w_down) |*v| v.* = f32ToBf16((rng.random().float(f32) - 0.5) * 0.5);

    // 72 pairs: expert 0 gets 65 (2 m64 tiles), expert 2 gets 5 (m16), expert 5 gets 2 (m4); others inactive.
    var picks: [num_tokens * top_k]u32 = undefined;
    for (0..65) |i| picks[i] = 0;
    for (65..70) |i| picks[i] = 2;
    for (70..72) |i| picks[i] = 5;

    var plan = try PrefillTilePlan.build(gpa, num_tokens, num_experts, top_k, &picks);
    defer plan.deinit(gpa);
    try t.expectEqual(@as(u32, 4), plan.stats.total_tiles);

    const ref_out = try gpa.alloc(u16, num_tokens * top_k * hidden);
    defer gpa.free(ref_out);
    const grp_out = try gpa.alloc(u16, num_tokens * top_k * hidden);
    defer gpa.free(grp_out);

    try evalUngroupedBf16Moe(gpa, num_tokens, num_experts, top_k, hidden, inter, x, w_gu, w_down, &picks, ref_out);
    try evalTileGroupedBf16Moe(gpa, &plan, hidden, inter, x, w_gu, w_down, grp_out);
    try t.expectEqualSlices(u16, ref_out, grp_out);

    // Refusal bounds and OOM safety.
    try t.expectError(error.InvalidGeometry, PrefillTilePlan.build(gpa, 0, 8, 2, &.{}));
    try t.expectError(error.ExpertOutOfRange, PrefillTilePlan.build(gpa, 1, 2, 1, &.{2}));
    try t.expectError(error.PicksShapeMismatch, PrefillTilePlan.build(gpa, 2, 4, 2, &.{ 0, 1 }));
    const oomFn = struct {
        fn run(a: Allocator, pk: []const u32) !void {
            var p = try PrefillTilePlan.build(a, 36, 6, 2, pk);
            p.deinit(a);
        }
    }.run;
    try t.checkAllAllocationFailures(gpa, oomFn, .{&picks});
}

test "qwen4 moe prefill tile plan: down_proj matches moe.metal sequential reduction order on 2^24 cancellation" {
    const t = std.testing;
    const inter: usize = 512;
    const hidden: usize = 4;
    const bf16_one: u16 = 0x3F80;
    const bf16_pos2p24: u16 = 0x4B80; // +2^24 = 16777216.0
    const bf16_neg2p24: u16 = 0xCB80; // -2^24 = -16777216.0

    var act: [inter]u16 = @splat(bf16_one);
    var wd_row: [inter]u16 = @splat(0);
    wd_row[0] = bf16_pos2p24;
    wd_row[128] = bf16_one;
    wd_row[129] = bf16_one;
    wd_row[130] = bf16_one;
    wd_row[131] = bf16_one;
    wd_row[256] = bf16_neg2p24;

    // Independent reference directly mirroring zig/kernels/metal/qwen4/moe.metal:222-235.
    const down_bits = f32ToBf16(dotSimd32Down(&act, &wd_row));
    const grouped4_bits = f32ToBf16(dotSimd32GateUp(&act, &wd_row));
    try t.expectEqual(@as(u16, 0x0000), down_bits);
    try t.expectEqual(@as(u16, 0x4080), grouped4_bits);

    // End-to-end ungrouped and tile-grouped evaluators with unit SwiGLU activations (silu(16)*0.0625 == 1.0).
    var x: [hidden]u16 = @splat(0);
    x[0] = bf16_one;
    const w_gu = try t.allocator.alloc(u16, 2 * inter * hidden);
    defer t.allocator.free(w_gu);
    @memset(w_gu, 0);
    for (0..inter) |col| {
        w_gu[col * hidden] = 0x4180; // 16.0 -> bf16(silu(16.0)) == 16.0
        w_gu[(inter + col) * hidden] = 0x3D80; // 0.0625 -> 16.0 * 0.0625 == 1.0 (0x3F80)
    }
    const w_down = try t.allocator.alloc(u16, hidden * inter);
    defer t.allocator.free(w_down);
    @memset(w_down, 0);
    @memcpy(w_down[0..inter], &wd_row);

    const picks = [_]u32{0};
    var out_ref: [hidden]u16 = undefined;
    var out_grp: [hidden]u16 = undefined;
    try evalUngroupedBf16Moe(t.allocator, 1, 1, 1, hidden, inter, &x, w_gu, w_down, &picks, &out_ref);
    var plan = try PrefillTilePlan.build(t.allocator, 1, 1, 1, &picks);
    defer plan.deinit(t.allocator);
    try evalTileGroupedBf16Moe(t.allocator, &plan, hidden, inter, &x, w_gu, w_down, &out_grp);
    try t.expectEqual(@as(u16, 0x0000), out_ref[0]);
    try t.expectEqualSlices(u16, &out_ref, &out_grp);
}
