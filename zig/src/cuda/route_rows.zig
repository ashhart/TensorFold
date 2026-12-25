//! route_rows.cu for every CUDA family: router logits on mma tiles and softmax top-k rows, a row's bits its own.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// Logits a top-k row reads at most (the kernel's NT * MOST) and picks it keeps (its scratch).
pub const most_experts = 1024;
pub const most_picks = 128;
/// tf_route_topk_warp's: 16 logits a lane, a lane a pick.
pub const warp_experts = 512;
pub const warp_picks = 32;

/// Warp top-k launch when experts <= warp_experts and top_k <= warp_picks, else block launch; identical bits.
pub const TopkKernel = enum { block, warp };
pub fn topkKernel(experts: usize, top_k: usize) TopkKernel {
    return if (experts <= warp_experts and top_k <= warp_picks) .warp else .block;
}

/// tf_route_logits' staged rows (16 inputs and 32 experts, padded by 8): two stages of 128, or three of 256.
pub const many_shared: u32 = 2 * 48 * (128 + 8) * 2;
pub const few_shared: u32 = 3 * 48 * (256 + 8) * 2;
/// tf_route_logits_w1's: 16 inputs and 8 experts, three stages of 256 (38,016 B -> 2 CTAs/SM, 4x CTAs on small M).
pub const w1_shared: u32 = 3 * 24 * (256 + 8) * 2;
/// tf_route_logits_eb2_k256's: 16 inputs and 8-row W slot (2 active experts), two stages of 256 (25,344 B, SK=1).
pub const eb2_k256_shared: u32 = 2 * 24 * (256 + 8) * 2;
/// tf_route_logits_eb4_k128's: 16 inputs and 8-row W slot (4 active experts), three stages of 128 (19,584 B, SK=1).
pub const eb4_k128_shared: u32 = 3 * 24 * (128 + 8) * 2;
/// tf_route_logits_wide's: 128 inputs and 64 experts, two stages of 64.
pub const wide_shared: u32 = 2 * 192 * (64 + 8) * 2;
/// tf_route_logits_topk_bm128's: max(2 * (128+264) * 40 * 2, 64 * 260 * 4) = 66,560 B.
pub const fused_bm128_shared: u32 = 64 * 260 * 4;
/// tf_route_logits_m32's: 32 inputs and 16 experts, two stages of 512 (99,840 B <= 99 KiB).
pub const mid32_shared: u32 = 2 * 48 * (512 + 8) * 2;
/// tf_route_logits_m64's: 64 inputs and 16 experts, two stages of 256 (84,480 B <= 99 KiB).
pub const mid64_shared: u32 = 2 * 80 * (256 + 8) * 2;
/// tf_route_logits_slice's: its input rows (at most 8) and 8 expert rows over all of d, 8 apart.
pub fn sliceShared(rows: usize, d: usize) usize {
    const r: usize = if (rows < 8) rows else 8;
    return (r + 8) * (d + 8) * 2;
}
/// Shared bytes for tf_route_fused_decode and tf_route_fused_decode_v2: all-K sliceShared or 8x32 u64 top-k scratch.
pub fn fusedShared(rows: usize, d: usize) usize {
    return @max(@as(usize, 8 * 32 * 8), sliceShared(rows, d));
}
/// tf_route_fused_decode's arrival counters (two 128-byte lines for up to 16 rows in 8-row tiles), zero at rest.
pub const arrive_bytes: usize = 2 * 32 * 4;
/// The most it is given: 99 KiB, every recorded SM's opt-in limit (d up to 3160).
pub const slice_most: u32 = 99 * 1024;
/// Dynamic shared ceiling for tf_route_fused_decode (leaves 16 B for static arrival flag inside 99 KiB).
pub const fused_most: u32 = slice_most - 16;
/// Whether tf_route_fused_decode handles this decode router shape.
pub fn canFuse(rows: usize, d: usize, experts: usize, top_k: usize) bool {
    return rows > 0 and rows <= 16 and experts > 0 and experts <= warp_experts and top_k > 0 and top_k <= warp_picks and
        top_k <= experts and d % 16 == 0 and fusedShared(rows, d) <= fused_most;
}
/// rows x experts threshold where tf_route_logits_wide beats 32-expert tiles (identical sums).
pub const wide_from = 1 << 18;

pub const RouteRows = struct {
    mod: Module,
    sm: u32 = 0,
    pdl: bool = false,
    slice_limit: u32 = slice_most,
    has_mid32: bool = true,
    logits_fn: Function,
    few_fn: Function,
    w1_fn: Function,
    eb2_k256_fn: Function,
    eb4_k128_fn: Function,
    wide_fn: Function,
    mid32_fn: Function,
    mid64_fn: Function,
    slice_fn: Function,
    fused_fn: Function,
    fused_v2_fn: Function,
    topk_fn: Function,
    topk_warp_fn: Function,
    topk_warp_ep_fn: Function,
    topk_plan_r8_fn: Function,
    logits_topk_bm128_fn: Function,

    pub fn load(d: *const Driver) !RouteRows {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.route_rows);
        errdefer mod.unload();
        const cap = try d.currentCapability();
        const slice_limit: u32 = if (cap < 80) 96 * 1024 else slice_most;
        const fused_limit: u32 = slice_limit - 16;
        const has_mid32 = cap >= 80;
        const r: RouteRows = .{
            .mod = mod,
            .sm = cap,
            .slice_limit = slice_limit,
            .has_mid32 = has_mid32,
            .logits_fn = try mod.function("tf_route_logits"),
            .few_fn = try mod.function("tf_route_logits_few"),
            .w1_fn = try mod.function("tf_route_logits_w1"),
            .eb2_k256_fn = try mod.function("tf_route_logits_eb2_k256"),
            .eb4_k128_fn = try mod.function("tf_route_logits_eb4_k128"),
            .wide_fn = try mod.function("tf_route_logits_wide"),
            .mid32_fn = try mod.function("tf_route_logits_m32"),
            .mid64_fn = try mod.function("tf_route_logits_m64"),
            .slice_fn = try mod.function("tf_route_logits_slice"),
            .fused_fn = try mod.function("tf_route_fused_decode"),
            .fused_v2_fn = try mod.function("tf_route_fused_decode_v2"),
            .topk_fn = try mod.function("tf_route_topk"),
            .topk_warp_fn = try mod.function("tf_route_topk_warp"),
            .topk_warp_ep_fn = try mod.function("tf_route_topk_warp_ep"),
            .topk_plan_r8_fn = try mod.function("tf_route_topk_plan_r8"),
            .logits_topk_bm128_fn = try mod.function("tf_route_logits_topk_bm128"),
        };
        try r.few_fn.allowDynamicShared(few_shared);
        try r.wide_fn.allowDynamicShared(wide_shared);
        if (has_mid32) try r.mid32_fn.allowDynamicShared(mid32_shared);
        try r.mid64_fn.allowDynamicShared(mid64_shared);
        try r.slice_fn.allowDynamicShared(slice_limit);
        try r.fused_fn.allowDynamicShared(fused_limit);
        try r.fused_v2_fn.allowDynamicShared(fused_limit);
        try r.logits_topk_bm128_fn.allowDynamicShared(fused_bm128_shared);
        return r;
    }

    pub fn unload(g: *RouteRows) void {
        g.mod.unload();
    }

    /// Router logits using mid-batch 32x16 / 64x16 tiles for 17..128 rows (exact K-ascending MMA order).
    pub fn logitsMid(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, out: u64, rows: usize, d: usize, e: usize) !void {
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (rows == 0 or e == 0) return;
        if (rows > 16 and rows <= 128 and rows * e < wide_from) {
            var a: launch_.Args = .{};
            a.add(x);
            a.add(@as(i32, @intCast(x_ld)));
            a.add(w);
            a.add(out);
            for ([_]usize{ rows, d, e }) |v| a.add(@as(i32, @intCast(v)));
            if (rows <= 64) {
                if (g.has_mid32) return launch_.launch(g.mid32_fn, .{ .grid = .{ .x = @intCast((rows + 31) / 32), .y = @intCast((e + 15) / 16), .z = 1 }, .block = .{ .x = 256 }, .shared = mid32_shared }, s, &a);
            } else {
                return launch_.launch(g.mid64_fn, .{ .grid = .{ .x = @intCast((rows + 63) / 64), .y = @intCast((e + 15) / 16), .z = 1 }, .block = .{ .x = 256 }, .shared = mid64_shared }, s, &a);
            }
        }
        return g.logits(s, x, x_ld, w, out, rows, d, e);
    }

    /// out [rows, e] fp32 = x [rows, d] (bf16, x_ld apart) times w [e, d] bf16 transposed; d % 16 == 0, 16-byte rows.
    pub fn logits(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, out: u64, rows: usize, d: usize, e: usize) !void {
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (rows == 0 or e == 0) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_ld)));
        a.add(w);
        a.add(out);
        for ([_]usize{ rows, d, e }) |v| a.add(@as(i32, @intCast(v)));
        // sm_121 (GB10): split expert blocks to 2 or 4 experts/CTA with weight-first PDL (exact SK=1 sums).
        if (g.sm == 121) {
            if (rows <= 8) {
                try launch_.launch(g.eb2_k256_fn, .{ .pdl = g.pdl, .grid = .{ .x = 1, .y = @intCast((e + 1) / 2), .z = 1 }, .block = .{ .x = 32 }, .shared = eb2_k256_shared }, s, &a);
                return;
            }
            if (rows <= 32) {
                try launch_.launch(g.eb4_k128_fn, .{ .pdl = g.pdl, .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast((e + 3) / 4), .z = 1 }, .block = .{ .x = 32 }, .shared = eb4_k128_shared }, s, &a);
                return;
            }
        }
        // up to 16 rows: 8 experts and 8 input rows a CTA, the whole K slice in flight (the same sums)
        if (rows <= 16 and sliceShared(rows, d) <= g.slice_limit) {
            try launch_.launch(g.slice_fn, .{ .grid = .{ .x = @intCast((rows + 7) / 8), .y = @intCast((e + 7) / 8), .z = 1 }, .block = .{ .x = 128 }, .shared = @intCast(sliceShared(rows, d)) }, s, &a);
            return;
        }
        // up to 16 rows past the slice's shared bytes: deeper staging (the same sums)
        const few = rows <= 16;
        if (rows * e >= wide_from) {
            // 128 rows and 64 experts a block (the same sums); x walks the expert blocks: a row tile's run together
            try launch_.launch(g.wide_fn, .{ .pdl = g.pdl, .grid = .{ .x = @intCast((e + 63) / 64), .y = @intCast((rows + 127) / 128), .z = 1 }, .block = .{ .x = 256 }, .shared = wide_shared }, s, &a);
            return;
        }
        try launch_.launch(if (few) g.few_fn else g.logits_fn, .{ .pdl = g.pdl, .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast((e + 31) / 32), .z = 1 }, .block = .{ .x = 128 }, .shared = if (few) few_shared else many_shared }, s, &a);
    }

    /// Each row's top_k of its first `experts` logits into picks and weights [rows, slots]; `shared`: slot top_k too.
    pub fn topk(g: *const RouteRows, s: Stream, l: u64, ld: usize, experts: usize, top_k: usize, picks: u64, wts: u64, slots: usize, rows: usize, shared: bool) !void {
        return g.topkOn(topkKernel(experts, top_k), s, l, ld, experts, top_k, picks, wts, slots, rows, shared);
    }

    /// topk() on the launch named (a check compares the two).
    pub fn topkOn(g: *const RouteRows, which: TopkKernel, s: Stream, l: u64, ld: usize, experts: usize, top_k: usize, picks: u64, wts: u64, slots: usize, rows: usize, shared: bool) !void {
        const need = experts + @intFromBool(shared);
        if (experts > most_experts or top_k == 0 or top_k > most_picks or top_k > experts or slots < top_k + @intFromBool(shared) or ld < need) return error.RowShape;
        if (which == .warp and (experts > warp_experts or top_k > warp_picks)) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        a.add(l);
        for ([_]usize{ ld, experts, top_k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(picks);
        a.add(wts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intFromBool(shared)));
        if (which == .block) return launch_.launch(g.topk_fn, .{ .pdl = g.pdl, .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
        a.add(@as(i32, @intCast(rows)));
        try launch_.launch(g.topk_warp_fn, .{ .grid = .{ .x = @intCast((rows + 3) / 4), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Warp top-k with fused strided EP pick remap into `picks_ep` (when non-zero); same bits as `topk` + `ep_picks`.
    pub fn topkEp(g: *const RouteRows, s: Stream, l: u64, ld: usize, experts: usize, top_k: usize, picks: u64, wts: u64, slots: usize, rows: usize, shared: bool, picks_ep: u64, ep_first: usize, ep_stride: usize, ep_local: usize) !void {
        const need = experts + @intFromBool(shared);
        if (experts > warp_experts or top_k == 0 or top_k > warp_picks or top_k > experts or slots < top_k + @intFromBool(shared) or ld < need) return error.RowShape;
        if (picks_ep != 0 and ep_stride == 0) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        a.add(l);
        for ([_]usize{ ld, experts, top_k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(picks);
        a.add(wts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intFromBool(shared)));
        a.add(@as(i32, @intCast(rows)));
        a.add(picks_ep);
        a.add(@as(i32, @intCast(ep_first)));
        a.add(@as(i32, @intCast(if (picks_ep != 0) ep_stride else 1)));
        a.add(@as(i32, @intCast(ep_local)));
        try launch_.launch(g.topk_warp_ep_fn, .{ .grid = .{ .x = @intCast((rows + 3) / 4), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Decode router logits + softmax top-k + optional strided EP remap in one launch (`arrive` zero at rest).
    pub fn fusedDecode(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, out: u64, rows: usize, d: usize, e: usize, experts: usize, top_k: usize, picks: u64, wts: u64, slots: usize, shared: bool, picks_ep: u64, ep_first: usize, ep_stride: usize, ep_local: usize, arrive: u64) !void {
        const need = experts + @intFromBool(shared);
        if (!canFuse(rows, d, experts, top_k) or fusedShared(rows, d) > g.slice_limit - 16 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0 or e < need or slots < top_k + @intFromBool(shared) or arrive == 0) return error.RowShape;
        if (picks_ep != 0 and ep_stride == 0) return error.RowShape;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_ld)));
        a.add(w);
        a.add(out);
        for ([_]usize{ rows, d, e, experts, top_k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(picks);
        a.add(wts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intFromBool(shared)));
        a.add(picks_ep);
        a.add(@as(i32, @intCast(ep_first)));
        a.add(@as(i32, @intCast(if (picks_ep != 0) ep_stride else 1)));
        a.add(@as(i32, @intCast(ep_local)));
        a.add(arrive);
        const fn_ = g.fused_v2_fn;
        try launch_.launch(fn_, .{ .grid = .{ .x = @intCast((rows + 7) / 8), .y = @intCast((e + 7) / 8), .z = 1 }, .block = .{ .x = 256 }, .shared = @intCast(fusedShared(rows, d)) }, s, &a);
    }

    /// Fused top-k + grouped MoE plan for <=8 rows, <=256 experts, <=8 top_k (shared slot omitted from plan).
    pub fn topkPlanR8(g: *const RouteRows, s: Stream, l: u64, ld: usize, experts: usize, top_k: usize, rows: usize, slots: usize, picks: u64, wts: u64, members: u64, items: u64, counts: u64) !void {
        if (rows == 0 or rows > 8 or experts == 0 or experts > 256 or top_k == 0 or top_k > 8 or top_k > experts or slots != top_k + 1 or ld < experts + 1) return error.RowShape;
        var a: launch_.Args = .{};
        a.add(l);
        for ([_]usize{ ld, experts, top_k, rows, slots }) |v| a.add(@as(i32, @intCast(v)));
        for ([_]u64{ picks, wts, members, items, counts }) |v| a.add(v);
        try launch_.launch(g.topk_plan_r8_fn, .{ .pdl = g.pdl, .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Single-read fused router logits + top-k for prompt passes (rows >= 256, d % 32 == 0, experts <= 256).
    pub fn logitsTopkBm128(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, picks: u64, wts: u64, rows: usize, d: usize, experts: usize, top_k: usize, slots: usize, shared: bool) !bool {
        if (rows < 256 or d == 0 or d % 32 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return false;
        if (experts == 0 or experts > 256 or top_k == 0 or top_k > 8 or top_k > experts or slots < top_k + @intFromBool(shared)) return false;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_ld)));
        a.add(w);
        a.add(picks);
        a.add(wts);
        for ([_]usize{ rows, d, experts, top_k, slots }) |v| a.add(@as(i32, @intCast(v)));
        a.add(@as(i32, @intFromBool(shared)));
        try launch_.launch(g.logits_topk_bm128_fn, .{ .grid = .{ .x = @intCast((rows + 127) / 128), .y = 1, .z = 1 }, .block = .{ .x = 512 }, .shared = fused_bm128_shared }, s, &a);
        return true;
    }
};

test "sm_121a router shared memory budgets fit opt-in and standard limits" {
    try std.testing.expectEqual(@as(u32, 38_016), w1_shared);
    try std.testing.expectEqual(@as(u32, 25_344), eb2_k256_shared);
    try std.testing.expectEqual(@as(u32, 19_584), eb4_k128_shared);
    try std.testing.expectEqual(@as(u32, 66_560), fused_bm128_shared);
    try std.testing.expect(w1_shared <= 48 * 1024);
    try std.testing.expect(eb2_k256_shared <= 48 * 1024);
    try std.testing.expect(eb4_k128_shared <= 48 * 1024);
    try std.testing.expect(fused_bm128_shared <= slice_most);
}

test "the top-k scratch holds a 512-expert router's ten picks" {
    try std.testing.expect(most_experts >= 513 and most_picks >= 11);
}

test "the slice kernel's shared bytes at Flash Next's router: one row, eight, and sixteen (two row tiles of eight)" {
    try std.testing.expectEqual(@as(usize, 9 * 2568 * 2), sliceShared(1, 2560));
    try std.testing.expectEqual(@as(usize, 16 * 2568 * 2), sliceShared(8, 2560));
    try std.testing.expectEqual(@as(usize, 16 * 2568 * 2), sliceShared(16, 2560));
}

test "sliceShared matches kernel (xr + EB) * (D + 8) * 2 layout at boundary shapes and respects slice_most" {
    const t = std.testing;
    for ([_]usize{ 2560, 3160 }) |d| {
        for ([_]usize{ 1, 8, 16 }) |rows| {
            const r: usize = @min(rows, 8);
            const expected = (r + 8) * (d + 8) * 2;
            const bytes = sliceShared(rows, d);
            try t.expectEqual(expected, bytes);
            try t.expect(bytes <= slice_most);
        }
    }
    // At d=3160, 8/16-row tiles hit exact 99 KiB ceiling; d=3168 exceeds slice_most and fused rejects d=3160.
    try t.expectEqual(@as(usize, slice_most), sliceShared(8, 3160));
    try t.expectEqual(@as(usize, slice_most), sliceShared(16, 3160));
    try t.expect(sliceShared(8, 3168) > slice_most);
    try t.expect(canFuse(7, 3168, 512, 10));
    try t.expect(canFuse(8, 3152, 512, 10));
    try t.expect(!canFuse(8, 3160, 512, 10));
    try t.expect(!canFuse(8, 3168, 512, 10));
}
