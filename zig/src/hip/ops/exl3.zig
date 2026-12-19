//! EXL3 products: a trellis projection (rot_in, then the linear), a routed stack's pairs, a checkpoint's fp16 linears.
const t = @import("types.zig");
const quant = @import("core").quant;
const launch = @import("../launches/exl3.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const fp8 = @import("../launches/exl3_fp8.zig");
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;

const most_yz = @import("../launch.zig").most_yz;

const PrefillPath = enum { default, w4a8, fp8 };

/// Opt-in dense EXL3 prefill selector; default-off switches, decode calls, short prompts, or non-BF16 stay on default.
pub fn prefillPath(prefill: bool, m: usize, x_kind: t.Kind, f32_out: bool, int8_mode: w4a8.Mode, fp8_mode: fp8.Mode) PrefillPath {
    if (!prefill or m < 16 or x_kind != .bf16) return .default;
    if (int8_mode == .on) return .w4a8;
    if (fp8_mode == .on or (fp8_mode == .dense and !f32_out)) return .fp8;
    return .default;
}

/// matmul(x, proj) on a trellis matrix: fp32 when `f32_out` (or x is fp16), else x's kind rounded once.
pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or h.experts != 1 or proj.partial or h.mul24 or h.packed_nb) return error.BadShape;
    const k: usize = proj.k;
    const n: usize = proj.n;
    const kind: t.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const st = launch.stored(h.trellis, h.halves, n);
    switch (prefillPath(o.prefill, m, x.kind, f32_out, o.l.exl3_int8, o.l.exl3_fp8_mode)) {
        .w4a8 => {
            const xq = try o.arena.take(m * k);
            const xsc = try o.arena.of(f32, m);
            const xsm = try o.arena.of(f32, m);
            const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
            _ = try w4a8.rotInGroupSubMs(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = .{ h.suh, 0, 0, 0 },
                .xq = .{ xq, 0, 0, 0 },
                .x_scale = .{ xsc, 0, 0, 0 },
                .x_sum = .{ xsm, 0, 0, 0 },
                .count = 1,
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, o.stream);
            _ = try w4a8.denseSubMs(o.l, h.halves, .{
                .mat = .{ .xq = xq, .x_scale = xsc, .x_sum = xsm, .t = st.words, .stride_k = @intCast(st.stride_k), .stride_nb = @intCast(st.stride_nb), .svh = h.svh, .y = out.ptr, .y_kind = @backingInt(kind), .n = @intCast(n) },
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
                .m_count = @intCast(m),
                .nb0 = 0,
            }, o.stream);
            return out;
        },
        .fp8 => {
            const xh8 = try o.arena.take(m * k);
            const xa = try o.arena.of(f32, (k / 128) * m);
            const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
            try fp8.rotInGroup(o.l, .{
                .x = x.ptr,
                .x_kind = @backingInt(x.kind),
                .suh = .{ h.suh, 0, 0, 0 },
                .xh_fp8 = .{ xh8, 0, 0, 0 },
                .xa_blk = .{ xa, 0, 0, 0 },
                .count = 1,
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
            }, m, o.stream);
            _ = try fp8.denseSubMs(o.l, h.halves, .{
                .mat = .{ .xh_fp8 = xh8, .xa_blk = xa, .t = st.words, .stride_k = @intCast(st.stride_k), .stride_nb = @intCast(st.stride_nb), .svh = h.svh, .y = out.ptr, .y_kind = @backingInt(kind), .n = @intCast(n) },
                .m = @intCast(m),
                .k = @intCast(k),
                .m0 = 0,
                .m_count = @intCast(m),
                .nb0 = 0,
            }, o.stream);
            return out;
        },
        .default => {},
    }
    const xh = try o.arena.take(m * k * 2);
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    try launch.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, m, k, o.stream);
    try launch.linear(o.l, xh, st, h.svh, out.ptr, @backingInt(kind), m, k, n, o.stream);
    if (f32_out or kind == x.kind or x.kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = x.kind };
    try o.cast(out, narrow, m * n);
    return narrow;
}

/// Each pair's product by its expert of a stack (`ids` int32 a pair, 0: expert 0 alone), fp32 at `y_stride` a row.
pub fn routed(o: Ops, x: Tensor, x_div: usize, proj: Projection, ids: u64, pairs: usize, y: u64, y_stride: usize) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    const k: usize = proj.k;
    if (x_div == 0 or h.mul24 or h.packed_nb) return error.BadShape;
    const xh = try o.arena.take(pairs * k * 2);
    // a pair a grid row: slabs within the grid's y limit, whole input rows each so p / x_div stays the slab's
    const step = slab(x_div);
    var p0: usize = 0;
    while (p0 < pairs) : (p0 += step) {
        const r: launch.Route = .{ .ids = slabIds(ids, p0), .experts = h.experts, .pairs = @min(step, pairs - p0) };
        const at = xh + p0 * k * 2;
        try launch.rotInRouted(o.l, x.ptr + p0 / x_div * k * x.kind.size(), @backingInt(x.kind), x_div, h.suh, r, at, k, o.stream);
        try launch.linearRouted(o.l, at, h.trellis, h.halves, h.svh, r, y + p0 * y_stride * 4, 0, y_stride, k, proj.n, o.stream);
    }
}

/// The most pairs one routed launch takes: whole input rows of `x_div` pairs within the grid's y limit.
fn slab(x_div: usize) usize {
    return @max(1, most_yz / x_div) * x_div;
}

/// A slab's route pointer: zero stays zero for a single-expert stack so later slabs never invent an address.
fn slabIds(ids: u64, p0: usize) u64 {
    return if (ids == 0) 0 else ids + p0 * 4;
}

/// matmul(x, w) on a checkpoint's fp16 matrix [N, K] as stored: fp32 when `f32_out`, else x's kind.
pub fn plain(o: Ops, x: Tensor, proj: Projection, w: u64, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or proj.partial) return error.BadShape;
    const kind: t.Kind = if (f32_out) .f32 else x.kind;
    const out: Tensor = .{ .ptr = try o.arena.take(m * proj.n * kind.size()), .kind = kind };
    try launch.plain(o.l, x.ptr, @backingInt(x.kind), w, out.ptr, @backingInt(kind), m, proj.n, proj.k, o.stream);
    return out;
}

test "routed slabs keep whole input rows inside the grid's y limit and preserve zero ids" {
    const std = @import("std");
    try std.testing.expectEqual(@as(usize, 65529), slab(9));
    try std.testing.expectEqual(@as(usize, 65535), slab(1));
    try std.testing.expect(slab(9) % 9 == 0 and slab(9) <= most_yz);
    try std.testing.expectEqual(@as(u64, 0), slabIds(0, 65535));
    try std.testing.expectEqual(@as(u64, 0x1000 + 65529 * 4), slabIds(0x1000, 65529));
}

test "exl3 prefill path stays on default when switches are off, decode, short, or non-bf16" {
    const std = @import("std");
    try std.testing.expectEqual(PrefillPath.default, prefillPath(true, 64, .bf16, false, .off, .off));
    try std.testing.expectEqual(PrefillPath.default, prefillPath(true, 64, .bf16, false, .moe, .off));
    try std.testing.expectEqual(PrefillPath.default, prefillPath(false, 64, .bf16, false, .on, .on));
    try std.testing.expectEqual(PrefillPath.default, prefillPath(true, 8, .bf16, false, .on, .on));
    try std.testing.expectEqual(PrefillPath.default, prefillPath(true, 64, .f16, false, .on, .on));
    try std.testing.expectEqual(PrefillPath.w4a8, prefillPath(true, 64, .bf16, false, .on, .on));
    try std.testing.expectEqual(PrefillPath.fp8, prefillPath(true, 64, .bf16, false, .off, .dense));
    try std.testing.expectEqual(PrefillPath.default, prefillPath(true, 64, .bf16, true, .off, .dense));
    try std.testing.expectEqual(PrefillPath.fp8, prefillPath(true, 64, .bf16, true, .off, .on));
}
