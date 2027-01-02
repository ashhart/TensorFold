//! EXL3 products: a trellis projection (rot_in, then the linear), a routed stack's pairs, a checkpoint's fp16 linears.
const t = @import("types.zig");
const quant = @import("core").quant;
const launch = @import("../launches/exl3.zig");
const Ops = @import("ops.zig").Ops;
const Error = t.Error;
const Tensor = t.Tensor;
const Projection = quant.Projection;
const Matrix = quant.exl3.Matrix;

const most_yz = @import("../launch.zig").most_yz;

/// matmul(x, proj) on a trellis matrix: fp32 when `f32_out` or `proj.partial` (or x is fp16), else x's kind.
pub fn project(o: Ops, x: Tensor, proj: Projection, h: Matrix, m: usize, f32_out: bool) Error!Tensor {
    if (m == 0 or h.experts != 1 or h.mul24 or h.packed_nb) return error.BadShape;
    const k: usize = proj.k;
    const n: usize = proj.n;
    const xh = try o.arena.take(m * k * 2);
    const wide = f32_out or proj.partial;
    const kind: t.Kind = if (wide or x.kind != .bf16) .f32 else .bf16;
    const out: Tensor = .{ .ptr = try o.arena.take(m * n * kind.size()), .kind = kind };
    try launch.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, m, k, o.stream);
    if (m > 16) {
        try launch.linearGrid(o.l, xh, launch.stored(h.trellis, h.halves, n), h.svh, out.ptr, @backingInt(kind), n, m, k, n, false, o.stream);
    } else {
        try launch.linear(o.l, xh, launch.stored(h.trellis, h.halves, n), h.svh, out.ptr, @backingInt(kind), m, k, n, o.stream);
    }
    if (wide or kind == x.kind or x.kind == .f32) return out;
    const narrow: Tensor = .{ .ptr = try o.arena.take(m * n * 2), .kind = x.kind };
    try o.cast(out, narrow, m * n);
    return narrow;
}

/// Batched single-expert trellis linear into strided fp32 `y` (`WK=4`, 0-ULP bit-exact with `routed`).
pub fn sharedStrided(o: Ops, x: Tensor, proj: Projection, rows: usize, y: u64, y_stride: usize) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    if (rows == 0 or h.experts != 1 or h.mul24 or h.packed_nb) return error.BadShape;
    const k: usize = proj.k;
    const n: usize = proj.n;
    const xh = try o.arena.take(rows * k * 2);
    try launch.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, rows, k, o.stream);
    try launch.linearGrid(o.l, xh, launch.stored(h.trellis, h.halves, n), h.svh, y, 0, y_stride, rows, k, n, true, o.stream);
}

/// Grouped routed trellis linear over compacted (items, members) into strided fp32 y.
pub fn grouped(o: Ops, x: Tensor, x_div: usize, proj: Projection, items: u64, members: u64, count: usize, pairs: usize, max_rows: usize, y: u64, y_stride: usize) Error!void {
    const h = proj.exl3 orelse return error.BadShape;
    const k: usize = proj.k;
    if (x_div == 0 or count == 0 or h.mul24 or h.packed_nb) return error.BadShape;
    const xh = try o.arena.take(pairs * k * 2);
    var it0: usize = 0;
    while (it0 < count) : (it0 += most_yz) {
        const g: launch.GroupPlan = .{
            .items = items + it0 * 3 * 4,
            .members = members,
            .count = @min(most_yz, count - it0),
            .experts = h.experts,
            .pairs = pairs,
            .max_rows = max_rows,
        };
        try launch.rotInGrouped(o.l, x.ptr, @backingInt(x.kind), x_div, h.suh, g, xh, k, o.stream);
        try launch.linearGrouped(o.l, xh, h.trellis, h.halves, h.svh, g, y, 0, y_stride, k, proj.n, o.stream);
    }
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
    if (m >= 32) {
        try launch.plainRows(o.l, x.ptr, @backingInt(x.kind), w, out.ptr, @backingInt(kind), m, proj.n, proj.k, o.stream);
    } else {
        try launch.plain(o.l, x.ptr, @backingInt(x.kind), w, out.ptr, @backingInt(kind), m, proj.n, proj.k, o.stream);
    }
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
