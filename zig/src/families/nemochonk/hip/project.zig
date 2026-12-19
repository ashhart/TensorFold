//! NemoChonk's projections: an EXL3 one too narrow to fill the card splits K over its blocks.
const hip = @import("hip");
const weights = @import("weights.zig");

const ops = hip.ops;
const nc = hip.launches.nemochonk;
const exl3 = hip.launches.exl3;

/// `o.project`, with decode rows of an fp16 matrix on `nc.gemv` and of a narrow EXL3 one split over K (`nc.slices`).
pub fn project(o: ops.Ops, x: ops.Tensor, p: weights.Projection, rows: usize, f32_out: bool) ops.Error!ops.Tensor {
    if (p.handle) |hd| if (hd == .dense and hd.dense.dtype == .f16 and !p.partial and nc.gemvFits(rows, p.n, p.k)) {
        const kind: ops.Kind = if (f32_out) .f32 else x.kind;
        const out: ops.Tensor = .{ .ptr = try o.arena.take(rows * p.n * kind.size()), .kind = kind };
        try nc.gemv(o.l, x.ptr, @backingInt(x.kind), hd.dense.weight, out.ptr, @backingInt(kind), rows, p.n, p.k, o.stream);
        return out;
    };
    const h = p.exl3 orelse return o.project(x, p, rows, f32_out);
    const sk = nc.slices(h.halves, rows, p.k, p.n);
    if (sk == 1 or h.experts != 1 or p.partial or h.mul24 or h.packed_nb) return o.project(x, p, rows, f32_out);
    const xh = try o.arena.take(rows * p.k * 2);
    const part = try o.arena.of(f32, sk * rows * p.n);
    const kind: ops.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const out: ops.Tensor = .{ .ptr = try o.arena.take(rows * p.n * kind.size()), .kind = kind };
    try exl3.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, rows, p.k, o.stream);
    try nc.linearSplit(o.l, xh, exl3.stored(h.trellis, h.halves, p.n), part, rows, p.k, p.n, sk, o.stream);
    try nc.finishSplit(o.l, part, sk, h.svh, out.ptr, @backingInt(kind), rows, p.n, o.stream);
    if (f32_out or kind == x.kind or x.kind == .f32) return out;
    const narrow: ops.Tensor = .{ .ptr = try o.arena.take(rows * p.n * 2), .kind = x.kind };
    try o.cast(out, narrow, rows * p.n);
    return narrow;
}
