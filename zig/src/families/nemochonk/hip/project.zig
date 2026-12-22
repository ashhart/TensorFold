//! NemoChonk's projections: prompt rows on the matrix cores, a decode row's narrow EXL3 one split over K.
const hip = @import("hip");
const weights = @import("weights.zig");

const ops = hip.ops;
const nc = hip.launches.nemochonk;
const exl3 = hip.launches.exl3;

/// `o.project`; decode rows on `nc.gemv` or split over K, prompt rows of EXL3 on gfx12's matrix cores: other bits.
pub fn project(o: ops.Ops, x: ops.Tensor, p: weights.Projection, rows: usize, f32_out: bool) ops.Error!ops.Tensor {
    if (p.handle) |hd| if (hd == .dense and hd.dense.dtype == .f16 and !p.partial) {
        return plain(o, x, p, rows, f32_out, rows >= nc.wmma_rows and nc.plainWmmaFits(o.l, @backingInt(x.kind), rows, p.n, p.k));
    };
    const h = p.exl3 orelse return o.project(x, p, rows, f32_out);
    return trellis(o, x, p, rows, f32_out, rows >= nc.wmma_rows and nc.wmmaFits(o.l, h.halves, rows, p.k, p.n));
}

/// `project` on a plain fp16 matrix: `wide` on the matrix cores (where `nc.plainWmmaFits`), else few rows on `nc.gemv`.
pub fn plain(o: ops.Ops, x: ops.Tensor, p: weights.Projection, rows: usize, f32_out: bool, wide: bool) ops.Error!ops.Tensor {
    if (!wide and !nc.gemvFits(rows, p.n, p.k)) return o.project(x, p, rows, f32_out);
    const w = p.handle.?.dense.weight;
    const kind: ops.Kind = if (f32_out) .f32 else x.kind;
    const out: ops.Tensor = .{ .ptr = try o.arena.take(rows * p.n * kind.size()), .kind = kind };
    if (wide) {
        try nc.plainWmma(o.l, x.ptr, @backingInt(x.kind), w, out.ptr, @backingInt(kind), rows, p.n, p.k, o.stream);
    } else try nc.gemv(o.l, x.ptr, @backingInt(x.kind), w, out.ptr, @backingInt(kind), rows, p.n, p.k, o.stream);
    return out;
}

/// `project` on an EXL3 matrix: `wide` on the matrix cores (where `nc.wmmaFits`), else a narrow one split over K.
pub fn trellis(o: ops.Ops, x: ops.Tensor, p: weights.Projection, rows: usize, f32_out: bool, wide: bool) ops.Error!ops.Tensor {
    const h = p.exl3.?;
    if (h.experts != 1 or p.partial or h.mul24 or h.packed_nb) return o.project(x, p, rows, f32_out);
    const sk = if (wide) nc.wmmaSlices(p.k, p.n) else nc.slices(h.halves, rows, p.k, p.n);
    if (!wide and sk == 1) return o.project(x, p, rows, f32_out);
    const xh = try o.arena.take(rows * p.k * 2);
    const part = try o.arena.of(f32, sk * rows * p.n);
    const kind: ops.Kind = if (f32_out or x.kind != .bf16) .f32 else .bf16;
    const out: ops.Tensor = .{ .ptr = try o.arena.take(rows * p.n * kind.size()), .kind = kind };
    try exl3.rotIn(o.l, x.ptr, @backingInt(x.kind), h.suh, xh, rows, p.k, o.stream);
    const t = exl3.stored(h.trellis, h.halves, p.n);
    if (wide) try nc.linearWmma(o.l, xh, t, part, rows, p.k, p.n, sk, o.stream) else try nc.linearSplit(o.l, xh, t, part, rows, p.k, p.n, sk, o.stream);
    try nc.finishSplit(o.l, part, sk, h.svh, out.ptr, @backingInt(kind), rows, p.n, o.stream);
    if (f32_out or kind == x.kind or x.kind == .f32) return out;
    const narrow: ops.Tensor = .{ .ptr = try o.arena.take(rows * p.n * 2), .kind = x.kind };
    try o.cast(out, narrow, rows * p.n);
    return narrow;
}
