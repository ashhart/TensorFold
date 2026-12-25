//! Ozaki-II dense/shared EXL3 routing across rows = 1..N (S=8 CRT, exact int64/int96 small-row, OOM fallback).
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_oz = @import("exl3_proj").exl3_ozaki;
const glue = @import("glue.zig");
const Ref = glue.Ref;
const Matrix = x3.Matrix;

pub const Wave = struct { m: Matrix, in: Ref, out: Ref, f32_out: bool = false };

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

/// Route Ozaki-eligible dense/shared projections across ALL rows = 1..N; false leaves ineligible shapes on legacy.
pub fn proj(
    oz: *const x3_oz.Pipelines,
    proj_pipes: *const x3.Pipelines,
    e: mtl.ComputeEncoder,
    m: Matrix,
    in: Ref,
    out: Ref,
    rows: u32,
    f32_out: bool,
    scratch: Ref,
    trail_barrier: bool,
) !bool {
    if (rows == 0) return true;
    const rs_check: x3.Rows = .{
        .count = rows,
        .x_stride = m.k,
        .y_stride = m.n,
        .output = if (f32_out) .f32 else .bf16,
    };
    if (!x3_oz.supportsSmall(m, rows, rs_check)) return false;
    const ob: usize = if (f32_out) 4 else 2;
    const aligned = rows - (rows % 64);
    if (aligned > 0) {
        const rs_al: x3.Rows = .{
            .count = aligned,
            .x_stride = m.k,
            .y_stride = m.n,
            .output = if (f32_out) .f32 else .bf16,
        };
        if (try x3_oz.encodeDense(oz, e, m, view(in), view(out), aligned, rs_al)) {
            if (aligned == rows) return true;
            const tail = rows - aligned;
            x3_oz.noteTail(tail);
            try x3_oz.small.encodeHybrid(
                &oz.small_pipes,
                proj_pipes,
                e,
                m,
                view(at(in, @as(usize, aligned) * m.k * 2)),
                view(at(out, @as(usize, aligned) * m.n * ob)),
                view(scratch),
                tail,
                f32_out,
                trail_barrier,
            );
            return true;
        }
        // OOM scratch refusal or oversize strip: zero-scratch exact int64/int96 fallback for all rows.
        try x3_oz.small.encodeOut(&oz.small_pipes, e, m, view(in), view(out), rows, f32_out, trail_barrier);
        x3_oz.noteSmallHit();
        return true;
    }
    try x3_oz.small.encodeHybrid(
        &oz.small_pipes,
        proj_pipes,
        e,
        m,
        view(in),
        view(out),
        view(scratch),
        rows,
        f32_out,
        trail_barrier,
    );
    x3_oz.noteSmallHit();
    return true;
}

/// Batched single-barrier exact wave for 1..8 Ozaki-eligible matrices at rows < 64 when scratch holds sums.
pub fn projWaveBatch(
    oz: *const x3_oz.Pipelines,
    proj_pipes: *const x3.Pipelines,
    e: mtl.ComputeEncoder,
    items: anytype,
    rows: u32,
    scratch: Ref,
    trail_barrier: bool,
) !bool {
    if (rows == 0 or rows >= 64 or items.len == 0 or items.len > 8) return false;
    var need: usize = 0;
    for (items) |it| {
        if (!x3_oz.small.eligible(it.m, rows)) return false;
        need += (@as(usize, rows) * it.m.n * 4 + 15) & ~@as(usize, 15);
    }
    if (scratch.buf.length() -| scratch.off < need) return false;
    var v: [8]x3_oz.small.WaveItem = undefined;
    for (items, 0..) |it, i| {
        v[i] = .{ .m = it.m, .in = view(it.in), .out = view(it.out), .f32_out = it.f32_out };
    }
    try x3_oz.small.encodeWave(&oz.small_pipes, proj_pipes, e, v[0..items.len], rows, view(scratch), trail_barrier);
    x3_oz.noteSmallHit();
    return true;
}

/// Shared expert w1/w3 exact int64/int96 sums + tf_exl3_swiglu; false leaves ineligible shapes on legacy.
pub fn gateUp(
    oz: *const x3_oz.Pipelines,
    gu_pipes: *const x3.gate_up.Pipelines,
    e: mtl.ComputeEncoder,
    w1: Matrix,
    w3: Matrix,
    in: Ref,
    y: Ref,
    yq: Ref,
    rows: u32,
    limit: f32,
    scratch: Ref,
) !bool {
    if (rows == 0) return true;
    if (!x3_oz.small.eligible(w1, rows) or !x3_oz.small.eligible(w3, rows)) return false;
    if (w1.k != w3.k or w1.n != w3.n) return false;
    const avail = scratch.buf.length() -| scratch.off;
    if (avail < @as(usize, w1.n) * 8 + 16) return false;
    try x3_oz.small.encodeGateUp(&oz.small_pipes, gu_pipes, e, w1, w3, view(in), view(y), view(yq), rows, limit, view(scratch));
    x3_oz.noteSmallHit();
    return true;
}

pub fn fastSumsStart(oz: *const x3_oz.Pipelines, e: mtl.ComputeEncoder, m: Matrix, in: Ref, sums: x3.View, rows: u32, slot: usize, allow_ozaki: bool) !u32 {
    if (!allow_ozaki or !x3_oz.small.eligible(m, rows)) {
        oz.small_pipes.noteSharedEpoch(slot, 0);
        return 0;
    }
    const ep = oz.small_pipes.nextEpoch();
    oz.small_pipes.noteSharedEpoch(slot, ep);
    try x3_oz.small.encodeSumsRaw(&oz.small_pipes, e, m, view(in), sums, rows, slot, ep);
    return ep;
}
