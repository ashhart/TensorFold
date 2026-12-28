//! DeepSeek-V4.1 Ozaki-II exact-rounded dense/shared lane: V2 CRT prefill + Metal 3.2 small-row decode.
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_oz = @import("exl3_proj").exl3_ozaki;
const x3_oz_moe = @import("exl3_proj").exl3_ozaki_moe;
const glue = @import("glue.zig");

const Ref = glue.Ref;
const Matrix = x3.Matrix;

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, off: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + off };
}

/// Exact-rounded Ozaki projection for rows = 1..N (V2 CRT for rows >= 64 when loaded, int64/int96 small else).
pub fn proj(
    oz: ?*const x3_oz.Pipelines,
    oz_s: *const x3_oz.small.Pipelines,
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
    if (rows >= 64) {
        if (oz) |o| {
            var r0: u32 = 0;
            while (r0 < rows) {
                const rem = rows - r0;
                const take: u32 = @intCast(@min(@as(usize, rem), x3_oz.max_strip_rows));
                const rs_chunk: x3.Rows = .{
                    .count = take,
                    .x_stride = m.k,
                    .y_stride = m.n,
                    .output = if (f32_out) .f32 else .bf16,
                };
                if (take >= 64 and x3_oz.supports(m, take, rs_chunk)) {
                    if (try x3_oz.encodeDense(
                        o,
                        e,
                        m,
                        view(at(in, @as(usize, r0) * m.k * 2)),
                        view(at(out, @as(usize, r0) * m.n * ob)),
                        take,
                        rs_chunk,
                    )) {
                        r0 += take;
                        continue;
                    }
                    // OOM scratch refusal: zero-scratch exact int64/int96 fallback for all remaining rows.
                    try x3_oz.small.encodeOut(
                        oz_s,
                        e,
                        m,
                        view(at(in, @as(usize, r0) * m.k * 2)),
                        view(at(out, @as(usize, r0) * m.n * ob)),
                        rem,
                        f32_out,
                        trail_barrier,
                    );
                    x3_oz.noteSmallHit();
                    return true;
                }
                x3_oz.noteTail(take);
                try x3_oz.small.encodeHybrid(
                    oz_s,
                    proj_pipes,
                    e,
                    m,
                    view(at(in, @as(usize, r0) * m.k * 2)),
                    view(at(out, @as(usize, r0) * m.n * ob)),
                    view(scratch),
                    take,
                    f32_out,
                    trail_barrier,
                );
                r0 += take;
            }
            return true;
        }
        return false;
    }
    try x3_oz.small.encodeHybrid(
        oz_s,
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

/// Batched Ozaki-II V2 dense CRT for 2..8 equal-shape matrices (e.g. 8 wo_a slices) at rows >= 64.
pub fn projBatch(
    oz: *const x3_oz.Pipelines,
    e: mtl.ComputeEncoder,
    mats: []const Matrix,
    ins: []const Ref,
    outs: []const Ref,
    rows: u32,
    f32_out: bool,
) !bool {
    if (rows < 64 or rows > 4096 or mats.len < 2 or mats.len > 8) return false;
    var xv: [8]x3.View = undefined;
    var yv: [8]x3.View = undefined;
    for (0..mats.len) |i| {
        xv[i] = view(ins[i]);
        yv[i] = view(outs[i]);
    }
    const rs: x3.Rows = .{
        .count = rows,
        .x_stride = mats[0].k,
        .y_stride = mats[0].n,
        .output = if (f32_out) .f32 else .bf16,
    };
    return x3_oz.encodeDenseBatch(oz, e, mats, xv[0..mats.len], yv[0..mats.len], rows, rs);
}

/// Batched exact wave for 1..8 Ozaki-eligible matrices at rows < 64 when scratch holds sums/pre-encoded xq.
pub fn projWaveBatch(
    oz_s: *const x3_oz.small.Pipelines,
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
    _ = trail_barrier;
    try x3_oz.small.encodeWave(oz_s, proj_pipes, e, v[0..items.len], rows, view(scratch), true);
    x3_oz.noteSmallHit();
    return true;
}

/// Shared expert w1/w3 exact int64/int96 sums + fused SwiGLU/fixup; false leaves ineligible shapes on legacy.
pub fn gateUp(
    oz_s: *const x3_oz.small.Pipelines,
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
    if (rows >= 64) return false;
    if (!x3_oz.small.eligible(w1, rows) or !x3_oz.small.eligible(w3, rows)) return false;
    if (w1.k != w3.k or w1.n != w3.n) return false;
    const avail = scratch.buf.length() -| scratch.off;
    if (avail < @as(usize, w1.n) * 8 + 16) return false;
    try x3_oz.small.encodeGateUp(oz_s, gu_pipes, e, w1, w3, view(in), view(y), view(yq), rows, limit, view(scratch));
    x3_oz.noteSmallHit();
    return true;
}

pub fn fastSumsStart(oz_s: *const x3_oz.small.Pipelines, e: mtl.ComputeEncoder, m: Matrix, in: Ref, sums: x3.View, rows: u32, slot: usize, allow_ozaki: bool) !u32 {
    if (!allow_ozaki or !x3_oz.small.eligible(m, rows)) {
        oz_s.noteSharedEpoch(slot, 0);
        return 0;
    }
    const ep = oz_s.nextEpoch();
    oz_s.noteSharedEpoch(slot, ep);
    try x3_oz.small.encodeSumsRaw(oz_s, e, m, view(in), sums, rows, slot, ep);
    return ep;
}

pub const Loaded = struct {
    oz: ?x3_oz.Pipelines = null,
    ozm: ?x3_oz_moe.Pipelines = null,
    ozs: ?x3_oz.small.Pipelines = null,
    ozms: ?x3_oz_moe.small.Pipelines = null,

    pub fn deinit(l: *Loaded) void {
        if (l.ozms) |*q| q.deinit();
        if (l.ozs) |*q| q.deinit();
        if (l.ozm) |*q| q.deinit();
        if (l.oz) |*q| q.deinit();
    }
};

/// Load V2 CRT + B2 NAX when TensorOps=off on M5; otherwise load pure Metal 3.2 small-row Ozaki pipelines.
pub fn load(device: mtl.Device, enabled: bool, tensorops_off: bool) !Loaded {
    const use_crt = enabled and tensorops_off and device.tensorUnits();
    const use_sm = enabled and !use_crt;
    var out: Loaded = .{};
    errdefer out.deinit();
    if (use_crt) {
        out.oz = try x3_oz.Pipelines.load(device);
        out.ozm = try x3_oz_moe.Pipelines.load(device);
    } else if (use_sm) {
        out.ozs = try x3_oz.small.Pipelines.load(device);
        out.ozms = try x3_oz_moe.small.Pipelines.load(device);
    }
    return out;
}
