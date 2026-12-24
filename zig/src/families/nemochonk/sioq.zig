//! Metal SiOQ v0.9.8 dispatcher for NemoChonk (`HI6_LUT64`, uniform `HI6_G128`, standalone `MXFP4`).
const std = @import("std");
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");

pub const Ref = abi.Ref;
pub const SioqKind = abi.SioqKind;
pub const SioqMat = abi.SioqMat;

pub const GemmArgs = extern struct {
    M: u32,
    N: u32,
    K: u32,
    rate_q4: u32 = 0,
};

pub const QuantArgs = extern struct {
    M: u32,
    K: u32,
    x_stride: u32,
    flags: u32, // bit 0: apply rot_signs + FWHT-128
};

pub const CastArgs = extern struct {
    M: u32,
    N: u32,
    y_stride: u32,
    clamp_scale: f32 = 0.0,
};

pub const Mxfp4Args = extern struct {
    M: u32,
    N: u32,
    K: u32,
    x_stride: u32,
    y_stride: u32,
    pad: u32 = 0,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub const Pipelines = struct {
    quant: mtl.Pipeline,
    cast_bf16: mtl.Pipeline,
    f32_top6_part: mtl.Pipeline,
    hi6_lut64_decode: mtl.Pipeline,
    hi6_lut64_prefill: ?mtl.Pipeline = null,
    hi6_g128_decode: mtl.Pipeline,
    hi6_g128_prefill: ?mtl.Pipeline = null,
    mxfp4_decode_f32: mtl.Pipeline,
    mxfp4_prefill_simd_f32: mtl.Pipeline,
    mxfp4_prefill_nax_f32: ?mtl.Pipeline = null,

    pub fn init(dev: mtl.Device, lib: mtl.Library) !Pipelines {
        const use_nax = dev.tensorUnits();
        return .{
            .quant = try mtl.Pipeline.init(dev, lib, "nc_sioq_bf16_fwht_quant_i8_blk128", false),
            .cast_bf16 = try mtl.Pipeline.init(dev, lib, "nc_sioq_f32_to_bf16", false),
            .f32_top6_part = try mtl.Pipeline.init(dev, lib, "nc_sioq_f32_top6_part", false),
            .hi6_lut64_decode = try mtl.Pipeline.init(dev, lib, "k_sioq_hi6_lut64_decode", false),
            .hi6_lut64_prefill = if (use_nax) mtl.Pipeline.init(dev, lib, "k_sioq_hi6_lut64_prefill", false) catch null else null,
            .hi6_g128_decode = try mtl.Pipeline.init(dev, lib, "nc_sioq_hi6_g128_decode", false),
            .hi6_g128_prefill = if (use_nax) mtl.Pipeline.init(dev, lib, "nc_sioq_hi6_g128_prefill", false) catch null else null,
            .mxfp4_decode_f32 = try mtl.Pipeline.init(dev, lib, "nc_sioq_mxfp4_decode_f32", false),
            .mxfp4_prefill_simd_f32 = try mtl.Pipeline.init(dev, lib, "nc_sioq_mxfp4_prefill_simd_f32", false),
            .mxfp4_prefill_nax_f32 = if (use_nax) mtl.Pipeline.init(dev, lib, "nc_sioq_mxfp4_prefill_nax_f32", false) catch null else null,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.quant.deinit();
        p.cast_bf16.deinit();
        p.f32_top6_part.deinit();
        p.hi6_lut64_decode.deinit();
        if (p.hi6_lut64_prefill) |x| x.deinit();
        p.hi6_g128_decode.deinit();
        if (p.hi6_g128_prefill) |x| x.deinit();
        p.mxfp4_decode_f32.deinit();
        p.mxfp4_prefill_simd_f32.deinit();
        if (p.mxfp4_prefill_nax_f32) |x| x.deinit();
    }
};

/// Scratch buffers required for `encodeSioq` on a NemoChonk Metal backend.
pub const Scratch = struct {
    act_i8: mtl.Buffer,
    act_scales: mtl.Buffer,
    out_f32: mtl.Buffer,
    dummy_rot: mtl.Buffer,
    max_rows: u32,
    max_k: u32,
    max_out_elems: usize,

    pub fn init(dev: mtl.Device, max_rows: u32, max_k: u32, max_layer_n: u32, max_logit_rows: u32, vocab: u32) !Scratch {
        if (max_rows == 0 or max_k == 0 or max_layer_n == 0) return error.InvalidSioqScratch;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const r: usize = max_rows;
        const k: usize = max_k;
        const max_out_elems: usize = @max(@as(usize, max_rows) * max_layer_n, @as(usize, max_logit_rows) * vocab);
        const act_i8 = try dev.buffer(r * k, opts);
        errdefer act_i8.deinit();
        const act_scales = try dev.buffer(r * @max(@as(usize, 1), k >> 7) * 4, opts);
        errdefer act_scales.deinit();
        const out_f32 = try dev.buffer(max_out_elems * 4, opts);
        errdefer out_f32.deinit();
        const dummy_rot = try dev.buffer(16, opts);
        errdefer dummy_rot.deinit();
        @memset(dummy_rot.contents()[0..16], 0);
        return .{
            .act_i8 = act_i8,
            .act_scales = act_scales,
            .out_f32 = out_f32,
            .dummy_rot = dummy_rot,
            .max_rows = max_rows,
            .max_k = max_k,
            .max_out_elems = max_out_elems,
        };
    }

    pub fn deinit(s: *Scratch) void {
        s.dummy_rot.deinit();
        s.out_f32.deinit();
        s.act_scales.deinit();
        s.act_i8.deinit();
    }

    pub fn appendBuffers(s: *const Scratch, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.append(a, s.act_i8);
        try out.append(a, s.act_scales);
        try out.append(a, s.out_f32);
        try out.append(a, s.dummy_rot);
    }
};

/// Returns a row-prefix view of `mat` covering `[0, min(mat.n, n_rows))` without pointer adjustment.
pub fn sliceRows(mat: SioqMat, n_rows: u32) SioqMat {
    var out = mat;
    out.n = @min(mat.n, n_rows);
    return out;
}

/// Exact SiOQ v0.9.8 top-6 shortlist (ids + softmax probs) for Tree-MTP drafting (`rows = 1..6`, `v_short <= mat.n`).
pub fn encodeShortlistTop6(
    pipes: *const Pipelines,
    sc: *const Scratch,
    top6_reduce: mtl.Pipeline,
    e: mtl.ComputeEncoder,
    x: Ref,
    mat: SioqMat,
    logits_buf: Ref,
    p_vals: Ref,
    p_ids: Ref,
    p_lse: Ref,
    out_ids: Ref,
    out_probs: Ref,
    rows: u32,
    K: u32,
    v_short: u32,
) void {
    std.debug.assert(rows > 0 and rows <= 6);
    std.debug.assert(v_short > 0 and v_short <= mat.n);
    const mat_s = sliceRows(mat, v_short);
    encodeSioq(pipes, sc, e, mat_s, x, logits_buf, true, .{
        .K = K,
        .N = v_short,
        .rows = rows,
        .x_stride = K,
        .y_stride = v_short,
    });
    if (e.dispatchType() == .concurrent) e.barrier();
    const ntg: u32 = @min(if (rows <= 2) @as(u32, 256) else @as(u32, 128), ceilDiv(v_short, 128));
    e.setPipeline(pipes.f32_top6_part);
    e.setBuffer(logits_buf.buf, logits_buf.off, 0);
    e.setBuffer(p_vals.buf, p_vals.off, 1);
    e.setBuffer(p_ids.buf, p_ids.off, 2);
    e.setBuffer(p_lse.buf, p_lse.off, 3);
    e.setValue(v_short, 4);
    e.dispatchGroups(mtl.Size.of(ntg, rows, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(top6_reduce);
    e.setBuffer(p_vals.buf, p_vals.off, 0);
    e.setBuffer(p_ids.buf, p_ids.off, 1);
    e.setBuffer(p_lse.buf, p_lse.off, 2);
    e.setBuffer(out_ids.buf, out_ids.off, 3);
    e.setBuffer(out_probs.buf, out_probs.off, 4);
    e.setValue(ntg, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Encodes one SiOQ v0.9.8 `HI6_LUT64` or `HI6_G128` projection (`y = x @ W^T`, `I8_BLK128`).
pub fn encodeSioq(
    pipes: *const Pipelines,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    mat: SioqMat,
    x: Ref,
    y: Ref,
    f32_out: bool,
    a: abi.DenseArgs,
) void {
    const M = a.rows;
    const N = mat.n;
    const K = mat.k;
    std.debug.assert(M > 0 and M <= sc.max_rows and K <= sc.max_k);
    std.debug.assert((K & 127) == 0);
    const direct_f32 = f32_out and (a.y_stride == N);
    std.debug.assert(direct_f32 or (@as(usize, M) * N <= sc.max_out_elems));

    // 1. Quantize BF16 activation -> act_i8 + act_scales_b (I8_BLK128)
    const rot_ref: Ref = if (mat.use_rot) mat.rot_signs.? else .{ .buf = sc.dummy_rot, .off = 0 };
    e.setPipeline(pipes.quant);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(rot_ref.buf, rot_ref.off, 1);
    e.setBuffer(sc.act_i8, 0, 2);
    e.setBuffer(sc.act_scales, 0, 3);
    e.setValue(QuantArgs{ .M = M, .K = K, .x_stride = a.x_stride, .flags = @intFromBool(mat.use_rot) }, 4);
    e.dispatchGroups(mtl.Size.of(M, 1, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();

    const dst_buf = if (direct_f32) y.buf else sc.out_f32;
    const dst_off = if (direct_f32) y.off else 0;

    // 2. Dispatch HI6_LUT64 or uniform HI6_G128 (NAX prefill for M >= 9 when available, else <=8-row decode chunks).
    switch (mat.kind) {
        .hi6_lut64 => {
            if (M >= 9) {
                if (pipes.hi6_lut64_prefill) |p| {
                    e.setPipeline(p);
                    e.setBuffer(sc.act_i8, 0, 0);
                    e.setBuffer(sc.act_scales, 0, 1);
                    e.setBuffer(mat.codes.buf, mat.codes.off, 2);
                    e.setBuffer(mat.scales.buf, mat.scales.off, 3);
                    e.setBuffer(dst_buf, dst_off, 4);
                    e.setValue(GemmArgs{ .M = M, .N = N, .K = K }, 5);
                    e.dispatchGroups(mtl.Size.of(ceilDiv(N, 64), ceilDiv(M, 64), 1), mtl.Size.of(128, 1, 1));
                } else {
                    encodeHi6DecodeChunked(pipes.hi6_lut64_decode, sc, e, mat, dst_buf, dst_off, M, N, K);
                }
            } else {
                encodeHi6DecodeChunked(pipes.hi6_lut64_decode, sc, e, mat, dst_buf, dst_off, M, N, K);
            }
        },
        .hi6_g128 => {
            if (M >= 9) {
                if (pipes.hi6_g128_prefill) |p| {
                    e.setPipeline(p);
                    e.setBuffer(sc.act_i8, 0, 0);
                    e.setBuffer(sc.act_scales, 0, 1);
                    e.setBuffer(mat.codes.buf, mat.codes.off, 2);
                    e.setBuffer(mat.scales.buf, mat.scales.off, 3);
                    e.setBuffer(dst_buf, dst_off, 4);
                    e.setValue(GemmArgs{ .M = M, .N = N, .K = K }, 5);
                    e.dispatchGroups(mtl.Size.of(ceilDiv(N, 64), ceilDiv(M, 64), 1), mtl.Size.of(128, 1, 1));
                } else {
                    encodeHi6DecodeChunked(pipes.hi6_g128_decode, sc, e, mat, dst_buf, dst_off, M, N, K);
                }
            } else {
                encodeHi6DecodeChunked(pipes.hi6_g128_decode, sc, e, mat, dst_buf, dst_off, M, N, K);
            }
        },
    }

    // 3. Cast FP32 -> BF16 when writing BF16 output (supports arbitrary y_stride).
    if (!direct_f32) {
        std.debug.assert(!f32_out);
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(pipes.cast_bf16);
        e.setBuffer(sc.out_f32, 0, 0);
        e.setBuffer(y.buf, y.off, 1);
        e.setValue(CastArgs{ .M = M, .N = N, .y_stride = a.y_stride, .clamp_scale = a.clamp_scale }, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(N, 256), M, 1), mtl.Size.of(256, 1, 1));
    }
}

fn encodeHi6DecodeChunked(
    pipe: mtl.Pipeline,
    sc: *const Scratch,
    e: mtl.ComputeEncoder,
    mat: SioqMat,
    dst_buf: mtl.Buffer,
    dst_off: usize,
    M: u32,
    N: u32,
    K: u32,
) void {
    const nb = K >> 7;
    e.setPipeline(pipe);
    var m0: u32 = 0;
    while (m0 < M) : (m0 += 8) {
        const mc: u32 = @min(8, M - m0);
        e.setBuffer(sc.act_i8, @as(usize, m0) * K, 0);
        e.setBuffer(sc.act_scales, @as(usize, m0) * nb * 4, 1);
        e.setBuffer(mat.codes.buf, mat.codes.off, 2);
        e.setBuffer(mat.scales.buf, mat.scales.off, 3);
        e.setBuffer(dst_buf, dst_off + @as(usize, m0) * N * 4, 4);
        e.setValue(GemmArgs{ .M = mc, .N = N, .K = K }, 5);
        e.dispatchGroups(mtl.Size.of(ceilDiv(N, 8), 1, 1), mtl.Size.of(128, 1, 1));
    }
}

/// Encodes one standalone OCP MXFP4 (E2M1 + UE8M0) projection `y_f32[M, N] = x_bf16[M, K] @ W[N, K]^T`.
pub fn encodeMxfp4F32(
    pipes: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_bf16: Ref,
    codes: Ref,
    scales: Ref,
    y_f32: Ref,
    a: Mxfp4Args,
) void {
    std.debug.assert(a.M > 0 and a.N > 0 and (a.K & 31) == 0);
    if (a.M > 8) {
        if ((a.K & 63) == 0) if (pipes.mxfp4_prefill_nax_f32) |p| {
            e.setPipeline(p);
            e.setBuffer(x_bf16.buf, x_bf16.off, 0);
            e.setBuffer(codes.buf, codes.off, 1);
            e.setBuffer(scales.buf, scales.off, 2);
            e.setBuffer(y_f32.buf, y_f32.off, 3);
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 64), ceilDiv(a.M, 64), 1), mtl.Size.of(128, 1, 1));
            return;
        };
        e.setPipeline(pipes.mxfp4_prefill_simd_f32);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(codes.buf, codes.off, 1);
        e.setBuffer(scales.buf, scales.off, 2);
        e.setBuffer(y_f32.buf, y_f32.off, 3);
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 4), ceilDiv(a.M, 8), 1), mtl.Size.of(128, 1, 1));
        return;
    }
    e.setPipeline(pipes.mxfp4_decode_f32);
    e.setBuffer(x_bf16.buf, x_bf16.off, 0);
    e.setBuffer(codes.buf, codes.off, 1);
    e.setBuffer(scales.buf, scales.off, 2);
    e.setBuffer(y_f32.buf, y_f32.off, 3);
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 4), 1, 1), mtl.Size.of(128, 1, 1));
}

/// Dispatches either a SiOQ v0.9.8 (`HI6_LUT64`/`HI6_G128`) projection or the BF16/LBF11 dense path.
pub inline fn denseMat(x: anytype, e: mtl.ComputeEncoder, x_in: Ref, x_aux: ?Ref, x_mode: abi.XMode, w: abi.DenseWeight, y: Ref, out_f32: bool, out_wv: bool, a: abi.DenseArgs) void {
    if (w.sioq) |mat| {
        const sq_sc = &(x.sc.sioq_sc orelse @panic("nemochonk: SIOQ scratch not initialized"));
        encodeSioq(&x.k.sioq, sq_sc, e, mat, x_in, y, out_f32, a);
        return;
    }
    x.k.denseEx(e, x_in, x_aux, x_mode, w, y, out_f32, out_wv, a, x.sc.ref("lbf11_xp"));
}

pub inline fn denseMatWv(x: anytype, e: mtl.ComputeEncoder, x_in: Ref, w: abi.DenseWeight, y: Ref, out_f32: bool, a: abi.DenseArgs) void {
    denseMat(x, e, x_in, null, .bf16, w, y, out_f32, false, a);
}

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub fn encodeGdpProjSplit(x: anytype, e: mtl.ComputeEncoder, sp: anytype, stride: u32) void {
    const c = x.c;
    const H = c.hidden;
    const parts = [_]struct { w: abi.DenseWeight, n: u32 }{
        .{ .w = sp.wq, .n = c.gdpQDim() }, .{ .w = sp.wk, .n = c.gdpKDim() },
        .{ .w = sp.wv, .n = c.gdpVDim() }, .{ .w = sp.wg, .n = c.gdpOutDim() },
        .{ .w = sp.wd, .n = c.gdp_heads }, .{ .w = sp.wb, .n = c.gdp_heads * c.gdp_householder },
    };
    var off: usize = 0;
    for (parts, 0..) |pt, i| {
        if (i > 0) sync(e);
        denseMatWv(x, e, x.sc.ref("x_mixer"), pt.w, x.sc.ref("qkvg").at(off * 2), false, .{ .K = H, .N = pt.n, .rows = x.sc.rows, .x_stride = H, .y_stride = stride });
        off += pt.n;
    }
}

pub fn encodeDsaProjSplit(x: anytype, e: mtl.ComputeEncoder, sp: anytype, dst: Ref, rows: u32, stride: u32) void {
    const H = x.c.hidden;
    const qd = x.c.attn_heads * x.c.head_dim;
    const kvd = x.c.kv_heads * x.c.head_dim;
    const xin = x.sc.ref("x_mixer");
    denseMatWv(x, e, xin, sp.wq, dst, false, .{ .K = H, .N = qd, .rows = rows, .x_stride = H, .y_stride = stride });
    sync(e);
    denseMatWv(x, e, xin, sp.wk, dst.at(@as(usize, qd) * 2), false, .{ .K = H, .N = kvd, .rows = rows, .x_stride = H, .y_stride = stride });
    sync(e);
    denseMatWv(x, e, xin, sp.wv, dst.at(@as(usize, qd + kvd) * 2), false, .{ .K = H, .N = kvd, .rows = rows, .x_stride = H, .y_stride = stride });
    if (sp.ix_wk) |iw| {
        sync(e);
        denseMatWv(x, e, xin, iw, dst.at(@as(usize, qd + 2 * kvd) * 2), false, .{ .K = H, .N = x.c.ix_dim, .rows = rows, .x_stride = H, .y_stride = stride });
    }
}
