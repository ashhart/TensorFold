//! Unified exact-rounded FITQ 2.0 Metal 3.2 decode + Metal 4.0 NAX bridge for NemoChonk.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const abi = @import("kernels_abi.zig");
const kf = @import("kernels_fitq2.zig");

const Ref = abi.Ref;
const DenseW = kf.DenseW;
const MoeW = kf.MoeW;

pub const chunk_cap: u32 = 2048;
pub const max_decode_rows: u32 = 4;

pub const ExactArgs = extern struct {
    m: u32,
    n: u32,
    k: u32,
    code: u32,
    slices: u32,
    split_k: u32,
    dst_stride: u32,
    col_off: u32,
    src_stride: u32 = 0,
    has_si: u32 = 0,
    has_so: u32 = 0,
    out_f32: u32 = 0,
    top_k: u32 = 10,
    num_experts: u32 = 512,
    grid_y: u32 = 1,
    flags: u32 = 0,
    clamp_scale: f32 = 0.0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const DecOp = struct {
    w: DenseW,
    dst: Ref,
    y_stride: u32,
    col_off: u32 = 0,
    out_f32: bool = false,
    es: ExactScratch,
    p_off: usize = 0,
    y_off: usize = 0,
};

pub const ExactScratch = struct {
    x_fb: Ref,
    xs: Ref,
    xi: Ref,
    xlo: Ref,
    xmid: Ref,
    xhi: Ref,
    meta: Ref,
    partial: Ref,
    tmp_gu: Ref,
    boff: Ref,
    bcnt: Ref,
    rids: Ref,
    cur: Ref,
    dummy: Ref,
    y_raw: Ref,
    y_i64: Ref,
    peel_list: Ref,
    peel_rows: Ref,
    peel_meta: Ref,
    ind: Ref,
};

pub const ExactPipelines = struct {
    reset_ind: mtl.Pipeline,
    rot128_f32: mtl.Pipeline,
    rot128_out: mtl.Pipeline,
    moe_rot128_out: mtl.Pipeline,
    moe_rot128_dn: mtl.Pipeline,
    encode_rows: mtl.Pipeline,
    dec_fq5: mtl.Pipeline,
    dec_fq6: mtl.Pipeline,
    dense_reduce_sk: mtl.Pipeline,
    dense_reduce_sk_rot128: mtl.Pipeline,
    rot128_out_dirty: mtl.Pipeline,
    moe_reduce_sk_rot128: mtl.Pipeline,
    moe_rot128_out_dirty: mtl.Pipeline,
    apply_peel_dense: mtl.Pipeline,
    dense_kulisch_fb: mtl.Pipeline,
    bucket_build: mtl.Pipeline,
    moe_gather_encode: mtl.Pipeline,
    moe_gu_to_dn_encode: mtl.Pipeline,
    moe_dec_fq3p5: mtl.Pipeline,
    moe_reduce_sk: mtl.Pipeline,
    apply_peel_moe: mtl.Pipeline,
    moe_kulisch_fb: mtl.Pipeline,
    bf16_exact_bf16: mtl.Pipeline,
    bf16_exact_f32: mtl.Pipeline,
    bf16_exact_f32_nc8: mtl.Pipeline,
    dense_reduce_sk_rot128_inline: mtl.Pipeline,
    dense_reduce_sk_inline: mtl.Pipeline,
    moe_reduce_sk_rot128_inline: mtl.Pipeline,
    rot128_encode_dec: mtl.Pipeline,
    wide_rot128_encode_dec: mtl.Pipeline,
    wide_write_read_fast_dec: mtl.Pipeline,
    moe_gu_reduce_cr2_inline: mtl.Pipeline,
    combine_norm_encode_dec: mtl.Pipeline,
    encode_rows_dec_fast: mtl.Pipeline,
    nax_fq5_s3: ?mtl.Pipeline = null,
    nax_fq5_s4: ?mtl.Pipeline = null,
    nax_fq6_s3: ?mtl.Pipeline = null,
    nax_fq6_s4: ?mtl.Pipeline = null,
    nax_fq5_s5: ?mtl.Pipeline = null,
    nax_fq6_s5: ?mtl.Pipeline = null,
    moe_nax_32_s3: ?mtl.Pipeline = null,
    moe_nax_32_s4: ?mtl.Pipeline = null,
    moe_nax_64_s3: ?mtl.Pipeline = null,
    moe_nax_64_s4: ?mtl.Pipeline = null,
    moe_nax_32_s5: ?mtl.Pipeline = null,
    moe_nax_64_s5: ?mtl.Pipeline = null,
    unpack_w_fq5: ?mtl.Pipeline = null,
    unpack_w_fq6: ?mtl.Pipeline = null,
    nax_i8_fq5_s4: ?mtl.Pipeline = null,
    nax_i8_fq5_s5: ?mtl.Pipeline = null,
    nax_i8_fq6_s4: ?mtl.Pipeline = null,
    nax_i8_fq6_s5: ?mtl.Pipeline = null,
    nax_i8_pair1: ?mtl.Pipeline = null,
    nax_i8_pair2_fq5: ?mtl.Pipeline = null,
    nax_i8_pair2_fq6: ?mtl.Pipeline = null,
    nax_i8_pair2_fin: ?mtl.Pipeline = null,
    nax_i8_pair2_fin_rot: ?mtl.Pipeline = null,
    moe_nax_fast_32_s4: ?mtl.Pipeline = null,
    moe_nax_fast_32_s5: ?mtl.Pipeline = null,
    moe_nax_fast_64_s4: ?mtl.Pipeline = null,
    moe_nax_fast_64_s5: ?mtl.Pipeline = null,

    pub fn init(device: mtl.Device, lib: mtl.Library) !ExactPipelines {
        var p: ExactPipelines = .{
            .reset_ind = try mtl.Pipeline.init(device, lib, "nc_fq2e_reset_ind", false),
            .rot128_f32 = try mtl.Pipeline.init(device, lib, "nc_fq2e_rot128_f32", false),
            .rot128_out = try mtl.Pipeline.init(device, lib, "nc_fq2e_rot128_out", false),
            .moe_rot128_out = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_rot128_out", false),
            .moe_rot128_dn = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_rot128_f32_dn", false),
            .encode_rows = try mtl.Pipeline.init(device, lib, "nc_fq2e_encode_rows", false),
            .dec_fq5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_dec_fq5", false),
            .dec_fq6 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_dec_fq6", false),
            .dense_reduce_sk = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_reduce_sk", false),
            .dense_reduce_sk_rot128 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_reduce_sk_rot128", false),
            .rot128_out_dirty = try mtl.Pipeline.init(device, lib, "nc_fq2e_rot128_out_dirty", false),
            .moe_reduce_sk_rot128 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_reduce_sk_rot128", false),
            .moe_rot128_out_dirty = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_rot128_out_dirty", false),
            .apply_peel_dense = try mtl.Pipeline.init(device, lib, "nc_fq2e_apply_peel_dense", false),
            .dense_kulisch_fb = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_kulisch_fb", false),
            .bucket_build = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_bucket_build", false),
            .moe_gather_encode = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_gather_encode", false),
            .moe_gu_to_dn_encode = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_gu_to_dn_encode", false),
            .moe_dec_fq3p5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_dec_fq3p5", false),
            .moe_reduce_sk = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_reduce_sk", false),
            .apply_peel_moe = try mtl.Pipeline.init(device, lib, "nc_fq2e_apply_peel_moe", false),
            .moe_kulisch_fb = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_kulisch_fb", false),
            .bf16_exact_bf16 = try mtl.Pipeline.init(device, lib, "nc_fq2e_bf16_dense_exact_bf16", false),
            .bf16_exact_f32 = try mtl.Pipeline.init(device, lib, "nc_fq2e_bf16_dense_exact_f32", false),
            .bf16_exact_f32_nc8 = try mtl.Pipeline.init(device, lib, "nc_fq2e_bf16_dense_exact_f32_nc8", false),
            .dense_reduce_sk_rot128_inline = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_reduce_sk_rot128_inline", false),
            .dense_reduce_sk_inline = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_reduce_sk_inline", false),
            .moe_reduce_sk_rot128_inline = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_reduce_sk_rot128_inline", false),
            .rot128_encode_dec = try mtl.Pipeline.init(device, lib, "nc_fq2e_rot128_encode_dec_row", false),
            .wide_rot128_encode_dec = try mtl.Pipeline.init(device, lib, "nc_fq2e_wide_rot128_encode_dec", false),
            .wide_write_read_fast_dec = try mtl.Pipeline.init(device, lib, "nc_fq2e_wide_write_read_fast_dec", false),
            .moe_gu_reduce_cr2_inline = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_gu_reduce_rot128_cr2_inline", false),
            .combine_norm_encode_dec = try mtl.Pipeline.init(device, lib, "nc_fq2e_combine_norm_encode_dec", false),
            .encode_rows_dec_fast = try mtl.Pipeline.init(device, lib, "nc_fq2e_encode_rows_dec_fast", false),
        };
        errdefer p.deinit();
        if (device.tensorUnits()) {
            p.nax_fq5_s3 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_fq5_s3", false);
            p.nax_fq5_s4 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_fq5_s4", false);
            p.nax_fq6_s3 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_fq6_s3", false);
            p.nax_fq6_s4 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_fq6_s4", false);
            p.nax_fq5_s5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_fq5_s5", false);
            p.nax_fq6_s5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_fq6_s5", false);
            p.moe_nax_32_s3 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_32x64_s3", false);
            p.moe_nax_32_s4 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_32x64_s4", false);
            p.moe_nax_64_s3 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_64x64_s3", false);
            p.moe_nax_64_s4 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_64x64_s4", false);
            p.moe_nax_32_s5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_32x64_s5", false);
            p.moe_nax_64_s5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_64x64_s5", false);
            p.unpack_w_fq5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_unpack_w_fq5", false);
            p.unpack_w_fq6 = try mtl.Pipeline.init(device, lib, "nc_fq2e_unpack_w_fq6", false);
            p.nax_i8_fq5_s4 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_i8_fq5_128x64_s4", false);
            p.nax_i8_fq5_s5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_i8_fq5_128x64_s5", false);
            p.nax_i8_fq6_s4 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_i8_fq6_128x64_s4", false);
            p.nax_i8_fq6_s5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_i8_fq6_128x64_s5", false);
            p.nax_i8_pair1 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_i8_pair1", false);
            p.nax_i8_pair2_fq5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_i8_pair2_fq5", false);
            p.nax_i8_pair2_fq6 = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_i8_pair2_fq6", false);
            p.nax_i8_pair2_fin = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_pair2_fin", false);
            p.nax_i8_pair2_fin_rot = try mtl.Pipeline.init(device, lib, "nc_fq2e_dense_nax_pair2_fin_rot128", false);
            p.moe_nax_fast_32_s4 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_fast_32_s4", false);
            p.moe_nax_fast_32_s5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_fast_32_s5", false);
            p.moe_nax_fast_64_s4 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_fast_64_s4", false);
            p.moe_nax_fast_64_s5 = try mtl.Pipeline.init(device, lib, "nc_fq2e_moe_nax_fast_64_s5", false);
        }
        return p;
    }

    pub fn deinit(p: *ExactPipelines) void {
        p.reset_ind.deinit();
        p.rot128_f32.deinit();
        p.rot128_out.deinit();
        p.moe_rot128_out.deinit();
        p.moe_rot128_dn.deinit();
        p.encode_rows.deinit();
        p.dec_fq5.deinit();
        p.dec_fq6.deinit();
        p.dense_reduce_sk.deinit();
        p.dense_reduce_sk_rot128.deinit();
        p.rot128_out_dirty.deinit();
        p.moe_reduce_sk_rot128.deinit();
        p.moe_rot128_out_dirty.deinit();
        p.apply_peel_dense.deinit();
        p.dense_kulisch_fb.deinit();
        p.bucket_build.deinit();
        p.moe_gather_encode.deinit();
        p.moe_gu_to_dn_encode.deinit();
        p.moe_dec_fq3p5.deinit();
        p.moe_reduce_sk.deinit();
        p.apply_peel_moe.deinit();
        p.moe_kulisch_fb.deinit();
        p.bf16_exact_bf16.deinit();
        p.bf16_exact_f32.deinit();
        p.bf16_exact_f32_nc8.deinit();
        p.dense_reduce_sk_rot128_inline.deinit();
        p.dense_reduce_sk_inline.deinit();
        p.moe_reduce_sk_rot128_inline.deinit();
        p.rot128_encode_dec.deinit();
        p.wide_rot128_encode_dec.deinit();
        p.wide_write_read_fast_dec.deinit();
        p.moe_gu_reduce_cr2_inline.deinit();
        p.combine_norm_encode_dec.deinit();
        p.encode_rows_dec_fast.deinit();
        if (p.nax_fq5_s3) |x| x.deinit();
        if (p.nax_fq5_s4) |x| x.deinit();
        if (p.nax_fq6_s3) |x| x.deinit();
        if (p.nax_fq6_s4) |x| x.deinit();
        if (p.nax_fq5_s5) |x| x.deinit();
        if (p.nax_fq6_s5) |x| x.deinit();
        if (p.moe_nax_32_s3) |x| x.deinit();
        if (p.moe_nax_32_s4) |x| x.deinit();
        if (p.moe_nax_64_s3) |x| x.deinit();
        if (p.moe_nax_64_s4) |x| x.deinit();
        if (p.moe_nax_32_s5) |x| x.deinit();
        if (p.moe_nax_64_s5) |x| x.deinit();
        if (p.unpack_w_fq5) |x| x.deinit();
        if (p.unpack_w_fq6) |x| x.deinit();
        if (p.nax_i8_fq5_s4) |x| x.deinit();
        if (p.nax_i8_fq5_s5) |x| x.deinit();
        if (p.nax_i8_fq6_s4) |x| x.deinit();
        if (p.nax_i8_fq6_s5) |x| x.deinit();
        if (p.nax_i8_pair1) |x| x.deinit();
        if (p.nax_i8_pair2_fq5) |x| x.deinit();
        if (p.nax_i8_pair2_fq6) |x| x.deinit();
        if (p.nax_i8_pair2_fin) |x| x.deinit();
        if (p.nax_i8_pair2_fin_rot) |x| x.deinit();
        if (p.moe_nax_fast_32_s4) |x| x.deinit();
        if (p.moe_nax_fast_32_s5) |x| x.deinit();
        if (p.moe_nax_fast_64_s4) |x| x.deinit();
        if (p.moe_nax_fast_64_s5) |x| x.deinit();
    }

    fn sync(e: mtl.ComputeEncoder) void {
        if (e.dispatchType() == .concurrent) e.barrier();
    }

    pub fn pickSplitK(n: u32, k: u32) u32 {
        const nblk = @max(@as(u32, 1), k / 128);
        const raw: u32 = if (n >= 65536) 4 else if (n >= 15360) 12 else if (n >= 7168) 8 else if (n >= 5120) 12 else if (n >= 2048) 24 else 32;
        return @min(nblk, raw);
    }

    pub fn pickMoeSplitK(n: u32, k: u32) u32 {
        const nblk = @max(@as(u32, 1), k / 128);
        const raw: u32 = if (n <= 1536 and k > 3072) 12 else if (n <= 1536 and k <= 3072) 24 else if (n > 1536 and k <= 1536) 4 else 8;
        return @min(nblk, raw);
    }

    pub const wave = @import("kernels_fitq2_exact_wave.zig");
    pub const decPartialBytes = wave.decPartialBytes;
    pub const encodeRotOnly = wave.encodeRotOnly;
    pub const encodeRowsOnly = wave.encodeRowsOnly;
    pub const encodeDecGemv = wave.encodeDecGemv;
    pub const encodeDecReduce = wave.encodeDecReduce;
    pub const encodeDecPeelFb = wave.encodeDecPeelFb;
    pub const encodeDecDirtyRot = wave.encodeDecDirtyRot;
    pub const encodeMoeDecGemv = wave.encodeMoeDecGemv;
    pub const encodeMoeDecReduce = wave.encodeMoeDecReduce;
    pub const encodeMoeDecPeelDirty = wave.encodeMoeDecPeelDirty;
    pub const encodeMoeRotDn = wave.encodeMoeRotDn;
    pub const dec = @import("kernels_fitq2_exact_dec.zig");
    pub const encodeRotEncDec = dec.encodeRotEncDec;
    pub const encodeWideRotEncDec = dec.encodeWideRotEncDec;
    pub const encodeWideWriteReadFastDec = dec.encodeWideWriteReadFastDec;
    pub const encodeDecReduceInline = dec.encodeDecReduceInline;
    pub const encodeMoeGuReduceCr2Inline = dec.encodeMoeGuReduceCr2Inline;
    pub const encodeMoeDecReduceInline = dec.encodeMoeDecReduceInline;
    pub const encodeCombineNormEncDec = dec.encodeCombineNormEncDec;

    pub fn bf16DenseExact(
        p: *const ExactPipelines,
        e: mtl.ComputeEncoder,
        x_ref: Ref,
        w_ref: Ref,
        y_ref: Ref,
        col_off: u32,
        out_f32: bool,
        rows: u32,
        k_dim: u32,
        n_dim: u32,
        x_stride: u32,
        y_stride: u32,
    ) void {
        const a = ExactArgs{
            .m = rows,
            .n = n_dim,
            .k = k_dim,
            .code = 0,
            .slices = 0,
            .split_k = 1,
            .dst_stride = y_stride,
            .col_off = col_off,
            .src_stride = x_stride,
            .out_f32 = @intFromBool(out_f32),
        };
        const prefill = out_f32 and rows >= 64 and n_dim >= 128;
        const nc: u32 = if (prefill) 8 else 2;
        e.setPipeline(if (prefill) p.bf16_exact_f32_nc8 else if (out_f32) p.bf16_exact_f32 else p.bf16_exact_bf16);
        e.setBuffer(x_ref.buf, x_ref.off, 0);
        e.setBuffer(w_ref.buf, w_ref.off, 1);
        e.setBuffer(y_ref.buf, y_ref.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((n_dim + 4 * nc - 1) / (4 * nc), (rows + 7) / 8, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn resetInd(p: *const ExactPipelines, e: mtl.ComputeEncoder, es: ExactScratch) void {
        e.setPipeline(p.reset_ind);
        e.setBuffer(es.ind.buf, es.ind.off, 0);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1, 1, 1));
        sync(e);
    }

    pub fn prepDense(
        p: *const ExactPipelines,
        e: mtl.ComputeEncoder,
        src: Ref,
        sign_in: ?Ref,
        rows: u32,
        src_stride: u32,
        k: u32,
        clamp_scale: f32,
        slices: u32,
        for_decode: bool,
        es: ExactScratch,
    ) void {
        const si = sign_in orelse es.dummy;
        const a = ExactArgs{
            .m = rows,
            .n = 0,
            .k = k,
            .code = 12,
            .slices = slices,
            .split_k = 1,
            .dst_stride = k,
            .col_off = 0,
            .src_stride = src_stride,
            .has_si = @intFromBool(sign_in != null),
            .flags = @intFromBool(for_decode),
            .clamp_scale = clamp_scale,
        };
        if (for_decode) {
            if (k <= 7168) {
                e.setPipeline(p.rot128_encode_dec);
                e.setBuffer(src.buf, src.off, 0);
                e.setBuffer(si.buf, si.off, 1);
                e.setBuffer(es.x_fb.buf, es.x_fb.off, 2);
                e.setBuffer(es.xlo.buf, es.xlo.off, 3);
                e.setBuffer(es.xhi.buf, es.xhi.off, 4);
                e.setBuffer(es.meta.buf, es.meta.off, 5);
                e.setValue(a, 6);
                e.setBuffer(es.peel_list.buf, es.peel_list.off, 7);
                e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 8);
                e.setBuffer(es.xmid.buf, es.xmid.off, 9);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
                sync(e);
                return;
            }
            p.encodeRotOnly(e, src, sign_in, rows, src_stride, k, clamp_scale, slices, es);
            sync(e);
            e.setPipeline(p.encode_rows_dec_fast);
            e.setBuffer(es.x_fb.buf, es.x_fb.off, 0);
            e.setBuffer(es.xlo.buf, es.xlo.off, 1);
            e.setBuffer(es.xmid.buf, es.xmid.off, 2);
            e.setBuffer(es.xhi.buf, es.xhi.off, 3);
            e.setBuffer(es.meta.buf, es.meta.off, 4);
            e.setBuffer(es.peel_list.buf, es.peel_list.off, 5);
            e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 6);
            e.setValue(a, 7);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
            sync(e);
            return;
        }
        p.encodeRotOnly(e, src, sign_in, rows, src_stride, k, clamp_scale, slices, es);
        sync(e);
        p.encodeRowsOnly(e, rows, k, slices, es);
        sync(e);
    }

    pub fn denseEncoded(
        p: *const ExactPipelines,
        e: mtl.ComputeEncoder,
        w: DenseW,
        dst: Ref,
        rows: u32,
        y_stride: u32,
        col_off: u32,
        out_f32: bool,
        slices: u32,
        es: ExactScratch,
    ) void {
        const so = w.out_signs orelse es.dummy;
        const do_rot_out = (w.rot_out == 128);
        const y_tgt = if (do_rot_out) es.y_raw else dst;
        const for_nax = (rows > max_decode_rows) and (p.nax_fq5_s4 != null);
        const sk: u32 = if (for_nax) 1 else pickSplitK(w.n, w.k);
        const a = ExactArgs{
            .m = rows,
            .n = w.n,
            .k = w.k,
            .code = w.code,
            .slices = slices,
            .split_k = sk,
            .dst_stride = if (do_rot_out) w.n else y_stride,
            .col_off = if (do_rot_out) 0 else col_off,
            .has_so = if (do_rot_out) 0 else @intFromBool(w.out_signs != null),
            .out_f32 = if (do_rot_out) 1 else @intFromBool(out_f32),
            .flags = if (do_rot_out) 16 else 0,
        };
        const ao = ExactArgs{
            .m = rows,
            .n = w.n,
            .k = w.k,
            .code = w.code,
            .slices = slices,
            .split_k = 1,
            .dst_stride = y_stride,
            .col_off = col_off,
            .has_so = @intFromBool(w.out_signs != null),
            .out_f32 = @intFromBool(out_f32),
        };
        var used_fused_rot = false;
        if (for_nax) {
            used_fused_rot = wave.runDenseNax(p, e, w, so, y_tgt, a, rows, slices, es, if (do_rot_out) dst else null, ao);
        } else {
            const dp = if (w.code == 14) p.dec_fq6 else p.dec_fq5;
            e.setPipeline(dp);
            e.setBuffer(w.streams.buf, w.streams.off, 0);
            e.setBuffer(w.s_row.buf, w.s_row.off, 1);
            e.setBuffer(so.buf, so.off, 2);
            e.setBuffer(es.xi.buf, es.xi.off, 3);
            e.setBuffer(es.xlo.buf, es.xlo.off, 4);
            e.setBuffer(es.xhi.buf, es.xhi.off, 5);
            e.setBuffer(es.meta.buf, es.meta.off, 6);
            e.setBuffer(y_tgt.buf, y_tgt.off, 7);
            e.setBuffer(es.partial.buf, es.partial.off, 8);
            e.setValue(a, 9);
            e.setBuffer(es.y_i64.buf, es.y_i64.off, 10);
            e.setBuffer(es.xmid.buf, es.xmid.off, 11);
            e.dispatchGroups(mtl.Size.of((w.n + 31) / 32, sk, 1), mtl.Size.of(32, 1, 1));
            sync(e);
            if (sk > 1) {
                const ao_r = ExactArgs{ .m = rows, .n = w.n, .k = w.k, .code = w.code, .slices = slices, .split_k = sk, .dst_stride = y_stride, .col_off = col_off, .has_so = @intFromBool(w.out_signs != null), .out_f32 = @intFromBool(out_f32) };
                if (do_rot_out) {
                    e.setPipeline(p.dense_reduce_sk_rot128_inline);
                    e.setBuffer(es.partial.buf, es.partial.off, 0);
                    e.setBuffer(w.s_row.buf, w.s_row.off, 1);
                    e.setBuffer(so.buf, so.off, 2);
                    e.setBuffer(es.meta.buf, es.meta.off, 3);
                    e.setBuffer(dst.buf, dst.off, 4);
                    e.setValue(ao_r, 5);
                    e.setBuffer(w.streams.buf, w.streams.off, 6);
                    e.setBuffer(es.x_fb.buf, es.x_fb.off, 7);
                    e.setBuffer(es.peel_list.buf, es.peel_list.off, 8);
                    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 9);
                    e.setBuffer(es.xi.buf, es.xi.off, 10);
                    e.dispatchGroups(mtl.Size.of(w.n >> 7, rows, 1), mtl.Size.of(128, 1, 1));
                } else {
                    e.setPipeline(p.dense_reduce_sk_inline);
                    e.setBuffer(es.partial.buf, es.partial.off, 0);
                    e.setBuffer(w.s_row.buf, w.s_row.off, 1);
                    e.setBuffer(so.buf, so.off, 2);
                    e.setBuffer(es.meta.buf, es.meta.off, 3);
                    e.setBuffer(dst.buf, dst.off, 4);
                    e.setValue(ao_r, 5);
                    e.setBuffer(w.streams.buf, w.streams.off, 6);
                    e.setBuffer(es.x_fb.buf, es.x_fb.off, 7);
                    e.setBuffer(es.peel_list.buf, es.peel_list.off, 8);
                    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 9);
                    e.setBuffer(es.xi.buf, es.xi.off, 10);
                    e.dispatchThreads(mtl.Size.of(@as(usize, rows) * w.n, 1, 1), mtl.Size.of(128, 1, 1));
                }
                sync(e);
                return;
            }
        }
        e.setPipeline(p.apply_peel_dense);
        e.setBuffer(w.streams.buf, w.streams.off, 0);
        e.setBuffer(w.s_row.buf, w.s_row.off, 1);
        e.setBuffer(so.buf, so.off, 2);
        e.setBuffer(es.meta.buf, es.meta.off, 3);
        e.setBuffer(es.y_i64.buf, es.y_i64.off, 4);
        e.setBuffer(es.peel_list.buf, es.peel_list.off, 5);
        e.setBuffer(es.peel_rows.buf, es.peel_rows.off, 6);
        e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 7);
        e.setBuffer(y_tgt.buf, y_tgt.off, 8);
        e.setValue(a, 9);
        e.dispatchIndirect(es.ind.buf, es.ind.off + 16, mtl.Size.of(128, 1, 1));
        e.setPipeline(p.dense_kulisch_fb);
        e.setBuffer(es.x_fb.buf, es.x_fb.off, 0);
        e.setBuffer(w.streams.buf, w.streams.off, 1);
        e.setBuffer(w.s_row.buf, w.s_row.off, 2);
        e.setBuffer(so.buf, so.off, 3);
        e.setBuffer(es.meta.buf, es.meta.off, 4);
        e.setBuffer(y_tgt.buf, y_tgt.off, 5);
        e.setValue(a, 6);
        e.dispatchIndirect(es.ind.buf, es.ind.off, mtl.Size.of(64, 1, 1));
        sync(e);
        if (do_rot_out) {
            if (used_fused_rot) {
                e.setPipeline(p.rot128_out_dirty);
                e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
                e.setBuffer(so.buf, so.off, 1);
                e.setBuffer(dst.buf, dst.off, 2);
                e.setValue(ao, 3);
                e.setBuffer(es.meta.buf, es.meta.off, 4);
                e.dispatchGroups(mtl.Size.of(((w.n >> 7) + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            } else if (!for_nax and sk > 1) {
                e.setPipeline(p.rot128_out_dirty);
                e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
                e.setBuffer(so.buf, so.off, 1);
                e.setBuffer(dst.buf, dst.off, 2);
                e.setValue(ao, 3);
                e.setBuffer(es.meta.buf, es.meta.off, 4);
                e.dispatchIndirect(es.ind.buf, es.ind.off + 64, mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(p.rot128_out);
                e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
                e.setBuffer(so.buf, so.off, 1);
                e.setBuffer(dst.buf, dst.off, 2);
                e.setValue(ao, 3);
                e.dispatchGroups(mtl.Size.of(((w.n >> 7) + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            }
            sync(e);
        }
    }

    pub fn dense(
        p: *const ExactPipelines,
        e: mtl.ComputeEncoder,
        src: Ref,
        w: DenseW,
        dst: Ref,
        rows: u32,
        src_stride: u32,
        y_stride: u32,
        col_off: u32,
        out_f32: bool,
        clamp_scale: f32,
        slices: u32,
        es: ExactScratch,
    ) void {
        const out_sz: usize = if (out_f32) 4 else 2;
        var r0: u32 = 0;
        while (r0 < rows) {
            const ch = @min(chunk_cap, rows - r0);
            const x_ch = src.at(@as(usize, r0) * src_stride * 2);
            const y_ch = dst.at(@as(usize, r0) * y_stride * out_sz);
            const for_dec = (ch <= max_decode_rows) or (p.nax_fq5_s4 == null);
            p.prepDense(e, x_ch, w.sign_in, ch, src_stride, w.k, clamp_scale, slices, for_dec, es);
            p.denseEncoded(e, w, y_ch, ch, y_stride, col_off, out_f32, slices, es);
            r0 += ch;
        }
    }

    pub const moeChunk = wave.moeChunk;
};
