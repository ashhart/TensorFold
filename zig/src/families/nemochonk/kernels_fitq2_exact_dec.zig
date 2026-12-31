//! Fused M<=4 per-BK=128 exact-rounded FITQ 2.0 decode encoder and inline reducer dispatch.
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");
const kf = @import("kernels_fitq2.zig");
const ke = @import("kernels_fitq2_exact.zig");

const Ref = abi.Ref;
const MoeW = kf.MoeW;
const ExactArgs = ke.ExactArgs;
const ExactScratch = ke.ExactScratch;
const ExactPipelines = ke.ExactPipelines;
const DecOp = ke.DecOp;

pub fn encodeRotEncDec(p: *const ExactPipelines, e: mtl.ComputeEncoder, src: Ref, sign_in: ?Ref, rows: u32, src_stride: u32, k: u32, clamp_scale: f32, slices: u32, es: ExactScratch) void {
    if (k > 7168) {
        const a_f = ExactArgs{ .m = rows, .n = 0, .k = k, .code = 12, .slices = slices, .split_k = 1, .dst_stride = k, .col_off = 0, .src_stride = src_stride, .has_si = @intFromBool(sign_in != null), .flags = 1, .clamp_scale = clamp_scale };
        p.encodeRotOnly(e, src, sign_in, rows, src_stride, k, clamp_scale, slices, es);
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(p.encode_rows_dec_fast);
        e.setBuffer(es.x_fb.buf, es.x_fb.off, 0);
        e.setBuffer(es.xlo.buf, es.xlo.off, 1);
        e.setBuffer(es.xmid.buf, es.xmid.off, 2);
        e.setBuffer(es.xhi.buf, es.xhi.off, 3);
        e.setBuffer(es.meta.buf, es.meta.off, 4);
        e.setBuffer(es.peel_list.buf, es.peel_list.off, 5);
        e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 6);
        e.setValue(a_f, 7);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
        return;
    }
    const si = sign_in orelse es.dummy;
    const a = ExactArgs{ .m = rows, .n = 0, .k = k, .code = if (sign_in == null or k == 1536) 9 else 12, .slices = slices, .split_k = 1, .dst_stride = k, .col_off = 0, .src_stride = src_stride, .has_si = @intFromBool(sign_in != null), .flags = 1, .clamp_scale = clamp_scale };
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
}

pub fn encodeWideRotEncDec(
    p: *const ExactPipelines,
    e: mtl.ComputeEncoder,
    streams: Ref,
    update: Ref,
    norm_w: Ref,
    out1: Ref,
    out1_aux: Ref,
    sign_in: ?Ref,
    rows: u32,
    k: u32,
    slices: u32,
    wide_args: abi.WideFastArgs,
    es: ExactScratch,
    tmp_src: Ref,
    pairs: u32,
    k_b: u32,
    es_b: ExactScratch,
) void {
    const si = sign_in orelse es.dummy;
    const a = ExactArgs{
        .m = rows,
        .n = 0,
        .k = k,
        .code = if (sign_in == null or k == 1536) 9 else 12,
        .slices = slices,
        .split_k = 1,
        .dst_stride = k,
        .col_off = 0,
        .src_stride = k,
        .has_si = @intFromBool(sign_in != null),
        .flags = 1,
        .clamp_scale = 0.0,
    };
    const b = ExactArgs{
        .m = pairs,
        .n = 0,
        .k = k_b,
        .code = 9,
        .slices = slices,
        .split_k = 1,
        .dst_stride = k_b,
        .col_off = 0,
        .src_stride = k_b,
        .has_si = 0,
        .flags = 1,
        .clamp_scale = 0.0,
    };
    e.setPipeline(p.wide_rot128_encode_dec);
    e.setBuffer(streams.buf, streams.off, 0);
    e.setBuffer(update.buf, update.off, 1);
    e.setBuffer(norm_w.buf, norm_w.off, 2);
    e.setBuffer(out1.buf, out1.off, 3);
    e.setBuffer(out1_aux.buf, out1_aux.off, 4);
    e.setBuffer(si.buf, si.off, 5);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 6);
    e.setBuffer(es.xlo.buf, es.xlo.off, 7);
    e.setBuffer(es.xhi.buf, es.xhi.off, 8);
    e.setBuffer(es.xmid.buf, es.xmid.off, 9);
    e.setBuffer(es.meta.buf, es.meta.off, 10);
    e.setBuffer(es.peel_list.buf, es.peel_list.off, 11);
    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 12);
    e.setValue(wide_args, 13);
    e.setValue(a, 14);
    e.setBuffer(tmp_src.buf, tmp_src.off, 15);
    e.setBuffer(es_b.x_fb.buf, es_b.x_fb.off, 16);
    e.setBuffer(es_b.xlo.buf, es_b.xlo.off, 17);
    e.setBuffer(es_b.xhi.buf, es_b.xhi.off, 18);
    e.setBuffer(es_b.xmid.buf, es_b.xmid.off, 19);
    e.setBuffer(es_b.meta.buf, es_b.meta.off, 20);
    e.setBuffer(es_b.peel_list.buf, es_b.peel_list.off, 21);
    e.setBuffer(es_b.peel_meta.buf, es_b.peel_meta.off, 22);
    e.setValue(b, 23);
    e.dispatchGroups(mtl.Size.of(rows + pairs, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn encodeWideWriteReadFastDec(
    p: *const ExactPipelines,
    e: mtl.ComputeEncoder,
    streams: Ref,
    update: Ref,
    extra: Ref,
    norm_w1: Ref,
    out1: Ref,
    norm_w2: Ref,
    out2: Ref,
    out1_aux: Ref,
    out2_aux: Ref,
    args: abi.WideFastArgs,
) void {
    e.setPipeline(p.wide_write_read_fast_dec);
    e.setBuffer(streams.buf, streams.off, 0);
    e.setBuffer(update.buf, update.off, 1);
    e.setBuffer(extra.buf, extra.off, 2);
    e.setBuffer(norm_w1.buf, norm_w1.off, 3);
    e.setBuffer(out1.buf, out1.off, 4);
    e.setBuffer(norm_w2.buf, norm_w2.off, 5);
    e.setBuffer(out2.buf, out2.off, 6);
    e.setBuffer(out1_aux.buf, out1_aux.off, 7);
    e.setBuffer(out2_aux.buf, out2_aux.off, 8);
    e.setValue(args, 9);
    e.dispatchGroups(mtl.Size.of(args.rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn encodeDecReduceInline(p: *const ExactPipelines, e: mtl.ComputeEncoder, op: DecOp, rows: u32, slices: u32) void {
    const sk = ExactPipelines.pickSplitK(op.w.n, op.w.k);
    const so = op.w.out_signs orelse op.es.dummy;
    const do_rot = (op.w.rot_out == 128);
    const ao_r = ExactArgs{ .m = rows, .n = op.w.n, .k = op.w.k, .code = op.w.code, .slices = slices, .split_k = sk, .dst_stride = op.y_stride, .col_off = op.col_off, .has_so = @intFromBool(op.w.out_signs != null), .out_f32 = @intFromBool(op.out_f32), .flags = if (do_rot) 16 else 0 };
    if (do_rot) {
        e.setPipeline(p.dense_reduce_sk_rot128_inline);
        e.setBuffer(op.es.partial.buf, op.es.partial.off + op.p_off, 0);
        e.setBuffer(op.w.s_row.buf, op.w.s_row.off, 1);
        e.setBuffer(so.buf, so.off, 2);
        e.setBuffer(op.es.meta.buf, op.es.meta.off, 3);
        e.setBuffer(op.dst.buf, op.dst.off, 4);
        e.setValue(ao_r, 5);
        e.setBuffer(op.w.streams.buf, op.w.streams.off, 6);
        e.setBuffer(op.es.x_fb.buf, op.es.x_fb.off, 7);
        e.setBuffer(op.es.peel_list.buf, op.es.peel_list.off, 8);
        e.setBuffer(op.es.peel_meta.buf, op.es.peel_meta.off, 9);
        e.setBuffer(op.es.xi.buf, op.es.xi.off, 10);
        e.dispatchGroups(mtl.Size.of(op.w.n >> 7, rows, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(p.dense_reduce_sk_inline);
        e.setBuffer(op.es.partial.buf, op.es.partial.off + op.p_off, 0);
        e.setBuffer(op.w.s_row.buf, op.w.s_row.off, 1);
        e.setBuffer(so.buf, so.off, 2);
        e.setBuffer(op.es.meta.buf, op.es.meta.off, 3);
        e.setBuffer(op.dst.buf, op.dst.off, 4);
        e.setValue(ao_r, 5);
        e.setBuffer(op.w.streams.buf, op.w.streams.off, 6);
        e.setBuffer(op.es.x_fb.buf, op.es.x_fb.off, 7);
        e.setBuffer(op.es.peel_list.buf, op.es.peel_list.off, 8);
        e.setBuffer(op.es.peel_meta.buf, op.es.peel_meta.off, 9);
        e.setBuffer(op.es.xi.buf, op.es.xi.off, 10);
        e.dispatchThreads(mtl.Size.of(@as(usize, rows) * op.w.n, 1, 1), mtl.Size.of(128, 1, 1));
    }
}

pub fn encodeMoeGuReduceCr2Inline(
    p: *const ExactPipelines,
    e: mtl.ComputeEncoder,
    mw: *const MoeW,
    tids: Ref,
    pairs: u32,
    topk: u32,
    clamp_scale: f32,
    slices: u32,
    sk_gu: u32,
    es_in: ExactScratch,
    dst: Ref,
) void {
    const a = ExactArgs{ .m = pairs, .n = mw.inter, .k = mw.latent, .code = 9, .slices = slices, .split_k = sk_gu, .dst_stride = mw.inter, .col_off = 0, .top_k = topk, .num_experts = mw.experts, .flags = 8, .clamp_scale = clamp_scale };
    e.setPipeline(p.moe_gu_reduce_cr2_inline);
    e.setBuffer(es_in.partial.buf, es_in.partial.off, 0);
    e.setBuffer(mw.s_slab, 0, 1);
    e.setBuffer(mw.gu_descs, 0, 2);
    e.setBuffer(mw.dn_descs, 0, 3);
    e.setBuffer(tids.buf, tids.off, 4);
    e.setBuffer(es_in.meta.buf, es_in.meta.off, 5);
    e.setBuffer(dst.buf, dst.off, 6);
    e.setValue(a, 7);
    e.setBuffer(mw.w_slab0, 0, 8);
    e.setBuffer(mw.w_slab1, 0, 9);
    e.setBuffer(es_in.x_fb.buf, es_in.x_fb.off, 10);
    e.setBuffer(es_in.peel_list.buf, es_in.peel_list.off, 11);
    e.setBuffer(es_in.peel_meta.buf, es_in.peel_meta.off, 12);
    e.setBuffer(es_in.xi.buf, es_in.xi.off, 13);
    e.dispatchGroups(mtl.Size.of(mw.inter >> 7, pairs, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeMoeDecReduceInline(p: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, descs: mtl.Buffer, tids: Ref, y_out: Ref, a_in: ExactArgs, es: ExactScratch, meta_in: Ref, x_fb_in: Ref, plist_in: Ref, pmeta_in: Ref) void {
    e.setPipeline(p.moe_reduce_sk_rot128_inline);
    e.setBuffer(es.partial.buf, es.partial.off, 0);
    e.setBuffer(mw.s_slab, 0, 1);
    e.setBuffer(descs, 0, 2);
    e.setBuffer(tids.buf, tids.off, 3);
    e.setBuffer(meta_in.buf, meta_in.off, 4);
    e.setBuffer(y_out.buf, y_out.off, 5);
    e.setValue(a_in, 6);
    e.setBuffer(mw.w_slab0, 0, 7);
    e.setBuffer(mw.w_slab1, 0, 8);
    e.setBuffer(x_fb_in.buf, x_fb_in.off, 9);
    e.setBuffer(plist_in.buf, plist_in.off, 10);
    e.setBuffer(pmeta_in.buf, pmeta_in.off, 11);
    e.setBuffer(es.xi.buf, es.xi.off, 12);
    e.dispatchGroups(mtl.Size.of(a_in.n >> 7, a_in.m, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeCombineNormEncDec(p: *const ExactPipelines, e: mtl.ComputeEncoder, xout: Ref, tw: Ref, norm_w: Ref, sign_in: ?Ref, rows: u32, n: u32, topk: u32, eps: f32, slices: u32, es: ExactScratch) void {
    const si = sign_in orelse es.dummy;
    const a = ExactArgs{ .m = rows, .n = n, .k = n, .code = 12, .slices = slices, .split_k = 1, .dst_stride = n, .col_off = 0, .has_si = @intFromBool(sign_in != null), .top_k = topk, .clamp_scale = eps };
    e.setPipeline(p.combine_norm_encode_dec);
    e.setBuffer(xout.buf, xout.off, 0);
    e.setBuffer(tw.buf, tw.off, 1);
    e.setBuffer(norm_w.buf, norm_w.off, 2);
    e.setBuffer(si.buf, si.off, 3);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 4);
    e.setBuffer(es.xlo.buf, es.xlo.off, 5);
    e.setBuffer(es.xhi.buf, es.xhi.off, 6);
    e.setBuffer(es.meta.buf, es.meta.off, 7);
    e.setValue(a, 8);
    e.setBuffer(es.peel_list.buf, es.peel_list.off, 9);
    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 10);
    e.setBuffer(es.xmid.buf, es.xmid.off, 11);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(384, 1, 1));
}
