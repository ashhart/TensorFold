//! Concurrent decode wave helpers for exact-rounded FITQ 2.0 NemoChonk dispatch.
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");
const kf = @import("kernels_fitq2.zig");
const ke = @import("kernels_fitq2_exact.zig");

const Ref = abi.Ref;
const DenseW = kf.DenseW;
const MoeW = kf.MoeW;
const ExactArgs = ke.ExactArgs;
const ExactScratch = ke.ExactScratch;
const ExactPipelines = ke.ExactPipelines;
const DecOp = ke.DecOp;
const max_decode_rows = ke.max_decode_rows;

fn pickSplitK(n: u32, k: u32) u32 {
    return ExactPipelines.pickSplitK(n, k);
}
fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub fn decPartialBytes(rows: u32, w: DenseW) usize {
    const sk = pickSplitK(w.n, w.k);
    return (@as(usize, rows) * sk * w.n * 8 + 255) & ~@as(usize, 255);
}

pub fn encodeRotOnly(p: *const ExactPipelines, e: mtl.ComputeEncoder, src: Ref, sign_in: ?Ref, rows: u32, src_stride: u32, k: u32, clamp_scale: f32, slices: u32, es: ExactScratch) void {
    const si = sign_in orelse es.dummy;
    const a = ExactArgs{ .m = rows, .n = 0, .k = k, .code = 12, .slices = slices, .split_k = 1, .dst_stride = k, .col_off = 0, .src_stride = src_stride, .has_si = @intFromBool(sign_in != null), .flags = 1, .clamp_scale = clamp_scale };
    e.setPipeline(p.rot128_f32);
    e.setBuffer(src.buf, src.off, 0);
    e.setBuffer(si.buf, si.off, 1);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 2);
    e.setValue(a, 3);
    e.setBuffer(es.ind.buf, es.ind.off, 4);
    e.dispatchGroups(mtl.Size.of(((k >> 7) + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeRowsOnly(p: *const ExactPipelines, e: mtl.ComputeEncoder, rows: u32, k: u32, slices: u32, es: ExactScratch) void {
    const a = ExactArgs{ .m = rows, .n = 0, .k = k, .code = 12, .slices = slices, .split_k = 1, .dst_stride = k, .col_off = 0, .src_stride = k, .flags = 0 };
    e.setPipeline(p.encode_rows);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 0);
    e.setBuffer(es.xs.buf, es.xs.off, 1);
    e.setBuffer(es.xi.buf, es.xi.off, 2);
    e.setBuffer(es.xlo.buf, es.xlo.off, 3);
    e.setBuffer(es.xhi.buf, es.xhi.off, 4);
    e.setBuffer(es.meta.buf, es.meta.off, 5);
    e.setValue(a, 6);
    e.setBuffer(es.peel_list.buf, es.peel_list.off, 7);
    e.setBuffer(es.peel_rows.buf, es.peel_rows.off, 8);
    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 9);
    e.setBuffer(es.ind.buf, es.ind.off, 10);
    e.setBuffer(es.xmid.buf, es.xmid.off, 11);
    e.dispatchGroups(mtl.Size.of((rows + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeDecGemv(p: *const ExactPipelines, e: mtl.ComputeEncoder, op: DecOp, rows: u32, slices: u32) void {
    const so = op.w.out_signs orelse op.es.dummy;
    const do_rot = (op.w.rot_out == 128);
    const y_tgt = if (do_rot) op.es.y_raw.at(op.y_off) else op.dst;
    const sk = pickSplitK(op.w.n, op.w.k);
    const a = ExactArgs{ .m = rows, .n = op.w.n, .k = op.w.k, .code = op.w.code, .slices = slices, .split_k = sk, .dst_stride = if (do_rot) op.w.n else op.y_stride, .col_off = if (do_rot) 0 else op.col_off, .has_so = if (do_rot) 0 else @intFromBool(op.w.out_signs != null), .out_f32 = if (do_rot) 1 else @intFromBool(op.out_f32), .flags = if (do_rot) 16 else 0 };
    e.setPipeline(if (op.w.code == 14) p.dec_fq6 else p.dec_fq5);
    e.setBuffer(op.w.streams.buf, op.w.streams.off, 0);
    e.setBuffer(op.w.s_row.buf, op.w.s_row.off, 1);
    e.setBuffer(so.buf, so.off, 2);
    e.setBuffer(op.es.xi.buf, op.es.xi.off, 3);
    e.setBuffer(op.es.xlo.buf, op.es.xlo.off, 4);
    e.setBuffer(op.es.xhi.buf, op.es.xhi.off, 5);
    e.setBuffer(op.es.meta.buf, op.es.meta.off, 6);
    e.setBuffer(y_tgt.buf, y_tgt.off, 7);
    e.setBuffer(op.es.partial.buf, op.es.partial.off + op.p_off, 8);
    e.setValue(a, 9);
    e.setBuffer(op.es.y_i64.buf, op.es.y_i64.off + op.y_off * 2, 10);
    e.setBuffer(op.es.xmid.buf, op.es.xmid.off, 11);
    e.dispatchGroups(mtl.Size.of((op.w.n + 31) / 32, sk, 1), mtl.Size.of(32, 1, 1));
}

pub fn encodeDecReduce(p: *const ExactPipelines, e: mtl.ComputeEncoder, op: DecOp, rows: u32, slices: u32) void {
    const sk = pickSplitK(op.w.n, op.w.k);
    if (sk <= 1) return;
    const so = op.w.out_signs orelse op.es.dummy;
    const do_rot = (op.w.rot_out == 128);
    if (do_rot) {
        const ao_r = ExactArgs{ .m = rows, .n = op.w.n, .k = op.w.k, .code = op.w.code, .slices = slices, .split_k = sk, .dst_stride = op.y_stride, .col_off = op.col_off, .has_so = @intFromBool(op.w.out_signs != null), .out_f32 = @intFromBool(op.out_f32) };
        e.setPipeline(p.dense_reduce_sk_rot128);
        e.setBuffer(op.es.partial.buf, op.es.partial.off + op.p_off, 0);
        e.setBuffer(op.w.s_row.buf, op.w.s_row.off, 1);
        e.setBuffer(so.buf, so.off, 2);
        e.setBuffer(op.es.meta.buf, op.es.meta.off, 3);
        e.setBuffer(op.dst.buf, op.dst.off, 4);
        e.setValue(ao_r, 5);
        e.setBuffer(op.es.y_i64.buf, op.es.y_i64.off + op.y_off * 2, 6);
        e.dispatchGroups(mtl.Size.of(op.w.n >> 7, rows, 1), mtl.Size.of(128, 1, 1));
    } else {
        const a = ExactArgs{ .m = rows, .n = op.w.n, .k = op.w.k, .code = op.w.code, .slices = slices, .split_k = sk, .dst_stride = op.y_stride, .col_off = op.col_off, .has_so = @intFromBool(op.w.out_signs != null), .out_f32 = @intFromBool(op.out_f32) };
        e.setPipeline(p.dense_reduce_sk);
        e.setBuffer(op.es.partial.buf, op.es.partial.off + op.p_off, 0);
        e.setBuffer(op.w.s_row.buf, op.w.s_row.off, 1);
        e.setBuffer(so.buf, so.off, 2);
        e.setBuffer(op.es.meta.buf, op.es.meta.off, 3);
        e.setBuffer(op.dst.buf, op.dst.off, 4);
        e.setValue(a, 5);
        e.setBuffer(op.es.y_i64.buf, op.es.y_i64.off + op.y_off * 2, 6);
        e.dispatchThreads(mtl.Size.of(@as(usize, rows) * op.w.n, 1, 1), mtl.Size.of(128, 1, 1));
    }
}

pub fn encodeDecPeelFb(p: *const ExactPipelines, e: mtl.ComputeEncoder, op: DecOp, rows: u32, slices: u32) void {
    const so = op.w.out_signs orelse op.es.dummy;
    const do_rot = (op.w.rot_out == 128);
    const y_tgt = if (do_rot) op.es.y_raw.at(op.y_off) else op.dst;
    const sk = pickSplitK(op.w.n, op.w.k);
    const a = ExactArgs{ .m = rows, .n = op.w.n, .k = op.w.k, .code = op.w.code, .slices = slices, .split_k = sk, .dst_stride = if (do_rot) op.w.n else op.y_stride, .col_off = if (do_rot) 0 else op.col_off, .has_so = if (do_rot) 0 else @intFromBool(op.w.out_signs != null), .out_f32 = if (do_rot) 1 else @intFromBool(op.out_f32), .flags = if (do_rot) 16 else 0 };
    e.setPipeline(p.apply_peel_dense);
    e.setBuffer(op.w.streams.buf, op.w.streams.off, 0);
    e.setBuffer(op.w.s_row.buf, op.w.s_row.off, 1);
    e.setBuffer(so.buf, so.off, 2);
    e.setBuffer(op.es.meta.buf, op.es.meta.off, 3);
    e.setBuffer(op.es.y_i64.buf, op.es.y_i64.off + op.y_off * 2, 4);
    e.setBuffer(op.es.peel_list.buf, op.es.peel_list.off, 5);
    e.setBuffer(op.es.peel_rows.buf, op.es.peel_rows.off, 6);
    e.setBuffer(op.es.peel_meta.buf, op.es.peel_meta.off, 7);
    e.setBuffer(y_tgt.buf, y_tgt.off, 8);
    e.setValue(a, 9);
    e.dispatchIndirect(op.es.ind.buf, op.es.ind.off + 16, mtl.Size.of(128, 1, 1));
    e.setPipeline(p.dense_kulisch_fb);
    e.setBuffer(op.es.x_fb.buf, op.es.x_fb.off, 0);
    e.setBuffer(op.w.streams.buf, op.w.streams.off, 1);
    e.setBuffer(op.w.s_row.buf, op.w.s_row.off, 2);
    e.setBuffer(so.buf, so.off, 3);
    e.setBuffer(op.es.meta.buf, op.es.meta.off, 4);
    e.setBuffer(y_tgt.buf, y_tgt.off, 5);
    e.setValue(a, 6);
    e.dispatchIndirect(op.es.ind.buf, op.es.ind.off, mtl.Size.of(64, 1, 1));
}

pub fn encodeDecDirtyRot(p: *const ExactPipelines, e: mtl.ComputeEncoder, op: DecOp, rows: u32, slices: u32) void {
    if (op.w.rot_out != 128) return;
    const so = op.w.out_signs orelse op.es.dummy;
    const sk = pickSplitK(op.w.n, op.w.k);
    const ao = ExactArgs{ .m = rows, .n = op.w.n, .k = op.w.k, .code = op.w.code, .slices = slices, .split_k = sk, .dst_stride = op.y_stride, .col_off = op.col_off, .has_so = @intFromBool(op.w.out_signs != null), .out_f32 = @intFromBool(op.out_f32) };
    e.setPipeline(p.rot128_out_dirty);
    e.setBuffer(op.es.y_raw.buf, op.es.y_raw.off + op.y_off, 0);
    e.setBuffer(so.buf, so.off, 1);
    e.setBuffer(op.dst.buf, op.dst.off, 2);
    e.setValue(ao, 3);
    e.setBuffer(op.es.meta.buf, op.es.meta.off, 4);
    e.dispatchIndirect(op.es.ind.buf, op.es.ind.off + 64, mtl.Size.of(128, 1, 1));
}

pub fn encodeMoeDecGemv(p: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, descs: mtl.Buffer, tids: Ref, y_out: Ref, a_in: ExactArgs, es: ExactScratch) void {
    var a = a_in;
    a.flags |= 16;
    a.has_so = 0;
    a.out_f32 = 1;
    e.setPipeline(p.moe_dec_fq3p5);
    e.setBuffer(mw.w_slab0, 0, 0);
    e.setBuffer(mw.w_slab1, 0, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(descs, 0, 3);
    e.setBuffer(tids.buf, tids.off, 4);
    e.setBuffer(es.xi.buf, es.xi.off, 5);
    e.setBuffer(es.xlo.buf, es.xlo.off, 6);
    e.setBuffer(es.xhi.buf, es.xhi.off, 7);
    e.setBuffer(es.meta.buf, es.meta.off, 8);
    e.setBuffer(if (a.split_k > 1) y_out.buf else es.y_raw.buf, if (a.split_k > 1) y_out.off else es.y_raw.off, 9);
    e.setBuffer(es.partial.buf, es.partial.off, 10);
    e.setValue(a, 11);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 12);
    e.setBuffer(es.xmid.buf, es.xmid.off, 13);
    e.dispatchGroups(mtl.Size.of((a.n + 63) / 64, a.split_k, a.m), mtl.Size.of(64, 1, 1));
}

pub fn encodeMoeDecReduce(p: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, descs: mtl.Buffer, tids: Ref, y_out: Ref, a_in: ExactArgs, es: ExactScratch) void {
    if (a_in.split_k <= 1) return;
    e.setPipeline(p.moe_reduce_sk_rot128);
    e.setBuffer(es.partial.buf, es.partial.off, 0);
    e.setBuffer(mw.s_slab, 0, 1);
    e.setBuffer(descs, 0, 2);
    e.setBuffer(tids.buf, tids.off, 3);
    e.setBuffer(es.meta.buf, es.meta.off, 4);
    e.setBuffer(y_out.buf, y_out.off, 5);
    e.setValue(a_in, 6);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 7);
    e.dispatchGroups(mtl.Size.of(a_in.n >> 7, a_in.m, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeMoeDecPeelDirty(p: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, descs: mtl.Buffer, tids: Ref, y_out: Ref, a_in: ExactArgs, es: ExactScratch) void {
    var a = a_in;
    a.flags |= 16;
    a.has_so = 0;
    a.out_f32 = 1;
    e.setPipeline(p.apply_peel_moe);
    e.setBuffer(mw.w_slab0, 0, 0);
    e.setBuffer(mw.w_slab1, 0, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(descs, 0, 3);
    e.setBuffer(tids.buf, tids.off, 4);
    e.setBuffer(es.rids.buf, es.rids.off, 5);
    e.setBuffer(es.meta.buf, es.meta.off, 6);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 7);
    e.setBuffer(es.peel_list.buf, es.peel_list.off, 8);
    e.setBuffer(es.peel_rows.buf, es.peel_rows.off, 9);
    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 10);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 11);
    e.setValue(a, 12);
    e.dispatchIndirect(es.ind.buf, es.ind.off + 16, mtl.Size.of(128, 1, 1));
    e.setPipeline(p.moe_kulisch_fb);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 0);
    e.setBuffer(mw.w_slab0, 0, 1);
    e.setBuffer(mw.w_slab1, 0, 2);
    e.setBuffer(mw.s_slab, 0, 3);
    e.setBuffer(descs, 0, 4);
    e.setBuffer(tids.buf, tids.off, 5);
    e.setBuffer(es.rids.buf, es.rids.off, 6);
    e.setBuffer(es.meta.buf, es.meta.off, 7);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 8);
    e.setValue(a, 9);
    e.dispatchIndirect(es.ind.buf, es.ind.off, mtl.Size.of(64, 1, 1));
    sync(e);
    e.setPipeline(p.moe_rot128_out_dirty);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
    e.setBuffer(mw.s_slab, 0, 1);
    e.setBuffer(descs, 0, 2);
    e.setBuffer(tids.buf, tids.off, 3);
    e.setBuffer(y_out.buf, y_out.off, 4);
    e.setValue(a_in, 5);
    e.setBuffer(es.meta.buf, es.meta.off, 6);
    e.dispatchIndirect(es.ind.buf, es.ind.off + 64, mtl.Size.of(128, 1, 1));
}

pub fn encodeMoeRotDn(p: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, pairs: u32, topk: u32, clamp_scale: f32, slices: u32, tids: Ref, es: ExactScratch) void {
    const a_dprep = ExactArgs{ .m = pairs, .n = mw.latent, .k = mw.inter, .code = 9, .slices = slices, .split_k = 1, .dst_stride = mw.inter, .col_off = 0, .top_k = topk, .num_experts = mw.experts, .flags = 1, .clamp_scale = clamp_scale };
    e.setPipeline(p.moe_rot128_dn);
    e.setBuffer(es.tmp_gu.buf, es.tmp_gu.off, 0);
    e.setBuffer(mw.s_slab, 0, 1);
    e.setBuffer(mw.dn_descs, 0, 2);
    e.setBuffer(tids.buf, tids.off, 3);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 4);
    e.setValue(a_dprep, 5);
    e.setBuffer(es.ind.buf, es.ind.off, 6);
    e.dispatchGroups(mtl.Size.of(((mw.inter >> 7) + 3) / 4, pairs, 1), mtl.Size.of(128, 1, 1));
}

pub fn moeChunk(
    p: *const ExactPipelines,
    e: mtl.ComputeEncoder,
    mw: *const MoeW,
    lat_in: Ref,
    tids: Ref,
    xp_out: Ref,
    rows: u32,
    topk: u32,
    clamp_scale: f32,
    slices: u32,
    es: ExactScratch,
) void {
    const pairs = rows * topk;
    if (rows <= max_decode_rows or p.moe_nax_32_s4 == null) {
        // Single parallel launch for ALL pairs (rows * topk) in BOTH GU (flags=8) and DN!
        p.prepDense(e, lat_in, mw.shared_gu_sign_in, rows, mw.latent, mw.latent, 0.0, slices, true, es);
        const sk_gu = ExactPipelines.pickMoeSplitK(mw.inter, mw.latent);
        const a_g = ExactArgs{ .m = pairs, .n = mw.inter, .k = mw.latent, .code = 9, .slices = slices, .split_k = sk_gu, .dst_stride = mw.inter, .col_off = 0, .top_k = topk, .num_experts = mw.experts, .flags = 8 };
        encodeMoeDecGemv(p, e, mw, mw.gu_descs, tids, es.tmp_gu, a_g, es);
        sync(e);
        p.encodeMoeGuReduceCr2Inline(e, mw, tids, pairs, topk, clamp_scale, slices, sk_gu, es, es.tmp_gu);
        sync(e);
        p.encodeRotEncDec(e, es.tmp_gu, null, pairs, mw.inter, mw.inter, 0.0, slices, es);
        sync(e);
        const a_d = ExactArgs{ .m = pairs, .n = mw.latent, .k = mw.inter, .code = 9, .slices = slices, .split_k = ExactPipelines.pickMoeSplitK(mw.latent, mw.inter), .dst_stride = mw.latent, .col_off = 0, .top_k = topk, .num_experts = mw.experts };
        runMoePairDec(p, e, mw, mw.dn_descs, tids, xp_out, a_d, es);
        return;
    }
    const avg_tpe: u32 = pairs / @max(mw.experts, 1);
    const grid_y: u32 = 2;
    const bm: u32 = if (avg_tpe >= 32) 64 else 32;
    const use_fast = (slices >= 4) and (p.moe_nax_fast_64_s5 != null);
    const dn_slices: u32 = if (use_fast and mw.inter == 7168) 4 else slices;
    const a_bk = ExactArgs{ .m = pairs, .n = if (use_fast) mw.inter else 0, .k = if (use_fast) mw.latent else 0, .code = 9, .slices = slices, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = topk, .num_experts = mw.experts, .pad0 = bm };
    e.setPipeline(p.bucket_build);
    e.setBuffer(tids.buf, tids.off, 0);
    e.setBuffer(es.boff.buf, es.boff.off, 1);
    e.setBuffer(es.bcnt.buf, es.bcnt.off, 2);
    e.setBuffer(es.rids.buf, es.rids.off, 3);
    e.setBuffer(es.cur.buf, es.cur.off, 4);
    e.setValue(a_bk, 5);
    e.setBuffer(es.ind.buf, es.ind.off, 6);
    e.setBuffer(es.xi.buf, es.xi.off, 7);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    sync(e);

    const np_dn = if (use_fast)
        (if (bm == 64) (if (dn_slices >= 5) p.moe_nax_fast_64_s5.? else p.moe_nax_fast_64_s4.?) else (if (dn_slices >= 5) p.moe_nax_fast_32_s5.? else p.moe_nax_fast_32_s4.?))
    else if (bm == 64)
        (if (slices >= 5) p.moe_nax_64_s5.? else if (slices >= 4) p.moe_nax_64_s4.? else p.moe_nax_64_s3.?)
    else
        (if (slices >= 5) p.moe_nax_32_s5.? else if (slices >= 4) p.moe_nax_32_s4.? else p.moe_nax_32_s3.?);
    const np_gu = if (use_fast)
        (if (bm == 64) p.moe_nax_fast_64_s4.? else p.moe_nax_fast_32_s4.?)
    else
        np_dn;
    const gu_slices: u32 = if (use_fast) 4 else slices;
    const fast_nthr: usize = if (bm == 64) 256 else 128;

    const a_gu = ExactArgs{ .m = pairs, .n = mw.inter, .k = mw.latent, .code = 9, .slices = gu_slices, .split_k = 1, .dst_stride = mw.inter, .col_off = 0, .has_si = 1, .top_k = topk, .num_experts = mw.experts, .grid_y = grid_y, .flags = 4 };
    e.setPipeline(p.moe_gather_encode);
    e.setBuffer(lat_in.buf, lat_in.off, 0);
    e.setBuffer(mw.shared_gu_sign_in.buf, mw.shared_gu_sign_in.off, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(mw.gu_descs, 0, 3);
    e.setBuffer(tids.buf, tids.off, 4);
    e.setBuffer(es.rids.buf, es.rids.off, 5);
    e.setBuffer(es.xs.buf, es.xs.off, 6);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 7);
    e.setBuffer(es.meta.buf, es.meta.off, 8);
    e.setValue(a_gu, 9);
    e.setBuffer(es.peel_list.buf, es.peel_list.off, 10);
    e.setBuffer(es.peel_rows.buf, es.peel_rows.off, 11);
    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 12);
    e.setBuffer(es.ind.buf, es.ind.off, 13);
    e.dispatchGroups(mtl.Size.of((pairs + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
    sync(e);
    if (use_fast) runMoeNaxFastOpt(p, np_gu, fast_nthr, 80, e, mw, mw.gu_descs, tids, es.tmp_gu, a_gu, es, false) else runMoeNaxPassOpt(p, np_gu, e, mw, mw.gu_descs, tids, es.tmp_gu, a_gu, es, false);

    p.resetInd(e, es);
    const a_dn = ExactArgs{ .m = pairs, .n = mw.latent, .k = mw.inter, .code = 9, .slices = dn_slices, .split_k = 1, .dst_stride = mw.latent, .col_off = 0, .has_si = 1, .top_k = topk, .num_experts = mw.experts, .grid_y = grid_y, .flags = 6, .clamp_scale = clamp_scale };
    e.setPipeline(p.moe_gu_to_dn_encode);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
    e.setBuffer(mw.s_slab, 0, 1);
    e.setBuffer(mw.gu_descs, 0, 2);
    e.setBuffer(mw.dn_descs, 0, 3);
    e.setBuffer(tids.buf, tids.off, 4);
    e.setBuffer(es.rids.buf, es.rids.off, 5);
    e.setBuffer(es.xs.buf, es.xs.off, 6);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 7);
    e.setBuffer(es.meta.buf, es.meta.off, 8);
    e.setValue(a_dn, 9);
    e.setBuffer(es.peel_list.buf, es.peel_list.off, 10);
    e.setBuffer(es.peel_rows.buf, es.peel_rows.off, 11);
    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 12);
    e.setBuffer(es.ind.buf, es.ind.off, 13);
    e.dispatchGroups(mtl.Size.of((pairs + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
    sync(e);
    if (use_fast) runMoeNaxFastOpt(p, np_dn, fast_nthr, 96, e, mw, mw.dn_descs, tids, xp_out, a_dn, es, true) else runMoeNaxPassOpt(p, np_dn, e, mw, mw.dn_descs, tids, xp_out, a_dn, es, true);
}

pub fn runMoePairDec(p: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, descs: mtl.Buffer, tids: Ref, y_out: Ref, a_in: ExactArgs, es: ExactScratch) void {
    var a = a_in;
    a.flags |= 16;
    a.has_so = 0;
    a.out_f32 = 1;
    e.setPipeline(p.moe_dec_fq3p5);
    e.setBuffer(mw.w_slab0, 0, 0);
    e.setBuffer(mw.w_slab1, 0, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(descs, 0, 3);
    e.setBuffer(tids.buf, tids.off, 4);
    e.setBuffer(es.xi.buf, es.xi.off, 5);
    e.setBuffer(es.xlo.buf, es.xlo.off, 6);
    e.setBuffer(es.xhi.buf, es.xhi.off, 7);
    e.setBuffer(es.meta.buf, es.meta.off, 8);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 9);
    e.setBuffer(es.partial.buf, es.partial.off, 10);
    e.setValue(a, 11);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 12);
    e.setBuffer(es.xmid.buf, es.xmid.off, 13);
    e.dispatchGroups(mtl.Size.of((a.n + 63) / 64, a.split_k, a.m), mtl.Size.of(64, 1, 1));
    sync(e);
    if (a.split_k > 1) {
        p.encodeMoeDecReduceInline(e, mw, descs, tids, y_out, a_in, es, es.meta, es.x_fb, es.peel_list, es.peel_meta);
        sync(e);
    }
    if (a.split_k > 1) {
        e.setPipeline(p.moe_rot128_out_dirty);
        e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
        e.setBuffer(mw.s_slab, 0, 1);
        e.setBuffer(descs, 0, 2);
        e.setBuffer(tids.buf, tids.off, 3);
        e.setBuffer(y_out.buf, y_out.off, 4);
        e.setValue(a_in, 5);
        e.setBuffer(es.meta.buf, es.meta.off, 6);
        e.dispatchIndirect(es.ind.buf, es.ind.off + 64, mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(p.moe_rot128_out);
        e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
        e.setBuffer(mw.s_slab, 0, 1);
        e.setBuffer(descs, 0, 2);
        e.setBuffer(tids.buf, tids.off, 3);
        e.setBuffer(y_out.buf, y_out.off, 4);
        e.setValue(a_in, 5);
        e.dispatchGroups(mtl.Size.of(((a_in.n >> 7) + 3) / 4, a_in.m, 1), mtl.Size.of(128, 1, 1));
    }
    sync(e);
}

pub fn runMoeNaxPassOpt(p: *const ExactPipelines, np: mtl.Pipeline, e: mtl.ComputeEncoder, mw: *const MoeW, descs: mtl.Buffer, tids: Ref, y_out: Ref, a_in: ExactArgs, es: ExactScratch, do_rot: bool) void {
    var a = a_in;
    a.flags |= 16;
    a.has_so = 0;
    a.out_f32 = 1;
    e.setPipeline(np);
    e.setBuffer(es.xs.buf, es.xs.off, 0);
    e.setBuffer(mw.w_slab0, 0, 1);
    e.setBuffer(mw.w_slab1, 0, 2);
    e.setBuffer(mw.s_slab, 0, 3);
    e.setBuffer(descs, 0, 4);
    e.setBuffer(es.boff.buf, es.boff.off, 5);
    e.setBuffer(es.bcnt.buf, es.bcnt.off, 6);
    e.setBuffer(es.rids.buf, es.rids.off, 7);
    e.setBuffer(es.meta.buf, es.meta.off, 8);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 9);
    e.setValue(a, 10);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 11);
    e.dispatchGroups(mtl.Size.of((a.n + 63) / 64, a.grid_y, a.num_experts), mtl.Size.of(128, 1, 1));
    sync(e);
    runMoePeelAndFb(p, e, mw, descs, tids, a, es);
    if (do_rot) {
        e.setPipeline(p.moe_rot128_out);
        e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
        e.setBuffer(mw.s_slab, 0, 1);
        e.setBuffer(descs, 0, 2);
        e.setBuffer(tids.buf, tids.off, 3);
        e.setBuffer(y_out.buf, y_out.off, 4);
        e.setValue(a_in, 5);
        e.dispatchGroups(mtl.Size.of(((a_in.n >> 7) + 3) / 4, a_in.m, 1), mtl.Size.of(128, 1, 1));
        sync(e);
    }
}

pub fn runMoePeelAndFb(p: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, descs: mtl.Buffer, tids: Ref, a: ExactArgs, es: ExactScratch) void {
    e.setPipeline(p.apply_peel_moe);
    e.setBuffer(mw.w_slab0, 0, 0);
    e.setBuffer(mw.w_slab1, 0, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(descs, 0, 3);
    e.setBuffer(tids.buf, tids.off, 4);
    e.setBuffer(es.rids.buf, es.rids.off, 5);
    e.setBuffer(es.meta.buf, es.meta.off, 6);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 7);
    e.setBuffer(es.peel_list.buf, es.peel_list.off, 8);
    e.setBuffer(es.peel_rows.buf, es.peel_rows.off, 9);
    e.setBuffer(es.peel_meta.buf, es.peel_meta.off, 10);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 11);
    e.setValue(a, 12);
    e.dispatchIndirect(es.ind.buf, es.ind.off + 16, mtl.Size.of(128, 1, 1));
    e.setPipeline(p.moe_kulisch_fb);
    e.setBuffer(es.x_fb.buf, es.x_fb.off, 0);
    e.setBuffer(mw.w_slab0, 0, 1);
    e.setBuffer(mw.w_slab1, 0, 2);
    e.setBuffer(mw.s_slab, 0, 3);
    e.setBuffer(descs, 0, 4);
    e.setBuffer(tids.buf, tids.off, 5);
    e.setBuffer(es.rids.buf, es.rids.off, 6);
    e.setBuffer(es.meta.buf, es.meta.off, 7);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 8);
    e.setValue(a, 9);
    e.dispatchIndirect(es.ind.buf, es.ind.off, mtl.Size.of(64, 1, 1));
    sync(e);
}

pub fn runDenseNax(p: *const ExactPipelines, e: mtl.ComputeEncoder, w: DenseW, so: Ref, y_tgt: Ref, a: ExactArgs, rows: u32, slices: u32, es: ExactScratch, rot_dst: ?Ref, rot_a: ExactArgs) bool {
    const w_i8_off: usize = (@as(usize, rows) * w.n * 8 + 255) & ~@as(usize, 255);
    const w_i8_bytes: usize = @as(usize, w.n) * w.k;
    const avail: usize = es.y_i64.buf.length() - es.y_i64.off;
    if (slices >= 4 and w.k % 128 == 0 and p.unpack_w_fq5 != null and avail >= w_i8_off + w_i8_bytes) {
        const up = if (w.code == 14) p.unpack_w_fq6.? else p.unpack_w_fq5.?;
        e.setPipeline(up);
        e.setBuffer(w.streams.buf, w.streams.off, 0);
        e.setBuffer(es.y_i64.buf, es.y_i64.off + w_i8_off, 1);
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(((w.k >> 4) + 15) / 16, (w.n + 15) / 16, 1), mtl.Size.of(16, 16, 1));
        sync(e);
        if (rows >= 128 and w.n % 128 == 0 and p.nax_i8_pair1 != null and p.nax_i8_pair2_fq5 != null and p.nax_i8_pair2_fin != null) {
            e.setPipeline(p.nax_i8_pair1.?);
            e.setBuffer(es.xs.buf, es.xs.off, 0);
            e.setBuffer(es.y_i64.buf, es.y_i64.off + w_i8_off, 1);
            e.setBuffer(es.meta.buf, es.meta.off, 2);
            e.setBuffer(es.y_i64.buf, es.y_i64.off, 3);
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of((w.n + 127) / 128, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
            sync(e);
            e.setPipeline(if (w.code == 14) p.nax_i8_pair2_fq6.? else p.nax_i8_pair2_fq5.?);
            e.setBuffer(es.xs.buf, es.xs.off, 0);
            e.setBuffer(es.y_i64.buf, es.y_i64.off + w_i8_off, 1);
            e.setBuffer(w.s_row.buf, w.s_row.off, 2);
            e.setBuffer(so.buf, so.off, 3);
            e.setBuffer(es.meta.buf, es.meta.off, 4);
            e.setBuffer(y_tgt.buf, y_tgt.off, 5);
            e.setValue(a, 6);
            e.setBuffer(es.y_i64.buf, es.y_i64.off, 7);
            e.dispatchGroups(mtl.Size.of((w.n + 127) / 128, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
            sync(e);
            if (rot_dst) |d| {
                if (p.nax_i8_pair2_fin_rot != null) {
                    e.setPipeline(p.nax_i8_pair2_fin_rot.?);
                    e.setBuffer(w.s_row.buf, w.s_row.off, 0);
                    e.setBuffer(so.buf, so.off, 1);
                    e.setBuffer(es.meta.buf, es.meta.off, 2);
                    e.setBuffer(d.buf, d.off, 3);
                    e.setBuffer(es.y_i64.buf, es.y_i64.off, 4);
                    e.setValue(rot_a, 5);
                    e.dispatchGroups(mtl.Size.of(((w.n >> 7) + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                    sync(e);
                    return true;
                }
            }
            e.setPipeline(p.nax_i8_pair2_fin.?);
            e.setBuffer(w.s_row.buf, w.s_row.off, 0);
            e.setBuffer(so.buf, so.off, 1);
            e.setBuffer(es.meta.buf, es.meta.off, 2);
            e.setBuffer(y_tgt.buf, y_tgt.off, 3);
            e.setBuffer(es.y_i64.buf, es.y_i64.off, 4);
            e.setValue(a, 5);
            e.dispatchThreads(mtl.Size.of(@as(usize, rows) * w.n, 1, 1), mtl.Size.of(128, 1, 1));
            sync(e);
            return false;
        }
        const np = if (w.code == 14)
            (if (slices >= 5) p.nax_i8_fq6_s5.? else p.nax_i8_fq6_s4.?)
        else
            (if (slices >= 5) p.nax_i8_fq5_s5.? else p.nax_i8_fq5_s4.?);
        e.setPipeline(np);
        e.setBuffer(es.xs.buf, es.xs.off, 0);
        e.setBuffer(es.y_i64.buf, es.y_i64.off + w_i8_off, 1);
        e.setBuffer(w.s_row.buf, w.s_row.off, 2);
        e.setBuffer(so.buf, so.off, 3);
        e.setBuffer(es.meta.buf, es.meta.off, 4);
        e.setBuffer(y_tgt.buf, y_tgt.off, 5);
        e.setValue(a, 6);
        e.setBuffer(es.y_i64.buf, es.y_i64.off, 7);
        e.dispatchGroups(mtl.Size.of((w.n + 63) / 64, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
        sync(e);
        return false;
    }
    const np = if (w.code == 14)
        (if (slices >= 5) p.nax_fq6_s5.? else if (slices >= 4) p.nax_fq6_s4.? else p.nax_fq6_s3.?)
    else
        (if (slices >= 5) p.nax_fq5_s5.? else if (slices >= 4) p.nax_fq5_s4.? else p.nax_fq5_s3.?);
    e.setPipeline(np);
    e.setBuffer(es.xs.buf, es.xs.off, 0);
    e.setBuffer(w.streams.buf, w.streams.off, 1);
    e.setBuffer(w.s_row.buf, w.s_row.off, 2);
    e.setBuffer(so.buf, so.off, 3);
    e.setBuffer(es.meta.buf, es.meta.off, 4);
    e.setBuffer(y_tgt.buf, y_tgt.off, 5);
    e.setValue(a, 6);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 7);
    e.dispatchGroups(mtl.Size.of((w.n + 63) / 64, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
    sync(e);
    return false;
}

pub fn runMoeNaxFastOpt(p: *const ExactPipelines, np: mtl.Pipeline, nthr: usize, ind_off: usize, e: mtl.ComputeEncoder, mw: *const MoeW, descs: mtl.Buffer, tids: Ref, y_out: Ref, a_in: ExactArgs, es: ExactScratch, do_rot: bool) void {
    var a = a_in;
    a.flags |= 16;
    a.has_so = 0;
    a.out_f32 = 1;
    e.setPipeline(np);
    e.setBuffer(es.xs.buf, es.xs.off, 0);
    e.setBuffer(mw.w_slab0, 0, 1);
    e.setBuffer(mw.w_slab1, 0, 2);
    e.setBuffer(mw.s_slab, 0, 3);
    e.setBuffer(descs, 0, 4);
    e.setBuffer(es.boff.buf, es.boff.off, 5);
    e.setBuffer(es.bcnt.buf, es.bcnt.off, 6);
    e.setBuffer(es.rids.buf, es.rids.off, 7);
    e.setBuffer(es.meta.buf, es.meta.off, 8);
    e.setBuffer(es.y_raw.buf, es.y_raw.off, 9);
    e.setValue(a, 10);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 11);
    e.setBuffer(es.xi.buf, es.xi.off, 12);
    e.dispatchIndirect(es.ind.buf, es.ind.off + ind_off, mtl.Size.of(nthr, 1, 1));
    sync(e);
    runMoePeelAndFb(p, e, mw, descs, tids, a, es);
    if (do_rot) {
        e.setPipeline(p.moe_rot128_out);
        e.setBuffer(es.y_raw.buf, es.y_raw.off, 0);
        e.setBuffer(mw.s_slab, 0, 1);
        e.setBuffer(descs, 0, 2);
        e.setBuffer(tids.buf, tids.off, 3);
        e.setBuffer(y_out.buf, y_out.off, 4);
        e.setValue(a_in, 5);
        e.dispatchGroups(mtl.Size.of(((a_in.n >> 7) + 3) / 4, a_in.m, 1), mtl.Size.of(128, 1, 1));
        sync(e);
    }
}
