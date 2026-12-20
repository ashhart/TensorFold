//! Prefill Metal 4 NAX and thin-N dispatch helpers for NemoChonk.
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");
const Kernels = @import("kernels.zig").Kernels;

const Ref = abi.Ref;
const DenseArgs = abi.DenseArgs;
const DenseWeight = abi.DenseWeight;
const DsaArgs = abi.DsaArgs;
const GdpState = abi.GdpState;
const GdpWeights = abi.GdpWeights;
const GdpArgs = abi.GdpArgs;
const GdpChunkArgs = abi.GdpChunkArgs;
const ShortlistArgs = abi.ShortlistArgs;

fn bind(e: mtl.ComputeEncoder, refs: anytype) void {
    inline for (refs, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
}

pub fn denseRaw(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y: Ref, out_f32: bool, a: DenseArgs) void {
    if (w.raw_freed) @panic("raw projection weight is unavailable");
    if ((a.K % 64 == 0) and (a.N >= 64) and (a.x_stride == a.K)) {
        if (a.rows >= 64) {
            const gx128 = (a.N + 127) / 128;
            const gy128 = (a.rows + 127) / 128;
            if (gx128 * gy128 < 160) {
                if (if (out_f32) k.bf16_nax_64_f32 else k.bf16_nax_64_bf16) |p| {
                    e.setPipeline(p);
                    bind(e, .{ x, w.w, y });
                    e.setValue(a, 3);
                    e.dispatchGroups(mtl.Size.of((a.N + 63) / 64, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                    return;
                }
            }
            if (if (out_f32) k.bf16_nax_f32 else k.bf16_nax_bf16) |p| {
                e.setPipeline(p);
                bind(e, .{ x, w.w, y });
                e.setValue(a, 3);
                e.dispatchGroups(mtl.Size.of(gx128, gy128, 1), mtl.Size.of(256, 1, 1));
                return;
            }
        } else if (a.rows >= 17) {
            if (if (out_f32) k.bf16_nax_64_f32 else k.bf16_nax_64_bf16) |p| {
                e.setPipeline(p);
                bind(e, .{ x, w.w, y });
                e.setValue(a, 3);
                e.dispatchGroups(mtl.Size.of((a.N + 63) / 64, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                return;
            }
        } else if (a.rows >= 6) {
            const ti: usize = if (a.rows <= 8) 0 else if (a.rows <= 12) 1 else 2;
            e.setPipeline(if (out_f32) k.bf16_u4_tree_f32[ti] else k.bf16_u4_tree_bf16[ti]);
            bind(e, .{ x, w.w, y });
            e.setValue(a, 3);
            e.dispatchGroups(mtl.Size.of((a.N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
    } else if (a.rows >= 17 and (a.K % 8 == 0)) {
        e.setPipeline(if (out_f32) k.bf16_thin_n_f32 else k.bf16_thin_n_bf16);
        bind(e, .{ x, w.w, y });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((a.rows + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    const rb: usize = if (a.rows <= 1) 0 else @min(a.rows, 5) - 1;
    e.setPipeline(if (out_f32) k.bf16_gemv_f32[rb] else k.bf16_gemv_bf16[rb]);
    bind(e, .{ x, w.w, y });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of((a.N + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn dsaIxScores(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    q_ix: Ref,
    w_ix: Ref,
    ix: Ref,
    mrows: Ref,
    scores: Ref,
    active_len: u32,
    single_slot: bool,
    a: DsaArgs,
) void {
    if (single_slot and a.rows <= 16) if (k.dsa_ix_scores_nax16) |p| {
        e.setPipeline(p);
        bind(e, .{ q_ix, w_ix, ix, mrows, scores });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((active_len + 63) / 64, 1, 1), mtl.Size.of(128, 1, 1));
        return;
    };
    if (single_slot and a.rows > 16) if (k.dsa_ix_scores_nax) |p| {
        e.setPipeline(p);
        bind(e, .{ q_ix, w_ix, ix, mrows, scores });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((active_len + 63) / 64, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        return;
    };
    e.setPipeline(k.dsa_ix_scores);
    bind(e, .{ q_ix, w_ix, ix, mrows, scores });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of((active_len + 31) / 32, a.rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn dsaIxTopkMt(k: *const Kernels, e: mtl.ComputeEncoder, scores: Ref, mrows: Ref, part_hist: Ref, meta: Ref, eq_cand: Ref, topk_idx: Ref, active_len: u32, a: DsaArgs) void {
    var ma = a;
    ma.splits = if (active_len >= 131072) 16 else 8;
    const tg = mtl.Size.of(256, 1, 1);
    e.setPipeline(k.dsa_ix_topk_mt[0]);
    bind(e, .{ scores, mrows, part_hist });
    e.setValue(ma, 3);
    e.dispatchGroups(mtl.Size.of(ma.splits, ma.rows, 1), tg);
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.dsa_ix_topk_mt[1]);
    bind(e, .{ part_hist, mrows, meta });
    e.setValue(ma, 3);
    e.dispatchGroups(mtl.Size.of(ma.rows, 1, 1), tg);
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.dsa_ix_topk_mt[2]);
    bind(e, .{ scores, mrows, meta, topk_idx, eq_cand });
    e.setValue(ma, 5);
    e.dispatchGroups(mtl.Size.of(ma.splits, ma.rows, 1), tg);
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.dsa_ix_topk_mt[3]);
    bind(e, .{ scores, mrows, meta, eq_cand, topk_idx });
    e.setValue(ma, 5);
    e.dispatchGroups(mtl.Size.of(ma.rows, 1, 1), tg);
}

pub fn dsaMqaDirect(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    qkv: Ref,
    kv: Ref,
    mrows: Ref,
    topk_idx: Ref,
    out: Ref,
    a: DsaArgs,
) void {
    if (a.rows >= 32) {
        if (a.use_sparse != 0) if (k.dsa_mqa_nax_sparse) |p| {
            e.setPipeline(p);
            bind(e, .{ qkv, kv, mrows, topk_idx, out });
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of(a.rows, (a.n_heads + 15) / 16, 1), mtl.Size.of(256, 1, 1));
            return;
        };
        if (k.dsa_mqa_nax) |p| {
            e.setPipeline(p);
            bind(e, .{ qkv, kv, mrows, topk_idx, out });
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((a.rows + 1) / 2, (a.n_heads + 15) / 16, 1), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    e.setPipeline(k.dsa_mqa_direct);
    bind(e, .{ qkv, kv, mrows, topk_idx, out });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.rows, (a.n_heads + 15) / 16, 1), mtl.Size.of(256, 1, 1));
}

pub fn lmheadArgmaxRaw(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, parts: Ref, out: Ref, rows: u32, K: u32, V: u32) void {
    if (w.raw_freed) @panic("raw head weight is unavailable");
    const a = DenseArgs{ .K = K, .N = V, .rows = rows, .x_stride = K, .y_stride = V };
    var nparts: u32 = if (V >= 131072) 2048 else 1024;
    if (rows >= 6 and rows <= 16) {
        const ti: usize = if (rows <= 8) 0 else if (rows <= 12) 1 else 2;
        nparts = 4096;
        e.setPipeline(k.bf16_lmhead_tree[ti]);
        bind(e, .{ x, w.w, parts });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(k.argmax_f32_join_n);
        bind(e, .{ parts, out });
        e.setValue(nparts, 2);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    const rb: usize = if (rows <= 1) 0 else @min(rows, 5) - 1;
    e.setPipeline(k.bf16_lmhead_argmax[rb]);
    bind(e, .{ x, w.w, parts });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.argmax_f32_join_n);
    bind(e, .{ parts, out });
    e.setValue(nparts, 2);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn lmheadArgmaxR1(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, parts: Ref, out: Ref, K: u32, V: u32) void {
    k.lmheadArgmax(e, x, w, parts, out, 1, K, V);
}

/// Exact BF16 draft-head shortlist Top-4 (ids, softmax probs) for 1..4 parent rows in ONE 2-stage pass.
pub fn shortlistTop4(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, p_vals: Ref, p_ids: Ref, p_lse: Ref, out_ids: Ref, out_probs: Ref, rows: u32, K: u32, V_short: u32) void {
    if (w.raw_freed) @panic("raw head weight is unavailable");
    const a = DenseArgs{ .K = K, .N = V_short, .rows = rows, .x_stride = K, .y_stride = V_short };
    const ntg: u32 = 512;
    const rb: usize = if (rows <= 1) 0 else @min(rows, 4) - 1;
    e.setPipeline(k.bf16_shortlist_top4[rb]);
    bind(e, .{ x, w.w, p_vals, p_ids, p_lse });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(ntg, 1, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.bf16_shortlist_top4_reduce);
    bind(e, .{ p_vals, p_ids, p_lse, out_ids, out_probs });
    e.setValue(ntg, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn shortlistTop8R1(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, p_vals: Ref, p_ids: Ref, p_lse: Ref, out_ids: Ref, out_probs: Ref, K: u32, V_short: u32) void {
    if (w.raw_freed) @panic("raw head weight is unavailable");
    const a = DenseArgs{ .K = K, .N = V_short, .rows = 1, .x_stride = K, .y_stride = V_short };
    const ntg: u32 = 512;
    e.setPipeline(k.bf16_shortlist_top8_r1);
    bind(e, .{ x, w.w, p_vals, p_ids, p_lse });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(ntg, 1, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.bf16_shortlist_top8_reduce);
    bind(e, .{ p_vals, p_ids, p_lse, out_ids, out_probs });
    e.setValue(ntg, 5);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn gdpRound(k: *const Kernels, e: mtl.ComputeEncoder, qkvg: Ref, gb: Ref, u_buf: Ref, o_norm: Ref, y: Ref, segs: Ref, nseg: u32, rows: u32, st: GdpState, w: GdpWeights, a: GdpArgs) void {
    e.setPipeline(k.gdp_conv);
    bind(e, .{ qkvg, gb, segs });
    e.setValue(st, 3);
    e.setValue(w, 4);
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(24, nseg, 1), mtl.Size.of(256, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.gdp_state);
    bind(e, .{ qkvg, gb, u_buf, segs });
    e.setValue(st, 4);
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(24, 64, nseg), mtl.Size.of(32, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.gdp_onorm);
    bind(e, .{ u_buf, o_norm, y });
    e.setValue(a.eps, 3);
    e.dispatchGroups(mtl.Size.of(24, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn gdpChunkNax(k: *const Kernels, e: mtl.ComputeEncoder, qkvg: Ref, scr: Ref, u_buf: Ref, o_norm: Ref, y: Ref, st: GdpState, w: GdpWeights, ca: GdpChunkArgs) void {
    e.setPipeline(k.gdp_chunk_qkv.?);
    bind(e, .{ qkvg, scr });
    e.setValue(st, 2);
    e.setValue(w, 3);
    e.setValue(ca, 4);
    e.dispatchGroups(mtl.Size.of(24, ca.nc, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.gdp_chunk_wy.?);
    e.setBuffer(scr.buf, scr.off, 0);
    e.setValue(ca, 1);
    e.dispatchGroups(mtl.Size.of(24, ca.nc, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.gdp_chunk_recur_nax.?);
    bind(e, .{ qkvg, scr, u_buf });
    e.setValue(st, 3);
    e.setValue(ca, 4);
    e.dispatchGroups(mtl.Size.of(2, 24, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(k.gdp_onorm);
    bind(e, .{ u_buf, o_norm, y });
    e.setValue(ca.eps, 3);
    e.dispatchGroups(mtl.Size.of(24, ca.rows, 1), mtl.Size.of(32, 1, 1));
}
