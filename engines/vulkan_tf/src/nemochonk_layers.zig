//! NemoChonk per-layer Vulkan compute encoders (dense, wide residual, GDP, DSA, MoE, concurrent MoE||Mixer.
const std = @import("std");
const gpu = @import("gpu.zig");
const weights = @import("nemochonk_weights.zig");
const nc_state = @import("nemochonk_state.zig");
const kgdp = @import("nemochonk_kernels_gdp.zig");
const kdsa = @import("nemochonk_kernels_dsa.zig");
const nc_common = @import("nemochonk_kernels_common.zig");
const nc_model = @import("nemochonk_model.zig");

const BufferRef = gpu.BufferRef;
const Encoder = gpu.Encoder;
const DsaState = nc_state.DsaState;
const NemochonkModel = nc_model.NemochonkModel;

pub const TreeCfg = struct {
    kept_path: u64 = 0x76543210,
    tree_ops: u64 = 0,
    tree_mode: bool = false,
    tree_end: u32 = 0,
};

pub const MidNorm = union(enum) {
    wide: struct {
        attn_conn: weights.WideConn,
        ffn_read_logit: BufferRef,
        ffn_norm: BufferRef,
    },
    mtp_add: BufferRef,
};

pub fn encodeDense(
    self: *const NemochonkModel,
    enc: *Encoder,
    x: BufferRef,
    dw: weights.DenseWeight,
    y: BufferRef,
    out_f32: bool,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    clamp_scale: f32,
) void {
    const oi: usize = @intFromBool(out_f32);
    enc.setRef(x, 0);
    enc.setRef(dw.ref, 1);
    enc.setRef(y, 2);
    enc.setU32Pair(dw.K, dw.N, 3);
    enc.setU32Pair(x_stride, y_stride, 4);
    enc.setF32U32(clamp_scale, rows, 5);
    if (rows == 1) {
        enc.setPipeline(self.pipes.gemv_r1[oi]);
        enc.dispatchGroups(nc_common.ceilDiv(dw.N, 4), 1, 1);
    } else if (nc_state.Pipelines.multiIdx(rows)) |mi| {
        enc.setPipeline(self.pipes.gemv_multi[mi][oi]);
        enc.dispatchGroups(nc_common.ceilDiv(dw.N, 4), 1, 1);
    } else if (rows <= 64) {
        enc.setPipeline(self.pipes.gemm_wmma64[oi]);
        enc.dispatchGroups(nc_common.ceilDiv(rows, 64), nc_common.ceilDiv(dw.N, 64), 1);
    } else {
        enc.setPipeline(self.pipes.gemm_wmma128[oi]);
        enc.dispatchGroups(nc_common.ceilDiv(rows, 128), nc_common.ceilDiv(dw.N, 128), 1);
    }
}

pub fn encodeWideReadNorm(
    self: *const NemochonkModel,
    enc: *Encoder,
    rl1: BufferRef,
    nw1: BufferRef,
    out1: BufferRef,
    rl2: ?BufferRef,
    nw2: ?BufferRef,
    out2: ?BufferRef,
    rows: u32,
) void {
    enc.setPipeline(self.pipes.wide_read_norm);
    enc.setBuffer(self.sc.streams, 0, 0);
    enc.setRef(rl1, 1);
    enc.setRef(nw1, 2);
    enc.setRef(out1, 3);
    enc.setRef(rl2 orelse rl1, 4);
    enc.setRef(nw2 orelse nw1, 5);
    enc.setRef(out2 orelse out1, 6);
    enc.setU32Pair(self.w.c.hidden, rows, 7);
    enc.setF32U32(self.w.c.norm_eps, @intFromBool(rl2 != null), 8);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();
}

fn dispatchWideWriteRead(
    self: *const NemochonkModel,
    enc: *Encoder,
    upd: BufferRef,
    extra: ?BufferRef,
    conn: weights.WideConn,
    rl1: BufferRef,
    nw1: BufferRef,
    out1: BufferRef,
    rl2: ?BufferRef,
    nw2: ?BufferRef,
    out2: ?BufferRef,
    rows: u32,
) void {
    enc.setPipeline(self.pipes.wide_write_read);
    enc.setBuffer(self.sc.streams, 0, 0);
    enc.setRef(upd, 1);
    enc.setRef(extra orelse upd, 2);
    enc.setRef(conn.write_logit, 3);
    enc.setRef(conn.ret_logit, 4);
    enc.setRef(rl1, 5);
    enc.setRef(nw1, 6);
    enc.setRef(out1, 7);
    enc.setRef(rl2 orelse rl1, 8);
    enc.setRef(nw2 orelse nw1, 9);
    enc.setRef(out2 orelse out1, 10);
    enc.setU32Pair(self.w.c.hidden, rows, 11);
    enc.setF32Pair(self.w.c.norm_eps, self.w.c.max_forget, 12);
    enc.setU32Pair(@intFromBool(extra != null), @intFromBool(rl2 != null), 13);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn encodeWideWriteRead(
    self: *const NemochonkModel,
    enc: *Encoder,
    upd: BufferRef,
    extra: ?BufferRef,
    conn: weights.WideConn,
    rl1: BufferRef,
    nw1: BufferRef,
    out1: BufferRef,
    rl2: ?BufferRef,
    nw2: ?BufferRef,
    out2: ?BufferRef,
    rows: u32,
) void {
    dispatchWideWriteRead(self, enc, upd, extra, conn, rl1, nw1, out1, rl2, nw2, out2, rows);
    enc.barrier();
}

pub fn encodeWideWrite(
    self: *const NemochonkModel,
    enc: *Encoder,
    upd: BufferRef,
    extra: ?BufferRef,
    conn: weights.WideConn,
    rows: u32,
) void {
    enc.setPipeline(self.pipes.wide_write);
    enc.setBuffer(self.sc.streams, 0, 0);
    enc.setRef(upd, 1);
    enc.setRef(extra orelse upd, 2);
    enc.setRef(conn.write_logit, 3);
    enc.setRef(conn.ret_logit, 4);
    enc.setU32Pair(self.w.c.hidden, rows, 5);
    enc.setF32U32(self.w.c.max_forget, @intFromBool(extra != null), 6);
    enc.dispatchGroups(nc_common.ceilDiv(self.w.c.hidden / 4, 256), rows, 1);
    enc.barrier();
}

pub fn dispatchMidNorm(self: *const NemochonkModel, enc: *Encoder, mid: MidNorm, rows: u32) void {
    switch (mid) {
        .wide => |w| dispatchWideWriteRead(self, enc, self.sc.m_out.view(0), null, w.attn_conn, w.ffn_read_logit, w.ffn_norm, self.sc.x_ffn.view(0), null, null, null, rows),
        .mtp_add => |fnw| {
            enc.setPipeline(self.pipes.add_rms_norm);
            enc.setBuffer(self.sc.mtp_res, 0, 0);
            enc.setBuffer(self.sc.m_out, 0, 1);
            enc.setBuffer(self.sc.m_out, 0, 2);
            enc.setRef(fnw, 3);
            enc.setBuffer(self.sc.x_ffn, 0, 4);
            enc.setU32Pair(self.w.c.hidden, rows, 5);
            enc.setF32U32(self.w.c.norm_eps, 0, 6);
            enc.dispatchGroups(rows, 1, 1);
        },
    }
}

pub fn dispatchGdpDec(
    self: *const NemochonkModel,
    enc: *Encoder,
    gdp_idx: u32,
    g: *const weights.GdpWeights,
    rows: u32,
    commit: bool,
    kept: u32,
    tree: TreeCfg,
) void {
    const gst = &self.st.gdp[gdp_idx];
    const params = kgdp.GdpParams{
        .S = gst.S.gpu_addr,
        .conv = gst.conv.gpu_addr,
        .log_g = gst.log_g.gpu_addr,
        .log_k = gst.log_k.gpu_addr,
        .log_u = gst.log_u.gpu_addr,
        .log_x = gst.log_x.gpu_addr,
        .conv_q = g.conv_q.gpu_addr,
        .conv_k = g.conv_k.gpu_addr,
        .conv_v = g.conv_v.gpu_addr,
        .A_log = g.A_log.gpu_addr,
        .dt_bias = g.dt_bias.gpu_addr,
        .o_norm = g.o_norm.gpu_addr,
        .tree_S = self.sc.gdp_tree_S.gpu_addr,
        .tree_conv = self.sc.gdp_tree_conv.gpu_addr,
        .kept_path = tree.kept_path,
        .tree_ops = tree.tree_ops,
    };
    enc.setPipeline(self.pipes.gdp_dec);
    enc.setBuffer(self.sc.qkvg, 0, 0);
    enc.setBuffer(self.sc.gdp_y, 0, 1);
    enc.setValue(params, 2);
    enc.setU32Pair(rows, kept, 3);
    enc.setU32Pair(@intFromBool(commit), @bitCast(self.w.c.norm_eps), 4);
    enc.setU32Pair(self.w.c.gdp_heads, @bitCast(self.w.c.gdp_decay_lower_bound), 5);
    enc.dispatchGroups(self.w.c.gdp_heads, 1, 1);
}

pub fn encodeGdp(
    self: *const NemochonkModel,
    enc: *Encoder,
    gdp_idx: u32,
    g: *const weights.GdpWeights,
    rows: u32,
    commit: bool,
    kept: u32,
    tree: TreeCfg,
) void {
    const c = &self.w.c;
    encodeDense(self, enc, self.sc.x_mixer.view(0), g.qkvg_fused, self.sc.qkvg.view(0), false, rows, c.hidden, c.gdpQkvgDbDim(), 0.0);
    enc.barrier();
    dispatchGdpDec(self, enc, gdp_idx, g, rows, commit, kept, tree);
    enc.barrier();
    encodeDense(self, enc, self.sc.gdp_y.view(0), g.wo, self.sc.m_out.view(0), false, rows, c.gdpOutDim(), c.hidden, 0.0);
    enc.barrier();
}

pub fn dispatchDsaKvWrite(
    self: *const NemochonkModel,
    enc: *Encoder,
    d: *const weights.DsaWeights,
    arena: DsaState,
    rows: u32,
    pos_start: u32,
    stride: u32,
) void {
    const kv_flags: u32 = @intFromBool(d.indexer != null);
    enc.setPipeline(self.pipes.dsa_kv_ix_write);
    enc.setBuffer(self.sc.dsa_qkv, 0, 0);
    enc.setBuffer(arena.kv, 0, 1);
    enc.setRef(if (d.indexer) |ix| ix.k_norm_w else self.sc.dsa_qkv.view(0), 2);
    enc.setRef(if (d.indexer) |ix| ix.k_norm_b else self.sc.dsa_qkv.view(0), 3);
    enc.setBuffer(arena.ix, 0, 4);
    enc.setU32Pair(rows, pos_start, 5);
    enc.setU32Pair(stride, kv_flags, 6);
    enc.setU32Pair(self.w.c.attn_heads, @bitCast(self.w.c.ix_norm_eps), 7);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn dispatchDsaMqa1(
    self: *const NemochonkModel,
    enc: *Encoder,
    arena: DsaState,
    rows: u32,
    pos_start: u32,
    stride: u32,
    splits: u32,
    mqa_flags: u32,
) void {
    const c = &self.w.c;
    const h_tiles = nc_common.ceilDiv(c.attn_heads, 16);
    if (splits == 1) {
        enc.setPipeline(self.pipes.dsa_mqa_direct);
        enc.setBuffer(self.sc.dsa_qkv, 0, 0);
        enc.setBuffer(arena.kv, 0, 1);
        enc.setBuffer(self.sc.topk_idx, 0, 2);
        enc.setBuffer(self.sc.dsa_y, 0, 3);
        enc.setU32Pair(rows, pos_start, 4);
        enc.setU32Pair(stride, c.dsa_topk, 5);
        enc.setU32Pair(mqa_flags, c.attn_heads, 6);
        enc.setBuffer(self.sc.tree_mask, 0, 7);
        enc.dispatchGroups(rows, h_tiles, 1);
    } else {
        enc.setPipeline(self.pipes.dsa_mqa_attend);
        enc.setBuffer(self.sc.dsa_qkv, 0, 0);
        enc.setBuffer(arena.kv, 0, 1);
        enc.setBuffer(self.sc.topk_idx, 0, 2);
        enc.setBuffer(self.sc.dsa_partial, 0, 3);
        enc.setU32Pair(rows, pos_start, 4);
        enc.setU32Pair(stride, c.dsa_topk, 5);
        enc.setU32Pair(mqa_flags, splits, 6);
        enc.setBuffer(self.sc.tree_mask, 0, 7);
        enc.setU32Pair(c.attn_heads, 0, 8);
        enc.dispatchGroups(splits, rows, h_tiles);
    }
}

pub fn dispatchDsaMqaMerge(self: *const NemochonkModel, enc: *Encoder, rows: u32, splits: u32) void {
    enc.setPipeline(self.pipes.dsa_mqa_merge);
    enc.setBuffer(self.sc.dsa_partial, 0, 0);
    enc.setBuffer(self.sc.dsa_y, 0, 1);
    enc.setU32Pair(rows, splits, 2);
    enc.setU32Pair(self.w.c.attn_heads, 0, 3);
    enc.dispatchGroups(self.w.c.attn_heads, rows, 1);
    _ = kdsa;
}

pub fn encodeDsaIxScoreTopk(self: *const NemochonkModel, enc: *Encoder, arena: DsaState, rows: u32, pos_start: u32, active_len: u32, tree: TreeCfg) void {
    var rb: u32 = 0;
    while (rb < rows) {
        const sub_r = @min(self.sc.ix_rows_max, rows - rb);
        enc.setPipeline(self.pipes.dsa_ix_scores);
        enc.setBuffer(self.sc.ix_q, 0, 0);
        enc.setBuffer(self.sc.ix_w, 0, 1);
        enc.setBuffer(arena.ix, 0, 2);
        enc.setBuffer(self.sc.ix_scores, 0, 3);
        enc.setU32Pair(sub_r, rb, 4);
        enc.setU32Pair(pos_start, self.st.max_ctx, 5);
        enc.setBuffer(self.sc.tree_mask, 0, 6);
        enc.setU32Pair(@intFromBool(tree.tree_mode), self.w.c.ix_heads, 7);
        enc.setF32U32(self.w.c.ixWeightScale(), 0, 8);
        enc.dispatchGroups(nc_common.ceilDiv(active_len, 4), sub_r, 1);
        enc.barrier();

        enc.setPipeline(self.pipes.dsa_ix_topk);
        enc.setBuffer(self.sc.ix_scores, 0, 0);
        enc.setBuffer(self.sc.topk_idx, 0, 1);
        enc.setU32Pair(sub_r, rb, 2);
        enc.setU32Pair(pos_start, self.st.max_ctx, 3);
        enc.setU32Pair(self.w.c.dsa_topk, if (tree.tree_mode) tree.tree_end else 0, 4);
        enc.dispatchGroups(sub_r, 1, 1);
        enc.barrier();
        rb += sub_r;
    }
}

pub fn encodeDsa(
    self: *const NemochonkModel,
    enc: *Encoder,
    d: *const weights.DsaWeights,
    arena: DsaState,
    rows: u32,
    pos_start: u32,
    use_sparse: bool,
    tree: TreeCfg,
) void {
    const c = &self.w.c;
    const H = c.hidden;
    const has_ix = d.indexer != null;
    const stride = if (has_ix) c.dsaQkvIxDim() else c.dsaQkvDim();
    const active_len = if (tree.tree_mode and tree.tree_end > 0) tree.tree_end else pos_start + rows;
    const sparse_active = use_sparse and has_ix and active_len > c.dsa_topk;

    encodeDense(self, enc, self.sc.x_mixer.view(0), d.qkv_fused, self.sc.dsa_qkv.view(0), false, rows, H, stride, 0.0);
    if (sparse_active) {
        const ix = &d.indexer.?;
        enc.setPipeline(self.pipes.layer_norm);
        enc.setBuffer(self.sc.x_mixer, 0, 0);
        enc.setRef(ix.q_input_norm_w, 1);
        enc.setRef(ix.q_input_norm_b, 2);
        enc.setBuffer(self.sc.ix_qn, 0, 3);
        enc.setU32Pair(H, rows, 4);
        enc.setF32U32(c.ix_norm_eps, 0, 5);
        enc.dispatchGroups(rows, 1, 1);
        encodeDense(self, enc, self.sc.x_mixer.view(0), ix.weights_proj, self.sc.ix_w.view(0), false, rows, H, c.ix_heads, 0.0);
    }
    enc.barrier();

    dispatchDsaKvWrite(self, enc, d, arena, rows, pos_start, stride);
    if (sparse_active) {
        const ix = &d.indexer.?;
        encodeDense(self, enc, self.sc.ix_qn.view(0), ix.wq_b, self.sc.ix_q.view(0), false, rows, H, c.ix_heads * c.ix_dim, 0.0);
    }
    enc.barrier();
    if (sparse_active) encodeDsaIxScoreTopk(self, enc, arena, rows, pos_start, active_len, tree);

    const splits: u32 = if (rows >= 16 or active_len <= 512) 1 else if (active_len <= 1024) 4 else 16;
    const mqa_flags: u32 = @as(u32, @intFromBool(sparse_active)) | (@as(u32, @intFromBool(tree.tree_mode)) << 1);
    dispatchDsaMqa1(self, enc, arena, rows, pos_start, stride, splits, mqa_flags);
    enc.barrier();
    if (splits > 1) {
        dispatchDsaMqaMerge(self, enc, rows, splits);
        enc.barrier();
    }
    encodeDense(self, enc, self.sc.dsa_y.view(0), d.wo, self.sc.m_out.view(0), false, rows, c.dsaOutDim(), H, 0.0);
    enc.barrier();
}

pub fn encodeDenseFfn(self: *const NemochonkModel, enc: *Encoder, df: *const weights.DenseFfnWeights, rows: u32) void {
    const c = &self.w.c;
    encodeDense(self, enc, self.sc.x_ffn.view(0), df.w1, self.sc.dense_act.view(0), false, rows, c.hidden, c.dense_inter, c.clamp_scale);
    enc.barrier();
    encodeDense(self, enc, self.sc.dense_act.view(0), df.w2, self.sc.f_out.view(0), false, rows, c.dense_inter, c.hidden, 0.0);
    enc.barrier();
}

pub fn dispatchRouterTopk(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    enc.setPipeline(self.pipes.router_topk);
    enc.setBuffer(self.sc.rlogits, 0, 0);
    enc.setRef(moe.router_biases, 1);
    enc.setBuffer(self.sc.tids, 0, 2);
    enc.setBuffer(self.sc.tw, 0, 3);
    enc.setU32Pair(c.experts, c.topk, 4);
    enc.setF32U32(c.routed_scale, rows, 5);
    enc.setU32Pair(@intFromBool(c.router_bias_on_logits), 0, 6);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn dispatchXpRoutePlan(self: *const NemochonkModel, enc: *Encoder, rows: u32) void {
    const c = &self.w.c;
    enc.setPipeline(self.pipes.xp_route_plan);
    enc.setBuffer(self.sc.tids, 0, 0);
    enc.setBuffer(self.sc.slots, 0, 1);
    enc.setBuffer(self.sc.nslots, 0, 2);
    enc.setBuffer(self.sc.pairs, 0, 3);
    enc.setBuffer(self.sc.where, 0, 4);
    enc.setBuffer(self.sc.xp_tiles, 0, 5);
    enc.setBuffer(self.sc.xp_ind, 0, 6);
    enc.setU32Pair(rows * c.topk, c.topk, 7);
    enc.setU32Pair(c.experts, c.moe_inter, 8);
    enc.setU32Pair(c.latent, 0, 9);
    enc.dispatchGroups(1, 1, 1);
}

pub fn dispatchXpW1(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    if (rows == 1) {
        enc.setPipeline(self.pipes.xp_w1_r1);
        enc.setBuffer(self.sc.lat_in, 0, 0);
        enc.setBuffer(moe.w1p, 0, 1);
        enc.setBuffer(moe.w1s, 0, 2);
        enc.setBuffer(self.sc.tids, 0, 3);
        enc.setBuffer(self.sc.xp_act, 0, 4);
        enc.setU32Pair(c.latent, c.moe_inter, 5);
        enc.setU32Pair(c.topk, @bitCast(c.clamp_scale), 6);
        enc.dispatchGroups(nc_common.ceilDiv(c.moe_inter, 32), c.topk, 1);
    } else if (rows <= 16) {
        enc.setPipeline(self.pipes.xp_w1_batched);
        enc.setBuffer(self.sc.lat_in, 0, 0);
        enc.setBuffer(moe.w1p, 0, 1);
        enc.setBuffer(moe.w1s, 0, 2);
        enc.setBuffer(self.sc.slots, 0, 3);
        enc.setBuffer(self.sc.pairs, 0, 4);
        enc.setBuffer(self.sc.xp_act, 0, 5);
        enc.setU32Pair(c.latent, c.moe_inter, 6);
        enc.setF32U32(c.clamp_scale, 0, 7);
        enc.dispatchIndirect(self.sc.xp_ind, 0);
    } else {
        enc.setPipeline(self.pipes.xp_w1_wmma);
        enc.setBuffer(self.sc.lat_in, 0, 0);
        enc.setBuffer(moe.w1p, 0, 1);
        enc.setBuffer(moe.w1s, 0, 2);
        enc.setBuffer(self.sc.xp_tiles, 0, 3);
        enc.setBuffer(self.sc.pairs, 0, 4);
        enc.setBuffer(self.sc.xp_act, 0, 5);
        enc.setU32Pair(c.latent, c.moe_inter, 6);
        enc.setF32U32(c.clamp_scale, 0, 7);
        enc.dispatchIndirect(self.sc.xp_ind, 32);
    }
}

pub fn dispatchXpW2(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    if (rows == 1) {
        enc.setPipeline(self.pipes.xp_w2_r1);
        enc.setBuffer(self.sc.xp_act, 0, 0);
        enc.setBuffer(moe.w2p, 0, 1);
        enc.setBuffer(moe.w2s, 0, 2);
        enc.setBuffer(self.sc.tids, 0, 3);
        enc.setBuffer(self.sc.xp_out, 0, 4);
        enc.setU32Pair(c.moe_inter, c.latent, 5);
        enc.setU32Pair(c.topk, 0, 6);
        enc.dispatchGroups(nc_common.ceilDiv(c.latent, 8), c.topk, 1);
    } else if (rows <= 16) {
        enc.setPipeline(self.pipes.xp_w2_batched);
        enc.setBuffer(self.sc.xp_act, 0, 0);
        enc.setBuffer(moe.w2p, 0, 1);
        enc.setBuffer(moe.w2s, 0, 2);
        enc.setBuffer(self.sc.slots, 0, 3);
        enc.setBuffer(self.sc.xp_out, 0, 4);
        enc.setU32Pair(c.moe_inter, c.latent, 5);
        enc.dispatchIndirect(self.sc.xp_ind, 16);
    } else {
        enc.setPipeline(self.pipes.xp_w2_wmma);
        enc.setBuffer(self.sc.xp_act, 0, 0);
        enc.setBuffer(moe.w2p, 0, 1);
        enc.setBuffer(moe.w2s, 0, 2);
        enc.setBuffer(self.sc.xp_tiles, 0, 3);
        enc.setBuffer(self.sc.pairs, 0, 4);
        enc.setBuffer(self.sc.xp_out, 0, 5);
        enc.setU32Pair(c.moe_inter, c.latent, 6);
        enc.setF32U32(0.0, 0, 7);
        enc.dispatchIndirect(self.sc.xp_ind, 48);
    }
}

pub fn dispatchXpCombine(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    const c = &self.w.c;
    if (rows == 1) {
        enc.setPipeline(self.pipes.xp_combine_r1);
        enc.setBuffer(self.sc.xp_out, 0, 0);
        enc.setBuffer(self.sc.tw, 0, 1);
        enc.setRef(moe.expert_norm, 2);
        enc.setBuffer(self.sc.lat_norm, 0, 3);
        enc.setU32Pair(c.latent, c.topk, 4);
        enc.setF32U32(c.norm_eps, 0, 5);
        enc.dispatchGroups(1, 1, 1);
    } else {
        enc.setPipeline(self.pipes.xp_combine);
        enc.setBuffer(self.sc.xp_out, 0, 0);
        enc.setBuffer(self.sc.where, 0, 1);
        enc.setBuffer(self.sc.tw, 0, 2);
        enc.setRef(moe.expert_norm, 3);
        enc.setBuffer(self.sc.lat_norm, 0, 4);
        enc.setU32Pair(c.latent, c.topk, 5);
        enc.setU32Pair(rows, @bitCast(c.norm_eps), 6);
        enc.dispatchGroups(rows, 1, 1);
    }
}

pub fn encodeMoeFrom(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, routed_in: BufferRef, rows: u32) void {
    const c = &self.w.c;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;

    encodeDense(self, enc, routed_in, moe.gate, self.sc.rlogits.view(0), true, rows, H, c.experts, 0.0);
    encodeDense(self, enc, routed_in, moe.down_proj, self.sc.lat_in.view(0), false, rows, H, L, 0.0);
    if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
    enc.barrier();

    dispatchRouterTopk(self, enc, moe, rows);
    if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
    enc.barrier();

    if (rows > 1) {
        dispatchXpRoutePlan(self, enc, rows);
        enc.indirectBarrier();
    }
    dispatchXpW1(self, enc, moe, rows);
    enc.barrier();
    dispatchXpW2(self, enc, moe, rows);
    enc.barrier();
    dispatchXpCombine(self, enc, moe, rows);
    enc.barrier();
    encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
    enc.barrier();
}

pub fn encodeMoe(self: *const NemochonkModel, enc: *Encoder, moe: *const weights.MoeWeights, rows: u32) void {
    encodeMoeFrom(self, enc, moe, self.sc.x_shortcut.view(0), rows);
}

pub fn encodeArgmax(self: *const NemochonkModel, enc: *Encoder, out_tok_ref: BufferRef, rows: u32) void {
    enc.setPipeline(self.pipes.argmax_part);
    enc.setBuffer(self.sc.logits, 0, 0);
    enc.setBuffer(self.sc.argmax_part, 0, 1);
    enc.setU32Pair(self.w.c.vocab, rows, 2);
    enc.dispatchGroups(128, rows, 1);
    enc.barrier();

    enc.setPipeline(self.pipes.argmax_join);
    enc.setBuffer(self.sc.argmax_part, 0, 0);
    enc.setRef(out_tok_ref, 1);
    enc.setU32Pair(rows, 0, 2);
    enc.setBuffer(self.sc.tokens, 0, 3);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();
}

/// Fused LMHead + Argmax (M=1..5): skips FP32 logits VRAM traffic and argmax_part dispatch!
pub fn encodeLmHeadArgmax(
    self: *const NemochonkModel,
    enc: *Encoder,
    x: BufferRef,
    dw: weights.DenseWeight,
    out_tok_ref: BufferRef,
    rows: u32,
    remap_buf: ?gpu.Buffer,
) void {
    enc.setRef(x, 0);
    enc.setRef(dw.ref, 1);
    enc.setBuffer(self.sc.argmax_part, 0, 2);
    enc.setU32Pair(dw.K, dw.N, 3);
    enc.setPipeline(if (rows == 1) self.pipes.head_argmax_r1 else self.pipes.head_argmax_multi[nc_state.Pipelines.multiIdx(rows).?]);
    enc.dispatchGroups(128, 1, 1);
    enc.barrier();

    enc.setPipeline(self.pipes.argmax_join);
    enc.setBuffer(self.sc.argmax_part, 0, 0);
    enc.setRef(out_tok_ref, 1);
    enc.setU32Pair(rows, @intFromBool(remap_buf != null), 2);
    enc.setBuffer(remap_buf orelse self.sc.tokens, 0, 3);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();
}
