//! NemoChonk per-layer Vulkan compute encoders (dense, inline-scale wide residual, GDP WY/dec, WMMA DSA, argmax).
const std = @import("std");
const gpu = @import("gpu.zig");
const weights = @import("nemochonk_weights.zig");
const nc_state = @import("nemochonk_state.zig");
const kwide = @import("nemochonk_kernels_wide.zig");
const kgdp = @import("nemochonk_kernels_gdp.zig");
const kgdp_qkv = @import("nemochonk_kernels_gdp_qkv.zig");
const kdsa = @import("nemochonk_kernels_dsa.zig");
const nc_common = @import("nemochonk_kernels_common.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_moe = @import("nemochonk_layers_moe.zig");

pub const dispatchGateDown = nc_moe.dispatchGateDown;
pub const dispatchRouterTopk = nc_moe.dispatchRouterTopk;
pub const dispatchXpRoutePlan = nc_moe.dispatchXpRoutePlan;
pub const dispatchXpGatherX = nc_moe.dispatchXpGatherX;
pub const dispatchXpW1 = nc_moe.dispatchXpW1;
pub const dispatchXpW2 = nc_moe.dispatchXpW2;
pub const dispatchXpCombine = nc_moe.dispatchXpCombine;
pub const encodeMoeFrom = nc_moe.encodeMoeFrom;
pub const encodeMoe = nc_moe.encodeMoe;

const BufferRef = gpu.BufferRef;
const Encoder = gpu.Encoder;
const DsaState = nc_state.DsaState;
const NemochonkModel = nc_model.NemochonkModel;

pub const TreeCfg = struct {
    kept_path: u64 = 0xFEDCBA9876543210,
    tree_ops_lo: u64 = 0,
    tree_ops_hi: u64 = 0,
    tree_mode: bool = false,
    tree_end: u32 = 0,
};

pub const MidNorm = union(enum) {
    wide: struct {
        attn_conn: weights.WideConn,
        ffn_read_sc: [3]f32,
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
    if (dw.N <= 16) {
        enc.setPipeline(self.pipes.gemm_thin_n[oi]);
        enc.dispatchGroups(rows, nc_common.ceilDiv(dw.N, 4), 1);
    } else if (rows == 1) {
        enc.setPipeline(self.pipes.gemv_r1[oi]);
        enc.dispatchGroups(nc_common.ceilDiv(dw.N, 4), 1, 1);
    } else if (nc_state.Pipelines.multiIdx(rows)) |mi| {
        enc.setPipeline(self.pipes.gemv_multi[mi][oi]);
        enc.dispatchGroups(nc_common.ceilDiv(dw.N, 4), 1, 1);
    } else if (rows <= 16) {
        // Concurrent 2-chunk (8 + (rows-8)) zero-spill Wave32 GEMV (disjoint Y rows, shares W in L2/MALL, 100% FP32 exact!)
        const gx = nc_common.ceilDiv(dw.N, 4);
        enc.setPipeline(self.pipes.gemv_multi[8 - 2][oi]);
        enc.dispatchGroups(gx, 1, 1);
        const rem = rows - 8;
        const y_eb: usize = if (out_f32) 4 else 2;
        enc.setRef(x.at(8 * @as(usize, x_stride) * 2), 0);
        enc.setRef(y.at(8 * @as(usize, y_stride) * y_eb), 2);
        enc.setF32U32(clamp_scale, rem, 5);
        enc.setPipeline(if (rem == 1) self.pipes.gemv_r1[oi] else self.pipes.gemv_multi[rem - 2][oi]);
        enc.dispatchGroups(gx, 1, 1);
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
    f1: [3]f32,
    nw1: BufferRef,
    out1: BufferRef,
    f2: ?[3]f32,
    nw2: ?BufferRef,
    out2: ?BufferRef,
    rows: u32,
) void {
    const p = kwide.WideFastParams{
        .f1 = f1,
        .f2 = f2 orelse .{ 0.0, 0.0, 0.0 },
        .dim = self.w.c.hidden,
        .rows = rows,
        .eps = self.w.c.norm_eps,
        .flags = if (f2 != null) 2 else 0,
    };
    enc.setPipeline(self.pipes.wide_read_norm);
    enc.setBuffer(self.sc.streams, 0, 0);
    enc.setRef(nw1, 1);
    enc.setRef(out1, 2);
    enc.setRef(nw2 orelse nw1, 3);
    enc.setRef(out2 orelse out1, 4);
    enc.setValue(p, 5);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();
}

fn dispatchWideWriteRead(
    self: *const NemochonkModel,
    enc: *Encoder,
    upd: BufferRef,
    extra: ?BufferRef,
    conn: weights.WideConn,
    f1: [3]f32,
    nw1: BufferRef,
    out1: BufferRef,
    f2: ?[3]f32,
    nw2: ?BufferRef,
    out2: ?BufferRef,
    rows: u32,
) void {
    const p = kwide.WideFastParams{
        .ww = conn.ww,
        .rt = conn.rt,
        .f1 = f1,
        .f2 = f2 orelse .{ 0.0, 0.0, 0.0 },
        .dim = self.w.c.hidden,
        .rows = rows,
        .eps = self.w.c.norm_eps,
        .flags = @as(u32, @intFromBool(extra != null)) | (@as(u32, @intFromBool(f2 != null)) << 1),
    };
    enc.setPipeline(self.pipes.wide_write_read);
    enc.setBuffer(self.sc.streams, 0, 0);
    enc.setRef(upd, 1);
    enc.setRef(extra orelse upd, 2);
    enc.setRef(nw1, 3);
    enc.setRef(out1, 4);
    enc.setRef(nw2 orelse nw1, 5);
    enc.setRef(out2 orelse out1, 6);
    enc.setValue(p, 7);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn encodeWideWriteRead(
    self: *const NemochonkModel,
    enc: *Encoder,
    upd: BufferRef,
    extra: ?BufferRef,
    conn: weights.WideConn,
    f1: [3]f32,
    nw1: BufferRef,
    out1: BufferRef,
    f2: ?[3]f32,
    nw2: ?BufferRef,
    out2: ?BufferRef,
    rows: u32,
) void {
    dispatchWideWriteRead(self, enc, upd, extra, conn, f1, nw1, out1, f2, nw2, out2, rows);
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
    const p = kwide.WideFastParams{
        .ww = conn.ww,
        .rt = conn.rt,
        .dim = self.w.c.hidden,
        .rows = rows,
        .eps = self.w.c.norm_eps,
        .flags = @intFromBool(extra != null),
    };
    enc.setPipeline(self.pipes.wide_write);
    enc.setBuffer(self.sc.streams, 0, 0);
    enc.setRef(upd, 1);
    enc.setRef(extra orelse upd, 2);
    enc.setValue(p, 3);
    enc.dispatchGroups(nc_common.ceilDiv(self.w.c.hidden / 8, 256), rows, 1);
    enc.barrier();
}

pub fn dispatchMidNorm(self: *const NemochonkModel, enc: *Encoder, mid: MidNorm, rows: u32) void {
    switch (mid) {
        .wide => |w| dispatchWideWriteRead(self, enc, self.sc.m_out.view(0), null, w.attn_conn, w.ffn_read_sc, w.ffn_norm, self.sc.x_ffn.view(0), null, null, null, rows),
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

pub fn makeGdpWyParams(self: *const NemochonkModel, gdp_idx: u32, g: *const weights.GdpWeights, rows: u32) kgdp_qkv.GdpWyParams {
    const gst = &self.st.gdp[gdp_idx];
    const base = self.sc.gdp_wy.gpu_addr;
    const o = self.sc.gdp_wy_offs;
    return .{
        .S = gst.S.gpu_addr,
        .conv = gst.conv.gpu_addr,
        .conv_q = g.conv_q.gpu_addr,
        .conv_k = g.conv_k.gpu_addr,
        .conv_v = g.conv_v.gpu_addr,
        .A_log = g.A_log.gpu_addr,
        .dt_bias = g.dt_bias.gpu_addr,
        .scr_q = base + o.q,
        .scr_k = base + o.k,
        .scr_v = base + o.v,
        .scr_w = base + o.w,
        .scr_u = base + o.u,
        .scr_kdt = base + o.kdt,
        .scr_m = base + o.m,
        .scr_lg = base + o.lg,
        .scr_bt = base + o.bt,
        .scr_gend = base + o.gend,
        .rows = rows,
        .nc = nc_common.ceilDiv(rows, kgdp_qkv.C_TOK),
    };
}

pub fn dispatchGdpWyQkv(self: *const NemochonkModel, enc: *Encoder, p: kgdp_qkv.GdpWyParams) void {
    enc.setPipeline(self.pipes.gdp_chunk_qkv);
    enc.setBuffer(self.sc.qkvg, 0, 0);
    enc.setValue(p, 1);
    enc.dispatchGroups(kgdp.H_NUM, p.nc, 1);
}

pub fn dispatchGdpWyBlock(self: *const NemochonkModel, enc: *Encoder, p: kgdp_qkv.GdpWyParams) void {
    enc.setPipeline(self.pipes.gdp_chunk_wy);
    enc.setValue(p, 0);
    enc.dispatchGroups(kgdp.H_NUM, p.nc, 1);
}

pub fn dispatchGdpWyRecur(self: *const NemochonkModel, enc: *Encoder, p: kgdp_qkv.GdpWyParams) void {
    enc.setPipeline(self.pipes.gdp_chunk_recur);
    enc.setBuffer(self.sc.qkvg, 0, 0);
    enc.setBuffer(self.sc.gdp_u, 0, 1);
    enc.setValue(p, 2);
    enc.dispatchGroups(2, kgdp.H_NUM, 1);
}

pub fn dispatchGdpONorm(self: *const NemochonkModel, enc: *Encoder, g: *const weights.GdpWeights, rows: u32) void {
    enc.setPipeline(self.pipes.gdp_o_norm);
    enc.setBuffer(self.sc.gdp_u, 0, 0);
    enc.setRef(g.o_norm, 1);
    enc.setBuffer(self.sc.gdp_y, 0, 2);
    enc.setU32Pair(rows, @bitCast(self.w.c.norm_eps), 3);
    enc.dispatchGroups(rows, kgdp.H_NUM / 4, 1);
}

pub fn useGdpWy(self: *const NemochonkModel, rows: u32, commit: bool, kept: u32, tree: TreeCfg) bool {
    return commit and rows >= 32 and kept == 0 and !tree.tree_mode and self.w.c.gdp_heads == kgdp.H_NUM and self.w.c.gdp_decay_lower_bound == -12.0;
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
        .tree_ops_lo = tree.tree_ops_lo,
        .tree_ops_hi = tree.tree_ops_hi,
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
    if (useGdpWy(self, rows, commit, kept, tree)) {
        const p = makeGdpWyParams(self, gdp_idx, g, rows);
        dispatchGdpWyQkv(self, enc, p);
        enc.barrier();
        dispatchGdpWyBlock(self, enc, p);
        enc.barrier();
        dispatchGdpWyRecur(self, enc, p);
        enc.barrier();
        dispatchGdpONorm(self, enc, g, rows);
        enc.barrier();
    } else {
        dispatchGdpDec(self, enc, gdp_idx, g, rows, commit, kept, tree);
        enc.barrier();
    }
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
    const is_tree = (mqa_flags & 2) != 0;
    if (splits == 1 and !is_tree and rows > 16 and c.attn_heads == kdsa.N_HEADS) {
        enc.setPipeline(self.pipes.dsa_mqa_wmma);
        enc.setBuffer(self.sc.dsa_qkv, 0, 0);
        enc.setBuffer(arena.kv, 0, 1);
        enc.setBuffer(self.sc.topk_idx, 0, 2);
        enc.setBuffer(self.sc.dsa_y, 0, 3);
        enc.setU32Pair(rows, pos_start, 4);
        enc.setU32Pair(stride, c.dsa_topk, 5);
        enc.setU32Pair(mqa_flags & 1, 0, 6);
        enc.dispatchGroups(rows, 1, 1);
    } else if (splits == 1) {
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

pub fn encodeDsaIxScoreTopk(
    self: *const NemochonkModel,
    enc: *Encoder,
    arena: DsaState,
    rows: u32,
    pos_start: u32,
    active_len: u32,
    tree: TreeCfg,
) void {
    const s_stride: u32 = @min(self.st.max_ctx, (active_len + 3) & ~@as(u32, 3));
    const use_wmma = !tree.tree_mode and rows > 16 and self.w.c.ix_heads == kdsa.IDX_HEADS;
    var rb: u32 = 0;
    while (rb < rows) {
        const sub_r = @min(self.sc.ix_rows_max, rows - rb);
        if (use_wmma) {
            enc.setPipeline(self.pipes.dsa_ix_scores_wmma);
            enc.setBuffer(self.sc.ix_q, 0, 0);
            enc.setBuffer(self.sc.ix_w, 0, 1);
            enc.setBuffer(arena.ix, 0, 2);
            enc.setBuffer(self.sc.ix_scores, 0, 3);
            enc.setU32Pair(sub_r, rb, 4);
            enc.setU32Pair(pos_start, s_stride, 5);
            enc.setU32Pair(self.w.c.dsa_topk, 0, 6);
            enc.dispatchGroups(nc_common.ceilDiv(active_len, 64), nc_common.ceilDiv(sub_r, 32), 1);
        } else {
            enc.setPipeline(self.pipes.dsa_ix_scores);
            enc.setBuffer(self.sc.ix_q, 0, 0);
            enc.setBuffer(self.sc.ix_w, 0, 1);
            enc.setBuffer(arena.ix, 0, 2);
            enc.setBuffer(self.sc.ix_scores, 0, 3);
            enc.setU32Pair(sub_r, rb, 4);
            enc.setU32Pair(pos_start, s_stride, 5);
            enc.setU32Pair(self.w.c.dsa_topk, @intFromBool(tree.tree_mode), 6);
            enc.setBuffer(self.sc.tree_mask, 0, 7);
            enc.setU32Pair(self.w.c.ix_heads, @bitCast(self.w.c.ixWeightScale()), 8);
            enc.dispatchGroups(nc_common.ceilDiv(active_len, 4), sub_r, 1);
        }
        enc.barrier();

        enc.setPipeline(self.pipes.dsa_ix_topk);
        enc.setBuffer(self.sc.ix_scores, 0, 0);
        enc.setBuffer(self.sc.topk_idx, 0, 1);
        enc.setU32Pair(sub_r, rb, 2);
        enc.setU32Pair(pos_start, s_stride, 3);
        enc.setU32Pair(self.w.c.dsa_topk, @intFromBool(tree.tree_mode), 4);
        enc.setBuffer(self.sc.tree_mask, 0, 5);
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

    const splits: u32 = if (rows > 16 or active_len <= 512) 1 else if (active_len <= 1024) 4 else 16;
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

/// Fused LMHead + Argmax (M=1..16): skips FP32 logits VRAM traffic and argmax_part dispatch!
pub fn encodeLmHeadArgmax(self: *const NemochonkModel, enc: *Encoder, x: BufferRef, dw: weights.DenseWeight, out_tok_ref: BufferRef, rows: u32, remap_buf: ?gpu.Buffer) void {
    enc.setRef(x, 0);
    enc.setRef(dw.ref, 1);
    enc.setBuffer(self.sc.argmax_part, 0, 2);
    enc.setU32Pair(dw.K, dw.N, 3);
    if (rows == 1) {
        enc.setPipeline(self.pipes.head_argmax_r1);
        enc.dispatchGroups(128, 1, 1);
    } else if (nc_state.Pipelines.multiIdx(rows)) |mi| {
        enc.setPipeline(self.pipes.head_argmax_multi[mi]);
        enc.dispatchGroups(128, 1, 1);
    } else {
        enc.setPipeline(self.pipes.head_argmax_multi[8 - 2]);
        enc.dispatchGroups(128, 1, 1);
        const rem = rows - 8;
        enc.setRef(x.at(8 * @as(usize, dw.K) * 2), 0);
        enc.setBuffer(self.sc.argmax_part, 8 * 128 * 8, 2);
        enc.setPipeline(if (rem == 1) self.pipes.head_argmax_r1 else self.pipes.head_argmax_multi[rem - 2]);
        enc.dispatchGroups(128, 1, 1);
    }
    enc.barrier();

    enc.setPipeline(self.pipes.argmax_join);
    enc.setBuffer(self.sc.argmax_part, 0, 0);
    enc.setRef(out_tok_ref, 1);
    enc.setU32Pair(rows, @intFromBool(remap_buf != null), 2);
    enc.setBuffer(remap_buf orelse self.sc.tokens, 0, 3);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();
}
