//! Concurrent Mixer || Latent Shortcut MoE encoders for NemoChonk (GDP+MoE and DSA+MoE).
//! Overlaps chunkwise WY GDP / WMMA DSA with fused gate_down + 4-bucket MXFP4 MoE behind minimal barriers!
const std = @import("std");
const gpu = @import("gpu.zig");
const weights = @import("nemochonk_weights.zig");
const nc_state = @import("nemochonk_state.zig");
const nc_layers = @import("nemochonk_layers.zig");
const nc_model = @import("nemochonk_model.zig");

const Encoder = gpu.Encoder;
const DsaState = nc_state.DsaState;
const NemochonkModel = nc_model.NemochonkModel;
const TreeCfg = nc_layers.TreeCfg;
const MidNorm = nc_layers.MidNorm;

const encodeDense = nc_layers.encodeDense;
const dispatchGateDown = nc_layers.dispatchGateDown;
const dispatchMidNorm = nc_layers.dispatchMidNorm;
const dispatchGdpDec = nc_layers.dispatchGdpDec;
const dispatchDsaKvWrite = nc_layers.dispatchDsaKvWrite;
const dispatchDsaMqa1 = nc_layers.dispatchDsaMqa1;
const dispatchDsaMqaMerge = nc_layers.dispatchDsaMqaMerge;
const encodeDsaIxScoreTopk = nc_layers.encodeDsaIxScoreTopk;
const dispatchRouterTopk = nc_layers.dispatchRouterTopk;
const dispatchXpRoutePlan = nc_layers.dispatchXpRoutePlan;
const dispatchXpGatherX = nc_layers.dispatchXpGatherX;
const dispatchXpW1 = nc_layers.dispatchXpW1;
const dispatchXpW2 = nc_layers.dispatchXpW2;
const dispatchXpCombine = nc_layers.dispatchXpCombine;

/// Concurrent GDP Mixer + WideWriteRead + Latent Shortcut MoE!
pub fn encodeGdpMoeConcurrent(
    self: *const NemochonkModel,
    enc: *Encoder,
    gdp_idx: u32,
    g: *const weights.GdpWeights,
    mid: MidNorm,
    moe: *const weights.MoeWeights,
    rows: u32,
    commit: bool,
    kept: u32,
    tree: TreeCfg,
) void {
    const c = &self.w.c;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;

    // Stage 1: gdp.qkvg_fused || moe.gate_down
    encodeDense(self, enc, self.sc.x_mixer.view(0), g.qkvg_fused, self.sc.qkvg.view(0), false, rows, H, c.gdpQkvgDbDim(), 0.0);
    dispatchGateDown(self, enc, moe, rows);
    enc.barrier();

    if (nc_layers.useGdpWy(self, rows, commit, kept, tree)) {
        // Prefill WY path: overlap 4-stage chunkwise WY GDP with router, plan, gather_x, and W1!
        const p = nc_layers.makeGdpWyParams(self, gdp_idx, g, rows);
        nc_layers.dispatchGdpWyQkv(self, enc, p);
        dispatchRouterTopk(self, enc, moe, rows);
        enc.barrier();

        nc_layers.dispatchGdpWyBlock(self, enc, p);
        dispatchXpRoutePlan(self, enc, rows);
        enc.indirectBarrier();

        nc_layers.dispatchGdpWyRecur(self, enc, p);
        dispatchXpGatherX(self, enc, rows);
        enc.barrier();

        nc_layers.dispatchGdpONorm(self, enc, g, rows);
        dispatchXpW1(self, enc, moe, rows);
        enc.barrier();

        encodeDense(self, enc, self.sc.gdp_y.view(0), g.wo, self.sc.m_out.view(0), false, rows, c.gdpOutDim(), H, 0.0);
        dispatchXpW2(self, enc, moe, rows);
        enc.barrier();

        dispatchMidNorm(self, enc, mid, rows);
        dispatchXpCombine(self, enc, moe, rows);
        enc.barrier();

        if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
        encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
        enc.barrier();

        if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
        enc.barrier();
        return;
    }

    // Decode / Tree path (rows = 1..16 or !commit)
    dispatchGdpDec(self, enc, gdp_idx, g, rows, commit, kept, tree);
    dispatchRouterTopk(self, enc, moe, rows);
    enc.barrier();

    if (rows == 1) {
        encodeDense(self, enc, self.sc.gdp_y.view(0), g.wo, self.sc.m_out.view(0), false, rows, c.gdpOutDim(), H, 0.0);
        dispatchXpW1(self, enc, moe, rows);
        enc.barrier();

        dispatchMidNorm(self, enc, mid, rows);
        dispatchXpW2(self, enc, moe, rows);
        enc.barrier();

        if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
        dispatchXpCombine(self, enc, moe, rows);
        enc.barrier();

        if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
        encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
        enc.barrier();
    } else {
        encodeDense(self, enc, self.sc.gdp_y.view(0), g.wo, self.sc.m_out.view(0), false, rows, c.gdpOutDim(), H, 0.0);
        dispatchXpRoutePlan(self, enc, rows);
        enc.indirectBarrier();

        if (rows > 16) {
            dispatchMidNorm(self, enc, mid, rows);
            dispatchXpGatherX(self, enc, rows);
            enc.barrier();
            if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
            dispatchXpW1(self, enc, moe, rows);
            enc.barrier();
            if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
            dispatchXpW2(self, enc, moe, rows);
            enc.barrier();
            dispatchXpCombine(self, enc, moe, rows);
            enc.barrier();
            encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
            enc.barrier();
        } else {
            dispatchMidNorm(self, enc, mid, rows);
            dispatchXpW1(self, enc, moe, rows);
            enc.barrier();
            if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
            dispatchXpW2(self, enc, moe, rows);
            enc.barrier();
            if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
            dispatchXpCombine(self, enc, moe, rows);
            enc.barrier();
            encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
            enc.barrier();
        }
    }
}

/// Concurrent DSA Mixer + MidNorm (WideWriteRead or MTP AddRmsNorm) + Latent Shortcut MoE!
pub fn encodeDsaMoeConcurrent(
    self: *const NemochonkModel,
    enc: *Encoder,
    d: *const weights.DsaWeights,
    arena: DsaState,
    mid: MidNorm,
    moe: *const weights.MoeWeights,
    rows: u32,
    pos_start: u32,
    use_sparse: bool,
    tree: TreeCfg,
) void {
    const c = &self.w.c;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;
    const has_ix = d.indexer != null;
    const stride = if (has_ix) c.dsaQkvIxDim() else c.dsaQkvDim();
    const active_len = if (tree.tree_mode and tree.tree_end > 0) tree.tree_end else pos_start + rows;
    const sparse_active = use_sparse and has_ix and active_len > c.dsa_topk;

    // Stage 1: dsa_qkv || gate_down (+ sparse layer_norm & thin-N weights_proj)
    encodeDense(self, enc, self.sc.x_mixer.view(0), d.qkv_fused, self.sc.dsa_qkv.view(0), false, rows, H, stride, 0.0);
    dispatchGateDown(self, enc, moe, rows);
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

    // Stage 2: dsa_kv_ix_write || router_topk (+ sparse wq_b)
    dispatchDsaKvWrite(self, enc, d, arena, rows, pos_start, stride);
    dispatchRouterTopk(self, enc, moe, rows);
    if (sparse_active) {
        const ix = &d.indexer.?;
        encodeDense(self, enc, self.sc.ix_qn.view(0), ix.wq_b, self.sc.ix_q.view(0), false, rows, H, c.ix_heads * c.ix_dim, 0.0);
    }
    enc.barrier();
    if (sparse_active) encodeDsaIxScoreTopk(self, enc, arena, rows, pos_start, active_len, tree);

    const splits: u32 = if (rows > 16 or active_len <= 512) 1 else if (active_len <= 1024) 4 else 16;
    const mqa_flags: u32 = @as(u32, @intFromBool(sparse_active)) | (@as(u32, @intFromBool(tree.tree_mode)) << 1);

    dispatchDsaMqa1(self, enc, arena, rows, pos_start, stride, splits, mqa_flags);
    if (rows == 1) {
        dispatchXpW1(self, enc, moe, rows);
        enc.barrier();
    } else {
        dispatchXpRoutePlan(self, enc, rows);
        enc.indirectBarrier();
    }

    if (rows == 1) {
        if (splits > 1) {
            dispatchDsaMqaMerge(self, enc, rows, splits);
            dispatchXpW2(self, enc, moe, rows);
            enc.barrier();
            encodeDense(self, enc, self.sc.dsa_y.view(0), d.wo, self.sc.m_out.view(0), false, rows, c.dsaOutDim(), H, 0.0);
            dispatchXpCombine(self, enc, moe, rows);
            enc.barrier();
            dispatchMidNorm(self, enc, mid, rows);
            encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
            enc.barrier();
            if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
            enc.barrier();
            if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
            enc.barrier();
        } else {
            encodeDense(self, enc, self.sc.dsa_y.view(0), d.wo, self.sc.m_out.view(0), false, rows, c.dsaOutDim(), H, 0.0);
            dispatchXpW2(self, enc, moe, rows);
            enc.barrier();
            dispatchMidNorm(self, enc, mid, rows);
            dispatchXpCombine(self, enc, moe, rows);
            enc.barrier();
            if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
            encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
            enc.barrier();
            if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
            enc.barrier();
        }
    } else if (rows <= 16) {
        if (splits > 1) {
            dispatchDsaMqaMerge(self, enc, rows, splits);
            dispatchXpW1(self, enc, moe, rows);
            enc.barrier();
            encodeDense(self, enc, self.sc.dsa_y.view(0), d.wo, self.sc.m_out.view(0), false, rows, c.dsaOutDim(), H, 0.0);
            dispatchXpW2(self, enc, moe, rows);
            enc.barrier();
            dispatchMidNorm(self, enc, mid, rows);
            dispatchXpCombine(self, enc, moe, rows);
            enc.barrier();
            if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
            encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
            enc.barrier();
            if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
            enc.barrier();
        } else {
            encodeDense(self, enc, self.sc.dsa_y.view(0), d.wo, self.sc.m_out.view(0), false, rows, c.dsaOutDim(), H, 0.0);
            dispatchXpW1(self, enc, moe, rows);
            enc.barrier();
            dispatchMidNorm(self, enc, mid, rows);
            dispatchXpW2(self, enc, moe, rows);
            enc.barrier();
            if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
            dispatchXpCombine(self, enc, moe, rows);
            enc.barrier();
            if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
            encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
            enc.barrier();
        }
    } else {
        encodeDense(self, enc, self.sc.dsa_y.view(0), d.wo, self.sc.m_out.view(0), false, rows, c.dsaOutDim(), H, 0.0);
        dispatchXpGatherX(self, enc, rows);
        enc.barrier();
        dispatchMidNorm(self, enc, mid, rows);
        dispatchXpW1(self, enc, moe, rows);
        enc.barrier();
        if (moe.shared_w1) |sw1| encodeDense(self, enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, rows, H, I, c.clamp_scale);
        dispatchXpW2(self, enc, moe, rows);
        enc.barrier();
        if (moe.shared_w2) |sw2| encodeDense(self, enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, rows, I, H, 0.0);
        dispatchXpCombine(self, enc, moe, rows);
        enc.barrier();
        encodeDense(self, enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, rows, L, H, 0.0);
        enc.barrier();
    }
}
