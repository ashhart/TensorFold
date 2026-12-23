//! Concurrent 100% bit-exact Speculative Tree Mixer || Routed MoE encoders (GDP tree + DSA tree, rows <= 16).
const mtl = @import("metal");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");
const conc = @import("layer_concurrent.zig");

const Ctx = layer.Ctx;
const Ref = kernels.Ref;

pub fn encodeDsaProjTo(x: Ctx, e: mtl.ComputeEncoder, d: *const weights.Dsa, dst: Ref, rows: u32, stride: u32) void {
    x.k.denseEx(e, x.sc.ref("x_mixer"), x.sc.ref("x_mixer_aux"), x.auxMode(rows), d.qkv_fused, dst, false, false, .{
        .K = x.c.hidden,
        .N = stride,
        .rows = rows,
        .x_stride = x.c.hidden,
        .y_stride = stride,
    }, null);
}

/// Concurrent Speculative Tree GDP + WideWriteRead + Latent Shortcut MoE (rows <= 16, arbitrary parent[i] < i).
pub fn runGdpMoeTreeConcurrent(
    x: Ctx,
    e: mtl.ComputeEncoder,
    gdp_idx: u32,
    g: *const weights.Gdp,
    attn_conn: weights.WideConn,
    ffn_conn: weights.WideConn,
    ffn_norm: Ref,
    m: *const weights.Moe,
    wide_args: kernels.WideArgs,
) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const rows = sc.rows;
    _ = wide_args;
    const g_arena = x.st.gdp[gdp_idx];
    const gst = x.st.gdpState(gdp_idx);
    const gw = layer.gdpWeightsOf(g);
    const ta = kernels.TreeGdpArgs{
        .rows = rows,
        .slot = sc.tree_slot,
        .eps = c.norm_eps,
        .save_snap = 1,
        .accepted_node = -1,
        .h_num = c.gdp_heads,
        .decay_lower_bound = c.gdp_decay_lower_bound,
    };
    var stage: u8 = 0;

    // Wave 1: GDP qkvg(x_mixer) || MoE gateDown(x_shortcut)
    layer.encodeGdpProj(x, e, g);
    layer.encodeMoeGateDown(x, e, m, rows);
    layer.sync(e);

    // Wave 2: GDP tree_conv || MoE routeTopkPlan
    k.gdpTreeConv(e, sc.ref("qkvg"), sc.ref("tree_parents"), sc.ref("tree_t_qk"), sc.ref("tree_t_v"), sc.ref("tree_t_gb"), .{ .buf = g_arena.conv_tree }, gst, gw, ta);
    layer.encodeMoeTopk(x, e, m, rows);
    layer.sync(e);

    // Wave 3: GDP tree_step (in-register 16-node + S_tree snap) || MoE xp_w1_rp5_slab
    k.gdpTreeStep(e, sc.ref("tree_t_qk"), sc.ref("tree_t_v"), sc.ref("tree_t_gb"), sc.ref("qkvg"), sc.ref("tree_parents"), .{ .buf = g_arena.S }, .{ .buf = g_arena.S_tree }, sc.ref("gdp_u"), ta);
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Wave 4: GDP tree_onorm (fused wave-packed gdp_y for r>=6!) || MoE xp_w2_rp5_slab
    const wv_y = (rows >= 6 and rows <= 16 and g.wo.lbf11 != null);
    var ta_on = ta;
    if (wv_y) ta_on.save_snap |= 2;
    k.gdpTreeOnorm(e, sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), ta_on);
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Wave 5: GDP wo || MoE combine_norm
    k.denseEx(e, sc.ref("gdp_y"), sc.ref("gdp_y"), if (wv_y) .wv else .bf16, g.wo, sc.ref("m_out"), false, false, .{
        .K = c.gdpOutDim(),
        .N = H,
        .rows = rows,
        .x_stride = c.gdpOutDim(),
        .y_stride = H,
    }, sc.ref("lbf11_xp"));
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Wave 6: WideWriteReadFast (inline scales + fused x_ffn_aux!) || MoE up_proj
    k.wideWriteReadFast(e, sc.ref("streams"), sc.ref("m_out"), null, ffn_norm, sc.ref("x_ffn"), null, null, sc.ref("x_ffn_aux"), null, .{
        .D = H,
        .rows = rows,
        .eps = c.norm_eps,
        .flags = layer.wideAuxFlags(rows, false, false, x.has_aux, false),
        .ww = attn_conn.ww,
        .rt = attn_conn.rt,
        .f1 = ffn_conn.rd,
        .f2 = .{ 0, 0, 0 },
    });
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Waves 7-8: Shared expert w1 -> w2 (draining any leftover routed stage if needed).
    layer.encodeMoeSharedW1(x, e, m, rows);
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);
    layer.encodeMoeSharedW2(x, e, m, rows);
    while (stage < 6) {
        layer.sync(e);
        layer.stepRoutedStage(x, e, m, rows, &stage);
    }
}

/// Concurrent Speculative Tree DSA + FFN Bridge + Latent Shortcut MoE (target DSA blocks AND batched MTP tree.
pub fn runDsaMoeTreeConcurrent(
    x: Ctx,
    e: mtl.ComputeEncoder,
    d: *const weights.Dsa,
    kv_cache: mtl.Buffer,
    ix_cache: mtl.Buffer,
    qkv_all: Ref,
    q_off: u32,
    anc_mask: Ref,
    ix_mrows: Ref,
    slot: u32,
    prefix_len: u32,
    rows: u32,
    use_sparse: bool,
    bridge: conc.FfnBridge,
    m: *const weights.Moe,
    wide_args: kernels.WideArgs,
) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const has_ix = (d.indexer != null);
    const stride = if (has_ix) c.dsaQkvIxDim() else c.dsaQkvDim();
    const q_dim = c.dsaOutDim();
    const sparse_active = use_sparse and prefix_len > c.dsa_topk;
    const max_active_len = prefix_len + q_off + rows;
    const splits: u32 = if (max_active_len <= 64) 1 else if (max_active_len <= 256) 4 else 16;
    const ta = kernels.DsaTreeArgs{
        .rows = rows,
        .slot = slot,
        .slot_keys = x.st.limits.max_ctx,
        .prefix_len = prefix_len,
        .topk = c.dsa_topk,
        .use_sparse = @intFromBool(sparse_active),
        .splits = splits,
        .qkv_stride = stride,
        .has_ix = @intFromBool(has_ix),
        .n_accept = 0,
        .q_off = q_off,
        .n_heads = c.attn_heads,
    };
    const qkv_dst = qkv_all.at(@as(usize, q_off) * stride * 2);
    var stage: u8 = 0;

    // Wave 1: DSA qkv (directly into qkv_all[q_off..]) (+ indexer norms/weights if sparse) || MoE gateDown
    encodeDsaProjTo(x, e, d, qkv_dst, rows, stride);
    if (d.indexer) |*ix| if (sparse_active) {
        k.layerNorm(e, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{
            .D = H,
            .x_stride = H,
            .y_stride = H,
            .eps = c.ix_norm_eps,
        });
        k.dense(e, sc.ref("x_mixer"), ix.weights_proj, sc.ref("ix_w"), false, .{
            .K = H,
            .N = c.ix_heads,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads,
        });
    };
    layer.encodeMoeGateDown(x, e, m, rows);
    layer.sync(e);

    // Wave 2: MoE routeTopkPlan (+ ix_wq_b if sparse) — ZERO speculative KV cache writes!
    if (d.indexer) |*ix| if (sparse_active) {
        k.dense(e, sc.ref("ix_qn"), ix.wq_b, sc.ref("ix_q"), false, .{
            .K = H,
            .N = c.ix_heads * c.ix_dim,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads * c.ix_dim,
        });
    };
    layer.encodeMoeTopk(x, e, m, rows);
    layer.sync(e);

    // Optional sparse indexer over committed prefix [0..prefix_len-1], overlapped with routed MoE!
    if (d.indexer != null and sparse_active) {
        const ia = kernels.DsaArgs{
            .rows = rows,
            .slot_keys = x.st.limits.max_ctx,
            .topk = c.dsa_topk,
            .use_sparse = 1,
            .splits = splits,
            .qkv_stride = stride,
            .has_ix = 1,
            .scores_stride = (prefix_len + 15) & ~@as(u32, 15),
            .n_heads = c.attn_heads,
            .ix_heads = c.ix_heads,
            .ix_w_scale = c.ixWeightScale(),
        };
        if (sc.force_scalar_dsa) {
            k.dsaIxScoresScalar(e, sc.ref("ix_q"), sc.ref("ix_w"), .{ .buf = ix_cache }, ix_mrows, sc.ref("ix_scores"), prefix_len, ia);
        } else {
            k.dsaIxScores(e, sc.ref("ix_q"), sc.ref("ix_w"), .{ .buf = ix_cache }, ix_mrows, sc.ref("ix_scores"), prefix_len, true, false, ia);
        }
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);
        if (sc.force_scalar_dsa) {
            k.dsaIxTopkSingle(e, sc.ref("ix_scores"), ix_mrows, sc.ref("topk_idx"), ia);
        } else {
            k.dsaIxTopk(e, sc.ref("ix_scores"), ix_mrows, sc.ref("topk_idx"), prefix_len, sc.dsaTopkScratch(), ia);
        }
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);
    }

    // Wave 3: Tree MQA Split (attends committed BF16 KV + live ancestors via anc_mask) || routed MoE
    k.dsaTreeMqaSplit(e, qkv_all, .{ .buf = kv_cache }, sc.ref("topk_idx"), anc_mask, sc.ref("dsa_partial"), ta);
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Wave 4: Tree MQA Merge || routed MoE
    k.dsaTreeMqaMerge(e, sc.ref("dsa_partial"), sc.ref("dsa_y"), ta);
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Wave 5: DSA wo || routed MoE
    k.denseWv(e, sc.ref("dsa_y"), d.wo, sc.ref("m_out"), false, .{
        .K = q_dim,
        .N = H,
        .rows = rows,
        .x_stride = q_dim,
        .y_stride = H,
    }, sc.ref("lbf11_xp"));
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Wave 6: FFN bridge || routed MoE
    switch (bridge) {
        .wide => |wb| k.wideWriteReadFast(e, sc.ref("streams"), sc.ref("m_out"), null, wb.ffn_norm, sc.ref("x_ffn"), null, null, sc.ref("x_ffn_aux"), null, .{
            .D = H,
            .rows = rows,
            .eps = c.norm_eps,
            .flags = layer.wideAuxFlags(rows, false, false, x.has_aux, false),
            .ww = wb.attn_conn.ww,
            .rt = wb.attn_conn.rt,
            .f1 = wb.ffn_conn.rd,
            .f2 = .{ 0, 0, 0 },
        }),
        .mtp => |mb| k.addRmsNorm(e, sc.ref("mtp_res"), sc.ref("m_out"), null, mb.ffn_norm, sc.ref("x_ffn"), wide_args),
    }
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Waves 7-8: Shared w1/w2 overlapped with any remaining routed MoE stages.
    layer.encodeMoeSharedW1(x, e, m, rows);
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);
    layer.encodeMoeSharedW2(x, e, m, rows);
    while (stage < 6) {
        layer.sync(e);
        layer.stepRoutedStage(x, e, m, rows, &stage);
    }
}

/// Standalone Speculative Tree DSA (used for non-shortcut MTP layers where MoE runs sequentially after DSA).
pub fn runDsaTree(
    x: Ctx,
    e: mtl.ComputeEncoder,
    d: *const weights.Dsa,
    kv_cache: mtl.Buffer,
    ix_cache: mtl.Buffer,
    qkv_all: Ref,
    q_off: u32,
    anc_mask: Ref,
    ix_mrows: Ref,
    slot: u32,
    prefix_len: u32,
    rows: u32,
    use_sparse: bool,
) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const has_ix = (d.indexer != null);
    const stride = if (has_ix) c.dsaQkvIxDim() else c.dsaQkvDim();
    const q_dim = c.dsaOutDim();
    const sparse_active = use_sparse and prefix_len > c.dsa_topk;
    const max_active_len = prefix_len + q_off + rows;
    const splits: u32 = if (max_active_len <= 64) 1 else if (max_active_len <= 256) 4 else 16;
    const ta = kernels.DsaTreeArgs{
        .rows = rows,
        .slot = slot,
        .slot_keys = x.st.limits.max_ctx,
        .prefix_len = prefix_len,
        .topk = c.dsa_topk,
        .use_sparse = @intFromBool(sparse_active),
        .splits = splits,
        .qkv_stride = stride,
        .has_ix = @intFromBool(has_ix),
        .n_accept = 0,
        .q_off = q_off,
        .n_heads = c.attn_heads,
    };
    const qkv_dst = qkv_all.at(@as(usize, q_off) * stride * 2);
    encodeDsaProjTo(x, e, d, qkv_dst, rows, stride);
    if (d.indexer) |*ix| if (sparse_active) {
        k.layerNorm(e, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{
            .D = H,
            .x_stride = H,
            .y_stride = H,
            .eps = c.ix_norm_eps,
        });
        k.dense(e, sc.ref("x_mixer"), ix.weights_proj, sc.ref("ix_w"), false, .{
            .K = H,
            .N = c.ix_heads,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads,
        });
    };
    layer.sync(e);
    if (d.indexer) |*ix| if (sparse_active) {
        k.dense(e, sc.ref("ix_qn"), ix.wq_b, sc.ref("ix_q"), false, .{
            .K = H,
            .N = c.ix_heads * c.ix_dim,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads * c.ix_dim,
        });
        layer.sync(e);
        const ia = kernels.DsaArgs{
            .rows = rows,
            .slot_keys = x.st.limits.max_ctx,
            .topk = c.dsa_topk,
            .use_sparse = 1,
            .splits = splits,
            .qkv_stride = stride,
            .has_ix = 1,
            .scores_stride = (prefix_len + 15) & ~@as(u32, 15),
            .n_heads = c.attn_heads,
            .ix_heads = c.ix_heads,
            .ix_w_scale = c.ixWeightScale(),
        };
        if (sc.force_scalar_dsa) {
            k.dsaIxScoresScalar(e, sc.ref("ix_q"), sc.ref("ix_w"), .{ .buf = ix_cache }, ix_mrows, sc.ref("ix_scores"), prefix_len, ia);
        } else {
            k.dsaIxScores(e, sc.ref("ix_q"), sc.ref("ix_w"), .{ .buf = ix_cache }, ix_mrows, sc.ref("ix_scores"), prefix_len, true, false, ia);
        }
        layer.sync(e);
        if (sc.force_scalar_dsa) {
            k.dsaIxTopkSingle(e, sc.ref("ix_scores"), ix_mrows, sc.ref("topk_idx"), ia);
        } else {
            k.dsaIxTopk(e, sc.ref("ix_scores"), ix_mrows, sc.ref("topk_idx"), prefix_len, sc.dsaTopkScratch(), ia);
        }
        layer.sync(e);
    };
    k.dsaTreeMqaSplit(e, qkv_all, .{ .buf = kv_cache }, sc.ref("topk_idx"), anc_mask, sc.ref("dsa_partial"), ta);
    layer.sync(e);
    k.dsaTreeMqaMerge(e, sc.ref("dsa_partial"), sc.ref("dsa_y"), ta);
    layer.sync(e);
    k.denseWv(e, sc.ref("dsa_y"), d.wo, sc.ref("m_out"), false, .{
        .K = q_dim,
        .N = H,
        .rows = rows,
        .x_stride = q_dim,
        .y_stride = H,
    }, sc.ref("lbf11_xp"));
}

pub fn encodeGdpTreeCore(x: Ctx, e: mtl.ComputeEncoder, gdp_idx: u32, g: *const weights.Gdp) void {
    const k = x.k;
    const sc = x.sc;
    const g_arena = x.st.gdp[gdp_idx];
    const gst = x.st.gdpState(gdp_idx);
    const gw = layer.gdpWeightsOf(g);
    const ta = kernels.TreeGdpArgs{
        .rows = sc.rows,
        .slot = sc.tree_slot,
        .eps = x.c.norm_eps,
        .save_snap = 1,
        .accepted_node = -1,
        .h_num = x.c.gdp_heads,
        .decay_lower_bound = x.c.gdp_decay_lower_bound,
    };
    k.gdpTreeConv(e, sc.ref("qkvg"), sc.ref("tree_parents"), sc.ref("tree_t_qk"), sc.ref("tree_t_v"), sc.ref("tree_t_gb"), .{ .buf = g_arena.conv_tree }, gst, gw, ta);
    layer.sync(e);
    k.gdpTreeStep(e, sc.ref("tree_t_qk"), sc.ref("tree_t_v"), sc.ref("tree_t_gb"), sc.ref("qkvg"), sc.ref("tree_parents"), .{ .buf = g_arena.S }, .{ .buf = g_arena.S_tree }, sc.ref("gdp_u"), ta);
    layer.sync(e);
    k.gdpTreeOnorm(e, sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), ta);
}

/// Materialize a previously kept linear window before reading the committed tree state.
pub fn encodeLinearCommit(
    model: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const @import("state.zig").State,
    sc: *const @import("round.zig").Scratch,
    e: mtl.ComputeEncoder,
    slot: u32,
    kept: u32,
) void {
    sc.gseg.slice(kernels.GdpSeg, 1)[0] = .{
        .first = 0,
        .rows = 0,
        .kept = kept,
        .flags = kernels.seg_commit,
        .slot = slot,
    };
    const ga = kernels.GdpArgs{
        .log_rows = st.limits.log_rows,
        .eps = model.c.norm_eps,
        .h_num = model.c.gdp_heads,
        .decay_lower_bound = model.c.gdp_decay_lower_bound,
    };
    for (model.blocks) |*blk| {
        if (blk.mixer == .gdp) {
            k.gdpDec(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), 1, st.gdpState(blk.spec.gdp_idx), layer.gdpWeightsOf(&blk.mixer.gdp), ga);
        }
    }
}
