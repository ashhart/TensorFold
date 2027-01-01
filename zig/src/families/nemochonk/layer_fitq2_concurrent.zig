//! Concurrent Mixer || Routed Latent Shortcut MoE dispatch for exact FITQ 2.0 decode (rows <= 4).
const mtl = @import("metal");
const weights = @import("weights.zig");
const wf2 = @import("weights_fitq2.zig");
const kf = @import("kernels_fitq2.zig");
const kf_ex = @import("kernels_fitq2_exact.zig");
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");
const layer_fq2 = @import("layer_fitq2.zig");

const Ctx = layer.Ctx;
const Ref = kernels.Ref;
const sync = layer.sync;

fn holder(m: *const weights.Model) *const wf2.Holder {
    return @ptrCast(@alignCast(m.fitq2.?));
}

fn finishWoAndMoeTail(
    ex: *const kf_ex.ExactPipelines,
    x: Ctx,
    e: mtl.ComputeEncoder,
    fm: *const wf2.MoeFq2,
    mw: *const weights.Moe,
    wo: kf.DenseW,
    attn_conn: weights.WideConn,
    ffn_conn: weights.WideConn,
    ffn_norm: Ref,
    rows: u32,
    es: kf_ex.ExactScratch,
    es_m: kf_ex.ExactScratch,
) void {
    const c = x.c;
    const sc = x.sc;
    const H = c.hidden;
    const sl = layer_fq2.exact_slices;
    const pairs = rows * c.topk;
    const tid_ch = sc.ref("tids");
    const tw_ch = sc.ref("tw");
    const sh_ch = sc.ref("sh_act");
    const so_ch = sc.ref("s_out");
    const fo_ch = sc.ref("f_out");
    const sk_gu = kf_ex.ExactPipelines.pickMoeSplitK(fm.routed.inter, fm.routed.latent);
    const sk_dn = kf_ex.ExactPipelines.pickMoeSplitK(fm.routed.latent, fm.routed.inter);
    const a_d = kf_ex.ExactArgs{ .m = pairs, .n = fm.routed.latent, .k = fm.routed.inter, .code = 9, .slices = sl, .split_k = sk_dn, .dst_stride = fm.routed.latent, .col_off = 0, .top_k = c.topk, .num_experts = fm.routed.experts };
    const mk: usize = @max(@as(usize, c.hidden), @max(@as(usize, c.dense_inter), @max(@as(usize, c.moe_inter), @as(usize, c.dsaOutDim()))));
    const dn_x_fb = es_m.x_fb.at(4 * mk * 4);
    const dn_meta = es_m.meta.at(256);
    const dn_plist = es_m.peel_list.at(4 * 1024 * 8);
    const dn_pmeta = es_m.peel_meta.at(256);
    var es_dn = es_m;
    es_dn.x_fb = dn_x_fb;
    es_dn.xi = es_m.xi.at(73728);
    es_dn.meta = dn_meta;
    es_dn.peel_list = dn_plist;
    es_dn.peel_meta = dn_pmeta;
    const op_wo = kf_ex.DecOp{ .w = wo, .dst = sc.ref("m_out"), .y_stride = H, .es = es };

    // Wave A: wo GEMV || 560-TG moe GU reduce + rot128 + cr2 + dn_si -> tmp_gu
    ex.encodeMoeGuReduceCr2Inline(e, &fm.routed, tid_ch, pairs, c.topk, c.clamp_scale, sl, sk_gu, es_m, es_m.tmp_gu);
    ex.encodeDecGemv(e, op_wo, rows, sl);
    sync(e);

    // Wave B: wo inline reduce
    ex.encodeDecReduceInline(e, op_wo, rows, sl);
    sync(e);

    // Wave C/D: fused wide write + norm + rot128/limb encode, with tmp_gu rotated in the same dispatch.
    const wide_args = kernels.WideFastArgs{
        .D = H,
        .rows = rows,
        .eps = c.norm_eps,
        .flags = layer.wideAuxFlags(rows, false, false, x.has_aux, false),
        .ww = attn_conn.ww,
        .rt = attn_conn.rt,
        .f1 = ffn_conn.rd,
        .f2 = .{ 0, 0, 0 },
    };
    const fused = (H <= 7168 and H % 128 == 0 and fm.routed.inter <= 7168 and fm.routed.inter % 128 == 0);
    if (fused) {
        ex.encodeWideRotEncDec(e, sc.ref("streams"), sc.ref("m_out"), ffn_norm, sc.ref("x_ffn"), sc.ref("x_ffn_aux"), fm.shared_w1.sign_in, rows, H, sl, wide_args, es, es_m.tmp_gu, pairs, fm.routed.inter, es_dn);
        sync(e);
    } else {
        x.k.wideWriteReadFast(e, sc.ref("streams"), sc.ref("m_out"), null, ffn_norm, sc.ref("x_ffn"), null, null, sc.ref("x_ffn_aux"), null, wide_args);
        sync(e);
        ex.encodeRotEncDec(e, sc.ref("x_ffn"), fm.shared_w1.sign_in, rows, H, H, 0.0, sl, es);
        ex.encodeRotEncDec(e, es_m.tmp_gu, null, pairs, fm.routed.inter, fm.routed.inter, 0.0, sl, es_dn);
        sync(e);
    }

    // Wave E: shared_w1 GEMV (es) || moe DN GEMV (es_dn)
    const op_s1 = kf_ex.DecOp{ .w = fm.shared_w1, .dst = sh_ch, .y_stride = c.moe_inter, .es = es };
    ex.encodeDecGemv(e, op_s1, rows, sl);
    ex.encodeMoeDecGemv(e, &fm.routed, fm.routed.dn_descs, tid_ch, sc.ref("xp_out"), a_d, es_dn);
    sync(e);

    // Wave F: shared_w1 inline reduce || moe DN inline reduce
    ex.encodeDecReduceInline(e, op_s1, rows, sl);
    ex.encodeMoeDecReduceInline(e, &fm.routed, fm.routed.dn_descs, tid_ch, sc.ref("xp_out"), a_d, es_dn, dn_meta, dn_x_fb, dn_plist, dn_pmeta);
    sync(e);

    // Wave G: 512-thr rot128_enc(sh_act, cr2 -> es) || 512-thr combine_norm_enc(xp_out -> es_m)
    ex.encodeRotEncDec(e, sh_ch, fm.shared_w2.sign_in, rows, c.moe_inter, c.moe_inter, c.clamp_scale, sl, es);
    ex.encodeCombineNormEncDec(e, sc.ref("xp_out"), tw_ch, mw.expert_norm, fm.up_proj.sign_in, rows, c.latent, c.topk, c.norm_eps, sl, es_m);
    sync(e);

    // Wave H: shared_w2 GEMV (es) || up_proj GEMV (es_m)
    const op_s2 = kf_ex.DecOp{ .w = fm.shared_w2, .dst = so_ch, .y_stride = H, .es = es };
    const op_up = kf_ex.DecOp{ .w = fm.up_proj, .dst = fo_ch, .y_stride = H, .es = es_m };
    ex.encodeDecGemv(e, op_s2, rows, sl);
    ex.encodeDecGemv(e, op_up, rows, sl);
    sync(e);

    // Wave I: shared_w2 inline reduce || up_proj inline reduce
    ex.encodeDecReduceInline(e, op_s2, rows, sl);
    ex.encodeDecReduceInline(e, op_up, rows, sl);
}

pub fn runGdpMoeConcurrent(
    m: *const weights.Model,
    x: Ctx,
    e: mtl.ComputeEncoder,
    gdp_idx: u32,
    g: *const weights.Gdp,
    attn_conn: weights.WideConn,
    ffn_conn: weights.WideConn,
    ffn_norm: Ref,
    moe_idx: u32,
    mw: *const weights.Moe,
    rows: u32,
) void {
    const h = holder(m);
    const ex = &h.exact;
    const gw = &h.gdps[gdp_idx];
    const fm = &h.moes[moe_idx];
    const c = x.c;
    const sc = x.sc;
    const H = c.hidden;
    const sl = layer_fq2.exact_slices;
    const es = layer_fq2.exactScratch(x);
    const es_m = layer_fq2.auxScratch(x);
    const qkvg_stride = c.gdpQkvgDbDim();
    const q_off: u32 = 0;
    const k_off: u32 = c.gdpQDim();
    const v_off: u32 = k_off + c.gdpKDim();
    const g_off: u32 = v_off + c.gdpVDim();
    const d_off: u32 = c.gdpQkvgDim();
    const b_off: u32 = d_off + c.gdp_heads;

    // Wave 1: BF16 db/beta/gate || rot128_enc(x_mixer -> es) || rot128_enc(x_shortcut -> es_m)
    ex.bf16DenseExact(e, sc.ref("x_mixer"), g.db_bf16.?.w, sc.ref("qkvg"), d_off, false, rows, H, c.gdp_heads, H, qkvg_stride);
    ex.bf16DenseExact(e, sc.ref("x_mixer"), g.wo.w, sc.ref("qkvg"), b_off, false, rows, H, c.gdp_heads * c.gdp_householder, H, qkvg_stride);
    ex.bf16DenseExact(e, sc.ref("x_shortcut"), mw.gate.w, sc.ref("rlogits"), 0, true, rows, H, c.experts, H, c.experts);
    ex.encodeRotEncDec(e, sc.ref("x_mixer"), gw.wq.sign_in, rows, H, H, 0.0, sl, es);
    ex.encodeRotEncDec(e, sc.ref("x_shortcut"), fm.down_proj.sign_in, rows, H, H, 0.0, sl, es_m);
    sync(e);

    // Wave 2: routeTopk || ALL 5 GEMVs (wq, wk, wv, wo_gate on es + down_proj on es_m)
    const p0: usize = 0;
    const p1: usize = p0 + kf_ex.ExactPipelines.decPartialBytes(rows, gw.wq);
    const p2: usize = p1 + kf_ex.ExactPipelines.decPartialBytes(rows, gw.wk);
    const p3: usize = p2 + kf_ex.ExactPipelines.decPartialBytes(rows, gw.wv);
    const ops = [5]kf_ex.DecOp{
        .{ .w = gw.wq, .dst = sc.ref("qkvg"), .y_stride = qkvg_stride, .col_off = q_off, .es = es, .p_off = p0 },
        .{ .w = gw.wk, .dst = sc.ref("qkvg"), .y_stride = qkvg_stride, .col_off = k_off, .es = es, .p_off = p1 },
        .{ .w = gw.wv, .dst = sc.ref("qkvg"), .y_stride = qkvg_stride, .col_off = v_off, .es = es, .p_off = p2 },
        .{ .w = gw.wo_gate, .dst = sc.ref("qkvg"), .y_stride = qkvg_stride, .col_off = g_off, .es = es, .p_off = p3 },
        .{ .w = fm.down_proj, .dst = sc.ref("lat_in"), .y_stride = c.latent, .es = es_m },
    };
    x.k.routeTopk(e, sc.ref("rlogits"), mw.router_biases, sc.ref("tids"), sc.ref("tw"), rows, .{
        .experts = c.experts,
        .topk = c.topk,
        .routed_scale = c.routed_scale,
        .bias_on_logits = @intFromBool(c.router_bias_on_logits),
    });
    for (ops) |op| ex.encodeDecGemv(e, op, rows, sl);
    sync(e);
    for (ops) |op| ex.encodeDecReduceInline(e, op, rows, sl);
    sync(e);

    // Wave 4: gdpDec || rot128_enc(lat_in -> es_m)
    if (sc.gdp_commit_nokept) {
        x.k.gdpDecFast(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, x.st.gdpState(gdp_idx), layer.gdpWeightsOf(g), layer.gdpDecArgs(c, x.st.limits.log_rows), false);
    } else {
        x.k.gdpDec(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, x.st.gdpState(gdp_idx), layer.gdpWeightsOf(g), layer.gdpDecArgs(c, x.st.limits.log_rows));
    }
    ex.encodeRotEncDec(e, sc.ref("lat_in"), fm.routed.shared_gu_sign_in, rows, c.latent, c.latent, 0.0, sl, es_m);
    sync(e);

    // Wave 5: rot128_enc(gdp_y -> es) || moe GU GEMV (es_m)
    const pairs = rows * c.topk;
    const a_g = kf_ex.ExactArgs{ .m = pairs, .n = fm.routed.inter, .k = fm.routed.latent, .code = 9, .slices = sl, .split_k = kf_ex.ExactPipelines.pickMoeSplitK(fm.routed.inter, fm.routed.latent), .dst_stride = fm.routed.inter, .col_off = 0, .top_k = c.topk, .num_experts = fm.routed.experts, .flags = 8 };
    ex.encodeRotEncDec(e, sc.ref("gdp_y"), gw.wo.sign_in, rows, c.gdpOutDim(), c.gdpOutDim(), 0.0, sl, es);
    ex.encodeMoeDecGemv(e, &fm.routed, fm.routed.gu_descs, sc.ref("tids"), es_m.tmp_gu, a_g, es_m);
    sync(e);

    finishWoAndMoeTail(ex, x, e, fm, mw, gw.wo, attn_conn, ffn_conn, ffn_norm, rows, es, es_m);
}

pub fn runDsaMoeConcurrent(
    m: *const weights.Model,
    x: Ctx,
    e: mtl.ComputeEncoder,
    dsa_idx: u32,
    d: *const weights.Dsa,
    kv_cache: mtl.Buffer,
    ix_cache: mtl.Buffer,
    mrows: Ref,
    max_pos: u32,
    use_sparse: bool,
    attn_conn: weights.WideConn,
    ffn_conn: weights.WideConn,
    ffn_norm: Ref,
    moe_idx: u32,
    mw: *const weights.Moe,
    rows: u32,
) void {
    const h = holder(m);
    const ex = &h.exact;
    const dw = &h.dsas[dsa_idx];
    const fm = &h.moes[moe_idx];
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const sl = layer_fq2.exact_slices;
    const es = layer_fq2.exactScratch(x);
    const es_m = layer_fq2.auxScratch(x);
    const has_ix = (d.indexer != null);
    const qkv_dim = c.dsaQkvDim();
    const stride = if (has_ix) c.dsaQkvIxDim() else qkv_dim;
    const active_len = max_pos + 1;
    const splits: u32 = if (active_len <= 64) 1 else if (active_len <= 256) 4 else 16;
    const sparse_active = use_sparse and active_len > c.dsa_topk;
    const dsa_args = kernels.DsaArgs{
        .rows = rows,
        .slot_keys = x.st.limits.max_ctx,
        .topk = c.dsa_topk,
        .use_sparse = @intFromBool(sparse_active),
        .splits = splits,
        .qkv_stride = stride,
        .has_ix = @intFromBool(has_ix),
        .n_heads = c.attn_heads,
        .ix_heads = c.ix_heads,
        .ix_w_scale = c.ixWeightScale(),
    };
    const q_off: u32 = 0;
    const k_off: u32 = c.dsaOutDim();
    const v_off: u32 = k_off + c.kv_heads * c.head_dim;

    // Wave 1: BF16 indexer projs + router gate || rot128_enc(x_mixer -> es) || rot128_enc(x_shortcut -> es_m)
    if (d.ix_wk_bf16) |ixw| {
        ex.bf16DenseExact(e, sc.ref("x_mixer"), ixw.w, sc.ref("dsa_qkv"), qkv_dim, false, rows, H, c.ix_dim, H, stride);
    }
    if (d.indexer) |*ix| if (sparse_active) {
        k.layerNorm(e, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.ix_norm_eps });
        ex.bf16DenseExact(e, sc.ref("x_mixer"), ix.weights_proj.w, sc.ref("ix_w"), 0, false, rows, H, c.ix_heads, H, c.ix_heads);
    };
    ex.bf16DenseExact(e, sc.ref("x_shortcut"), mw.gate.w, sc.ref("rlogits"), 0, true, rows, H, c.experts, H, c.experts);
    ex.encodeRotEncDec(e, sc.ref("x_mixer"), dw.wq.sign_in, rows, H, H, 0.0, sl, es);
    ex.encodeRotEncDec(e, sc.ref("x_shortcut"), fm.down_proj.sign_in, rows, H, H, 0.0, sl, es_m);
    sync(e);

    // Wave 2: routeTopk || ALL 4 GEMVs (Q, K, V on es + down_proj on es_m)
    const p0: usize = 0;
    const p1: usize = p0 + kf_ex.ExactPipelines.decPartialBytes(rows, dw.wq);
    const p2: usize = p1 + kf_ex.ExactPipelines.decPartialBytes(rows, dw.wk);
    const ops = [4]kf_ex.DecOp{
        .{ .w = dw.wq, .dst = sc.ref("dsa_qkv"), .y_stride = stride, .col_off = q_off, .es = es, .p_off = p0 },
        .{ .w = dw.wk, .dst = sc.ref("dsa_qkv"), .y_stride = stride, .col_off = k_off, .es = es, .p_off = p1 },
        .{ .w = dw.wv, .dst = sc.ref("dsa_qkv"), .y_stride = stride, .col_off = v_off, .es = es, .p_off = p2 },
        .{ .w = fm.down_proj, .dst = sc.ref("lat_in"), .y_stride = c.latent, .es = es_m },
    };
    k.routeTopk(e, sc.ref("rlogits"), mw.router_biases, sc.ref("tids"), sc.ref("tw"), rows, .{
        .experts = c.experts,
        .topk = c.topk,
        .routed_scale = c.routed_scale,
        .bias_on_logits = @intFromBool(c.router_bias_on_logits),
    });
    for (ops) |op| ex.encodeDecGemv(e, op, rows, sl);
    sync(e);
    for (ops) |op| ex.encodeDecReduceInline(e, op, rows, sl);
    sync(e);

    // Wave 4: dsaKvIxWrite || rot128_enc(lat_in -> es_m) || [rot128_enc(ix_qn -> es)]
    const ln_w = if (d.indexer) |*ix| ix.k_norm_w else sc.ref("dsa_qkv");
    const ln_b = if (d.indexer) |*ix| ix.k_norm_b else sc.ref("dsa_qkv");
    k.dsaKvIxWrite(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, ln_w, ln_b, .{ .buf = ix_cache }, mrows, dsa_args);
    ex.encodeRotEncDec(e, sc.ref("lat_in"), fm.routed.shared_gu_sign_in, rows, c.latent, c.latent, 0.0, sl, es_m);
    if (d.indexer != null and sparse_active) {
        ex.encodeRotEncDec(e, sc.ref("ix_qn"), dw.ix_wq_b.?.sign_in, rows, H, H, 0.0, sl, es);
    }
    sync(e);

    const pairs = rows * c.topk;
    const a_g = kf_ex.ExactArgs{ .m = pairs, .n = fm.routed.inter, .k = fm.routed.latent, .code = 9, .slices = sl, .split_k = kf_ex.ExactPipelines.pickMoeSplitK(fm.routed.inter, fm.routed.latent), .dst_stride = fm.routed.inter, .col_off = 0, .top_k = c.topk, .num_experts = fm.routed.experts, .flags = 8 };
    if (d.indexer != null and sparse_active) {
        const op_ix = kf_ex.DecOp{ .w = dw.ix_wq_b.?, .dst = sc.ref("ix_q"), .y_stride = c.ix_heads * c.ix_dim, .es = es };
        ex.encodeMoeDecGemv(e, &fm.routed, fm.routed.gu_descs, sc.ref("tids"), es_m.tmp_gu, a_g, es_m);
        ex.encodeDecGemv(e, op_ix, rows, sl);
        sync(e);
        ex.encodeDecReduceInline(e, op_ix, rows, sl);
        sync(e);
        const s_stride: u32 = (active_len + 15) & ~@as(u32, 15);
        var rb: u32 = 0;
        while (rb < rows) {
            const sub_r = sc.ixSubRows(s_stride, rows - rb);
            var sub_a = dsa_args;
            sub_a.rows = sub_r;
            sub_a.row_base = rb;
            sub_a.scores_stride = s_stride;
            k.dsaIxScores(e, sc.ref("ix_q"), sc.ref("ix_w"), .{ .buf = ix_cache }, mrows, sc.ref("ix_scores"), active_len, sc.nseg == 1, sub_a);
            sync(e);
            k.dsaIxTopk(e, sc.ref("ix_scores"), mrows, sc.ref("topk_idx"), active_len, sc.dsaTopkScratch(), sub_a);
            sync(e);
            rb += sub_r;
        }
    } else {
        ex.encodeMoeDecGemv(e, &fm.routed, fm.routed.gu_descs, sc.ref("tids"), es_m.tmp_gu, a_g, es_m);
    }
    if (splits == 1) {
        k.dsaMqaDirect(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, mrows, sc.ref("topk_idx"), sc.ref("dsa_y"), dsa_args);
    } else {
        k.dsaMqaAttend(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, mrows, sc.ref("topk_idx"), sc.ref("dsa_partial"), dsa_args);
        sync(e);
        k.dsaMqaMerge(e, sc.ref("dsa_partial"), sc.ref("dsa_y"), dsa_args);
    }
    sync(e);
    ex.encodeRotEncDec(e, sc.ref("dsa_y"), dw.wo.sign_in, rows, c.dsaOutDim(), c.dsaOutDim(), 0.0, sl, es);
    sync(e);
    finishWoAndMoeTail(ex, x, e, fm, mw, dw.wo, attn_conn, ffn_conn, ffn_norm, rows, es, es_m);
}
