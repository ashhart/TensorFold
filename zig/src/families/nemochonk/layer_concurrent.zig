//! Concurrent Mixer || Routed Latent Shortcut MoE block encoders for NemoChonk decode.
const mtl = @import("metal");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const round = @import("round.zig");
const layer = @import("layer.zig");
const tree = @import("layer_tree.zig");

const Ctx = layer.Ctx;
const Ref = kernels.Ref;

pub fn runGdpMoeConcurrent(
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
    if (sc.is_tree) {
        tree.runGdpMoeTreeConcurrent(x, e, gdp_idx, g, attn_conn, ffn_conn, ffn_norm, m, wide_args);
        return;
    }
    var stage: u8 = 0;

    // Wave 1: GDP qkvg(x_mixer) || MoE gateDown(x_shortcut)
    layer.encodeGdpProj(x, e, g);
    layer.encodeMoeGateDown(x, e, m, rows);
    layer.sync(e);

    // Wave 2+: GDP core overlapped with MoE routed stages (chunkwise NAX prefill, 1-dispatch decode, or fallback).
    if (sc.gdp_chunk_ok and !sc.force_seq_gdp and k.gdp_chunk_recur_nax != null) {
        const gst = x.st.gdpState(gdp_idx);
        const gw = layer.gdpWeightsOf(g);
        const ca = round.gdpChunkArgs(rows, sc.gdp_chunk_slot, c.norm_eps, c.gdp_heads, c.gdp_decay_lower_bound).args;

        e.setPipeline(k.gdp_chunk_qkv.?);
        layer.bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_chunk_scr") });
        e.setValue(gst, 2);
        e.setValue(gw, 3);
        e.setValue(ca, 4);
        e.dispatchGroups(mtl.Size.of(ca.h_num, ca.nc, 1), mtl.Size.of(128, 1, 1));
        layer.encodeMoeTopk(x, e, m, rows);
        layer.sync(e);

        e.setPipeline(k.gdp_chunk_wy.?);
        e.setBuffer(sc.gdp_chunk_scr, 0, 0);
        e.setValue(ca, 1);
        e.dispatchGroups(mtl.Size.of(ca.h_num, ca.nc, 1), mtl.Size.of(128, 1, 1));
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        if (stage == 1) {
            layer.stepRoutedStage(x, e, m, rows, &stage);
            layer.sync(e);
        }
        e.setPipeline(k.gdp_chunk_recur_nax.?);
        layer.bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_chunk_scr"), sc.ref("gdp_u") });
        e.setValue(gst, 3);
        e.setValue(ca, 4);
        e.dispatchGroups(mtl.Size.of(2, ca.h_num, 1), mtl.Size.of(128, 1, 1));
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        e.setPipeline(k.gdp_onorm);
        layer.bindRefs(e, .{ sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y") });
        e.setValue(ca.eps, 3);
        e.dispatchGroups(mtl.Size.of(ca.h_num, ca.rows, 1), mtl.Size.of(32, 1, 1));
        layer.sync(e);

        k.denseWv(e, sc.ref("gdp_y"), g.wo, sc.ref("m_out"), false, .{
            .K = c.gdpOutDim(),
            .N = H,
            .rows = rows,
            .x_stride = c.gdpOutDim(),
            .y_stride = H,
        }, sc.ref("lbf11_xp"));
        layer.sync(e);

        k.wideWriteReadFast(e, sc.ref("streams"), sc.ref("m_out"), null, ffn_norm, sc.ref("x_ffn"), null, null, sc.ref("x_ffn_aux"), null, .{ .D = H, .rows = rows, .eps = c.norm_eps, .flags = layer.wideAuxFlags(rows, false, false, x.has_aux, false), .ww = attn_conn.ww, .rt = attn_conn.rt, .f1 = ffn_conn.rd, .f2 = .{ 0, 0, 0 } });
        layer.sync(e);

        layer.encodeMoeSharedW1(x, e, m, rows);
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        layer.encodeMoeSharedW2(x, e, m, rows);
        layer.stepRoutedStage(x, e, m, rows, &stage);
    } else if (rows <= 16) {
        const use_dec8 = (sc.gdp_commit_nokept and sc.nseg == 1 and g.wo.lbf11 != null and c.gdp_heads == 24 and c.gdp_decay_lower_bound == -12.0);
        const wv_y = (sc.gdp_commit_nokept and rows >= 6 and rows <= 16 and g.wo.lbf11 != null and c.gdp_heads == 24 and c.gdp_decay_lower_bound == -12.0);
        if (use_dec8) {
            k.gdpDec8Wv(e, sc.ref("qkvg"), sc.ref("gdp_u"), sc.ref("gdp_head_ss"), sc.ref("gseg"), x.st.gdpState(gdp_idx), layer.gdpWeightsOf(g), .{
                .log_rows = 0,
                .eps = c.norm_eps,
            });
            layer.encodeMoeTopk(x, e, m, rows);
            layer.sync(e);
            if (rows <= 2) {
                k.gwoOnormWv(e, sc.ref("gdp_u"), sc.ref("gdp_head_ss"), g.o_norm, g.wo, sc.ref("m_out"), rows, c.gdpOutDim(), H, c.norm_eps);
                layer.stepRoutedStage(x, e, m, rows, &stage);
                layer.sync(e);
            } else {
                k.gdpOnorm2d(e, sc.ref("gdp_u"), sc.ref("gdp_head_ss"), g.o_norm, sc.ref("gdp_y"), rows, c.norm_eps, wv_y);
                layer.sync(e);
                k.denseEx(e, sc.ref("gdp_y"), sc.ref("gdp_y"), if (wv_y) .wv else .bf16, g.wo, sc.ref("m_out"), false, false, .{
                    .K = c.gdpOutDim(),
                    .N = H,
                    .rows = rows,
                    .x_stride = c.gdpOutDim(),
                    .y_stride = H,
                }, sc.ref("lbf11_xp"));
                layer.stepRoutedStage(x, e, m, rows, &stage);
                layer.sync(e);
            }
        } else {
            if (sc.gdp_commit_nokept) {
                k.gdpDecFast(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, x.st.gdpState(gdp_idx), layer.gdpWeightsOf(g), .{
                    .log_rows = x.st.limits.log_rows,
                    .eps = c.norm_eps,
                    .h_num = c.gdp_heads,
                    .decay_lower_bound = c.gdp_decay_lower_bound,
                }, wv_y);
            } else {
                k.gdpDec(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, x.st.gdpState(gdp_idx), layer.gdpWeightsOf(g), .{
                    .log_rows = x.st.limits.log_rows,
                    .eps = c.norm_eps,
                    .h_num = c.gdp_heads,
                    .decay_lower_bound = c.gdp_decay_lower_bound,
                });
            }
            layer.encodeMoeTopk(x, e, m, rows);
            layer.sync(e);

            k.denseEx(e, sc.ref("gdp_y"), sc.ref("gdp_y"), if (wv_y) .wv else .bf16, g.wo, sc.ref("m_out"), false, false, .{
                .K = c.gdpOutDim(),
                .N = H,
                .rows = rows,
                .x_stride = c.gdpOutDim(),
                .y_stride = H,
            }, sc.ref("lbf11_xp"));
            layer.stepRoutedStage(x, e, m, rows, &stage);
            layer.sync(e);
        }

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

        layer.encodeMoeSharedW1(x, e, m, rows);
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        layer.encodeMoeSharedW2(x, e, m, rows);
        layer.stepRoutedStage(x, e, m, rows, &stage);
    } else {
        const gst = x.st.gdpState(gdp_idx);
        const gw = layer.gdpWeightsOf(g);
        const ga = kernels.GdpArgs{ .log_rows = x.st.limits.log_rows, .eps = c.norm_eps, .h_num = c.gdp_heads, .decay_lower_bound = c.gdp_decay_lower_bound };

        e.setPipeline(k.gdp_conv);
        layer.bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_gb"), sc.ref("gseg") });
        e.setValue(gst, 3);
        e.setValue(gw, 4);
        e.setValue(ga, 5);
        e.dispatchGroups(mtl.Size.of(ga.h_num, sc.nseg, 1), mtl.Size.of(256, 1, 1));
        layer.encodeMoeTopk(x, e, m, rows);
        layer.sync(e);

        e.setPipeline(k.gdp_state);
        layer.bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_gb"), sc.ref("gdp_u"), sc.ref("gseg") });
        e.setValue(gst, 4);
        e.setValue(ga, 5);
        e.dispatchGroups(mtl.Size.of(ga.h_num * 4, sc.nseg, 1), mtl.Size.of(128, 1, 1));
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        e.setPipeline(k.gdp_onorm);
        layer.bindRefs(e, .{ sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y") });
        e.setValue(ga.eps, 3);
        e.dispatchGroups(mtl.Size.of(ga.h_num, rows, 1), mtl.Size.of(32, 1, 1));
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        k.denseWv(e, sc.ref("gdp_y"), g.wo, sc.ref("m_out"), false, .{
            .K = c.gdpOutDim(),
            .N = H,
            .rows = rows,
            .x_stride = c.gdpOutDim(),
            .y_stride = H,
        }, sc.ref("lbf11_xp"));
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        k.wideWriteRead(e, sc.ref("streams"), sc.ref("m_out"), null, attn_conn.write_logit, attn_conn.ret_logit, ffn_conn.read_logit, ffn_norm, sc.ref("x_ffn"), null, null, null, wide_args);
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        layer.encodeMoeSharedW1(x, e, m, rows);
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);

        layer.encodeMoeSharedW2(x, e, m, rows);
        layer.stepRoutedStage(x, e, m, rows, &stage);
    }

    while (stage < 6) {
        layer.sync(e);
        layer.stepRoutedStage(x, e, m, rows, &stage);
    }
}

/// Optional residual bridge between DSA (`m_out`) and shared FFN (`x_ffn`): target blocks use `wideWriteRead`.
pub const FfnBridge = union(enum) {
    wide: struct { attn_conn: weights.WideConn, ffn_conn: weights.WideConn, ffn_norm: Ref },
    mtp: struct { ffn_norm: Ref },
};

/// Concurrent DSA + FFN Bridge + Latent Shortcut MoE (used for target DSA+MoE blocks AND MTP layer!). Overlaps
pub fn runDsaMoeConcurrent(
    x: Ctx,
    e: mtl.ComputeEncoder,
    d: *const weights.Dsa,
    kv_cache: mtl.Buffer,
    ix_cache: mtl.Buffer,
    mrows: Ref,
    rows: u32,
    max_pos: u32,
    use_sparse: bool,
    bridge: FfnBridge,
    m: *const weights.Moe,
    wide_args: kernels.WideArgs,
) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const has_ix = (d.indexer != null);
    const qkv_dim = c.dsaQkvDim();
    const stride = if (has_ix) c.dsaQkvIxDim() else qkv_dim;
    const q_dim = c.dsaOutDim();
    const active_len = max_pos + 1;
    const splits: u32 = if (rows >= 64 or active_len <= 64) 1 else if (active_len <= 256) 4 else 16;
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
    var stage: u8 = 0;

    // Wave 1: DSA qkv (+ indexer norms/weights if sparse) || MoE gateDown(x_shortcut)
    layer.encodeDsaProj(x, e, d, rows, stride);
    if (d.indexer) |*ix| if (sparse_active) {
        k.layerNorm(e, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{
            .D = H,
            .x_stride = H,
            .y_stride = H,
            .eps = c.ix_norm_eps,
        });
        k.denseWv(e, sc.ref("x_mixer"), ix.weights_proj, sc.ref("ix_w"), false, .{
            .K = H,
            .N = c.ix_heads,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads,
        }, null);
    };
    layer.encodeMoeGateDown(x, e, m, rows);
    layer.sync(e);

    // Wave 2: DSA kv_ix_write (+ ix_wq_b if sparse) || MoE routeTopk [1 TG - FREE!]
    const ln_w = if (d.indexer) |*ix| ix.k_norm_w else sc.ref("dsa_qkv");
    const ln_b = if (d.indexer) |*ix| ix.k_norm_b else sc.ref("dsa_qkv");
    k.dsaKvIxWrite(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, ln_w, ln_b, .{ .buf = ix_cache }, mrows, dsa_args);
    if (d.indexer) |*ix| if (sparse_active) {
        k.denseWv(e, sc.ref("ix_qn"), ix.wq_b, sc.ref("ix_q"), false, .{
            .K = H,
            .N = c.ix_heads * c.ix_dim,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads * c.ix_dim,
        }, null);
    };
    layer.encodeMoeTopk(x, e, m, rows);
    layer.sync(e);

    // Optional sparse indexer scores/topk waves overlapped with routed MoE stages!
    if (d.indexer != null and sparse_active) {
        const s_stride: u32 = (active_len + 15) & ~@as(u32, 15);
        var rb: u32 = 0;
        while (rb < rows) {
            const sub_r = sc.ixSubRows(s_stride, rows - rb);
            var sub_a = dsa_args;
            sub_a.rows = sub_r;
            sub_a.row_base = rb;
            sub_a.scores_stride = s_stride;
            layer.encodeDsaIxScores(x, e, ix_cache, mrows, active_len, s_stride, sub_a);
            layer.stepRoutedStage(x, e, m, rows, &stage);
            layer.sync(e);
            layer.stepRoutedStage(x, e, m, rows, &stage);
            layer.encodeDsaIxTopk(x, e, mrows, active_len, sub_a);
            layer.sync(e);
            rb += sub_r;
        }
    }

    // Prefill (rows >= 16, splits=1): advance tiny plan+gather so MQA||xp_w1, wo||xp_w2, bridge||combine, sh_w1||up!
    if (rows >= 16 and splits == 1 and stage == 0) {
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);
        if (stage == 1) {
            layer.stepRoutedStage(x, e, m, rows, &stage);
            layer.sync(e);
        }
    }

    // DSA MQA attention overlapped with routed MoE!
    if (splits == 1) {
        k.dsaMqaDirect(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, mrows, sc.ref("topk_idx"), sc.ref("dsa_y"), dsa_args);
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);
    } else {
        k.dsaMqaAttend(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, mrows, sc.ref("topk_idx"), sc.ref("dsa_partial"), dsa_args);
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);
        k.dsaMqaMerge(e, sc.ref("dsa_partial"), sc.ref("dsa_y"), dsa_args);
        layer.stepRoutedStage(x, e, m, rows, &stage);
        layer.sync(e);
    }

    // DSA wo(dsa_y -> m_out) || next routed MoE stage (xp_w2_nax on prefill!)
    k.denseWv(e, sc.ref("dsa_y"), d.wo, sc.ref("m_out"), false, .{
        .K = q_dim,
        .N = H,
        .rows = rows,
        .x_stride = q_dim,
        .y_stride = H,
    }, sc.ref("lbf11_xp"));
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Bridge (m_out -> x_ffn) || next routed MoE stage (combine_norm on prefill!)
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

    // Shared expert w1 || next routed MoE stage
    layer.encodeMoeSharedW1(x, e, m, rows);
    layer.stepRoutedStage(x, e, m, rows, &stage);
    layer.sync(e);

    // Shared expert w2 || next routed MoE stage
    layer.encodeMoeSharedW2(x, e, m, rows);
    layer.stepRoutedStage(x, e, m, rows, &stage);

    while (stage < 6) {
        layer.sync(e);
        layer.stepRoutedStage(x, e, m, rows, &stage);
    }
}
