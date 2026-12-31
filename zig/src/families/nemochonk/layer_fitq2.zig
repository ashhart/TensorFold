//! Unified exact-rounded FITQ 2.0 forward dispatch for NemoChonk (M=1..4 decode + Metal 4 NAX prefill).
const mtl = @import("metal");
const weights = @import("weights.zig");
const wf2 = @import("weights_fitq2.zig");
const kf = @import("kernels_fitq2.zig");
const kf_ex = @import("kernels_fitq2_exact.zig");
const kf16 = @import("kernels_fitq2_fp16_dense.zig");
const kf16m = @import("kernels_fitq2_fp16_moe.zig");
const kernels_abi = @import("kernels_abi.zig");
const layer = @import("layer.zig");

const Ctx = layer.Ctx;
const Ref = @import("kernels.zig").Ref;
const sync = layer.sync;

pub var exact_slices: u32 = 5;
pub var fb_print: bool = false;

fn holder(m: *const weights.Model) *const wf2.Holder {
    return @ptrCast(@alignCast(m.fitq2.?));
}

fn denseMaybe(h: *const wf2.Holder, e: mtl.ComputeEncoder, ex: *const kf_ex.ExactPipelines, src: Ref, w: kf.DenseW, dst: Ref, rows: u32, src_stride: u32, y_stride: u32, col_off: u32, out_f32: bool, clamp_scale: f32, slices: u32, es: kf_ex.ExactScratch) void {
    kf16.denseOrFallback(ex, &h.fp16, e, src, w, dst, rows, src_stride, y_stride, col_off, out_f32, clamp_scale, slices, es);
}

pub fn scratchRefs(x: Ctx) kf.ScratchRefs {
    return .{
        .x_f32 = x.sc.ref("fq2_x_f32"),
        .x_rot = x.sc.ref("fq2_x_rot"),
        .partial = x.sc.ref("fq2_partial"),
        .tmp_y = x.sc.ref("fq2_tmp_y"),
        .moe_act_rot = x.sc.ref("fq2_moe_act_rot"),
        .dummy_y = x.sc.ref("fq2_dummy"),
    };
}

pub fn exactScratch(x: Ctx) kf_ex.ExactScratch {
    return .{
        .x_fb = x.sc.ref("fq2e_x_fb"),
        .xs = x.sc.ref("fq2e_xs"),
        .xi = x.sc.ref("fq2e_xi"),
        .xlo = x.sc.ref("fq2e_xlo"),
        .xmid = x.sc.ref("fq2e_xmid"),
        .xhi = x.sc.ref("fq2e_xhi"),
        .meta = x.sc.ref("fq2e_meta"),
        .partial = x.sc.ref("fq2e_partial"),
        .tmp_gu = x.sc.ref("fq2e_tmp_gu"),
        .boff = x.sc.ref("fq2e_boff"),
        .bcnt = x.sc.ref("fq2e_bcnt"),
        .rids = x.sc.ref("fq2e_rids"),
        .cur = x.sc.ref("fq2e_cur"),
        .y_raw = x.sc.ref("fq2e_y_raw"),
        .y_i64 = x.sc.ref("fq2e_y_i64"),
        .peel_list = x.sc.ref("fq2e_peel_list"),
        .peel_rows = x.sc.ref("fq2e_peel_rows"),
        .peel_meta = x.sc.ref("fq2e_peel_meta"),
        .ind = x.sc.ref("fq2e_ind"),
        .dummy = x.sc.ref("fq2_dummy"),
    };
}

pub fn wideWriteReadFastDec(
    m: *const weights.Model,
    e: mtl.ComputeEncoder,
    streams: Ref,
    update: Ref,
    extra: ?Ref,
    norm_w1: Ref,
    out1: Ref,
    norm_w2: ?Ref,
    out2: ?Ref,
    out1_aux: ?Ref,
    out2_aux: ?Ref,
    args: kernels_abi.WideFastArgs,
) void {
    const h = holder(m);
    h.exact.encodeWideWriteReadFastDec(e, streams, update, extra orelse update, norm_w1, out1, norm_w2 orelse norm_w1, out2 orelse out1, out1_aux orelse out1, out2_aux orelse out1, args);
}

pub fn auxScratch(x: Ctx) kf_ex.ExactScratch {
    const c = x.c;
    const dp: usize = 4 * c.topk;
    const mk: usize = @max(@as(usize, c.hidden), @max(@as(usize, c.dense_inter), @max(@as(usize, c.moe_inter), @as(usize, c.dsaOutDim()))));
    const mn: usize = @max(@as(usize, c.hidden), @max(@as(usize, c.moe_inter), @as(usize, c.latent)));
    const base = x.sc.ref("fq2e_aux");
    var off: usize = 0;
    const take = struct {
        fn next(b: Ref, o: *usize, n: usize) Ref {
            const cur = b.at(o.*);
            o.* += (n + 255) & ~@as(usize, 255);
            return cur;
        }
    }.next;
    return .{
        .x_fb = take(base, &off, (dp + 4) * mk * 4),
        .xs = take(base, &off, 256),
        .xi = take(base, &off, dp * mk * 4),
        .xlo = take(base, &off, dp * mk * 2),
        .xmid = take(base, &off, dp * mk * 2),
        .xhi = take(base, &off, dp * mk * 2),
        .meta = take(base, &off, 256 + dp * 24),
        .partial = take(base, &off, dp * 8 * mn * 8),
        .tmp_gu = take(base, &off, dp * mn * 2),
        .boff = take(base, &off, 256),
        .bcnt = take(base, &off, 256),
        .rids = take(base, &off, 256),
        .cur = take(base, &off, 256),
        .y_raw = take(base, &off, dp * mn * 4),
        .y_i64 = take(base, &off, dp * mn * 8),
        .peel_list = take(base, &off, (dp + 4) * 1024 * 8),
        .peel_rows = take(base, &off, dp * 4),
        .peel_meta = take(base, &off, 256 + dp * 8),
        .ind = take(base, &off, 256),
        .dummy = take(base, &off, 256),
    };
}

pub fn runGdp(m: *const weights.Model, x: Ctx, e: mtl.ComputeEncoder, gdp_idx: u32, g: *const weights.Gdp) void {
    const h = holder(m);
    const ex = &h.exact;
    const gw = &h.gdps[gdp_idx];
    const c = x.c;
    const sc = x.sc;
    const H = c.hidden;
    const rows = sc.rows;
    const es = exactScratch(x);
    const qkvg_stride = c.gdpQkvgDbDim();
    const q_off: u32 = 0;
    const k_off: u32 = c.gdpQDim();
    const v_off: u32 = k_off + c.gdpKDim();
    const g_off: u32 = v_off + c.gdpVDim();
    const d_off: u32 = c.gdpQkvgDim();
    const b_off: u32 = d_off + c.gdp_heads;
    const sl = exact_slices;

    ex.bf16DenseExact(e, sc.ref("x_mixer"), g.db_bf16.?.w, sc.ref("qkvg"), d_off, false, rows, H, c.gdp_heads, H, qkvg_stride);
    ex.bf16DenseExact(e, sc.ref("x_mixer"), g.wo.w, sc.ref("qkvg"), b_off, false, rows, H, c.gdp_heads * c.gdp_householder, H, qkvg_stride);

    var r0: u32 = 0;
    while (r0 < rows) {
        const ch = @min(kf_ex.chunk_cap, rows - r0);
        const x_ch = sc.ref("x_mixer").at(@as(usize, r0) * H * 2);
        const y_ch = sc.ref("qkvg").at(@as(usize, r0) * qkvg_stride * 2);
        if (kf16.canDense(&h.fp16, gw.wq, ch, es) and kf16.canDense(&h.fp16, gw.wk, ch, es) and
            kf16.canDense(&h.fp16, gw.wv, ch, es) and kf16.canDense(&h.fp16, gw.wo_gate, ch, es))
        {
            const px = kf16.prepX(&h.fp16, e, x_ch, ch, H, H, false, 0.0, es);
            const ops = [_]kf16.WaveOp{
                .{ .w = gw.wq, .dst = y_ch, .y_stride = qkvg_stride, .col_off = q_off, .out_f32 = false },
                .{ .w = gw.wk, .dst = y_ch, .y_stride = qkvg_stride, .col_off = k_off, .out_f32 = false },
                .{ .w = gw.wv, .dst = y_ch, .y_stride = qkvg_stride, .col_off = v_off, .out_f32 = false },
                .{ .w = gw.wo_gate, .dst = y_ch, .y_stride = qkvg_stride, .col_off = g_off, .out_f32 = false },
            };
            if (kf16.denseWave(&h.fp16, e, px, &ops, ch, es)) {
                r0 += ch;
                continue;
            }
            _ = kf16.densePrepared(&h.fp16, e, px, gw.wq, y_ch, ch, qkvg_stride, q_off, false, es);
            _ = kf16.densePrepared(&h.fp16, e, px, gw.wk, y_ch, ch, qkvg_stride, k_off, false, es);
            _ = kf16.densePrepared(&h.fp16, e, px, gw.wv, y_ch, ch, qkvg_stride, v_off, false, es);
            _ = kf16.densePrepared(&h.fp16, e, px, gw.wo_gate, y_ch, ch, qkvg_stride, g_off, false, es);
            r0 += ch;
            continue;
        }
        const for_dec = (ch <= kf_ex.max_decode_rows) or (ex.nax_fq5_s4 == null);
        ex.prepDense(e, x_ch, gw.wq.sign_in, ch, H, H, 0.0, sl, for_dec, es);
        if (for_dec) {
            const p0: usize = 0;
            const p1: usize = p0 + kf_ex.ExactPipelines.decPartialBytes(ch, gw.wq);
            const p2: usize = p1 + kf_ex.ExactPipelines.decPartialBytes(ch, gw.wk);
            const p3: usize = p2 + kf_ex.ExactPipelines.decPartialBytes(ch, gw.wv);
            const ops = [4]kf_ex.DecOp{
                .{ .w = gw.wq, .dst = y_ch, .y_stride = qkvg_stride, .col_off = q_off, .es = es, .p_off = p0 },
                .{ .w = gw.wk, .dst = y_ch, .y_stride = qkvg_stride, .col_off = k_off, .es = es, .p_off = p1 },
                .{ .w = gw.wv, .dst = y_ch, .y_stride = qkvg_stride, .col_off = v_off, .es = es, .p_off = p2 },
                .{ .w = gw.wo_gate, .dst = y_ch, .y_stride = qkvg_stride, .col_off = g_off, .es = es, .p_off = p3 },
            };
            for (ops) |op| ex.encodeDecGemv(e, op, ch, sl);
            sync(e);
            for (ops) |op| ex.encodeDecReduceInline(e, op, ch, sl);
            sync(e);
        } else {
            ex.denseEncoded(e, gw.wq, y_ch, ch, qkvg_stride, q_off, false, sl, es);
            ex.denseEncoded(e, gw.wk, y_ch, ch, qkvg_stride, k_off, false, sl, es);
            ex.denseEncoded(e, gw.wv, y_ch, ch, qkvg_stride, v_off, false, sl, es);
            ex.denseEncoded(e, gw.wo_gate, y_ch, ch, qkvg_stride, g_off, false, sl, es);
        }
        r0 += ch;
    }

    if (sc.gdp_chunk_ok and !sc.force_seq_gdp and x.k.gdp_chunk_recur_nax != null) {
        layer.encodeGdpChunkSync(x, e, gdp_idx, g);
    } else if (sc.gdp_commit_nokept) {
        x.k.gdpDecFast(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, x.st.gdpState(gdp_idx), layer.gdpWeightsOf(g), layer.gdpDecArgs(c, x.st.limits.log_rows), false);
    } else if (rows <= 16) {
        x.k.gdpDec(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, x.st.gdpState(gdp_idx), layer.gdpWeightsOf(g), layer.gdpDecArgs(c, x.st.limits.log_rows));
    } else {
        layer.encodeGdpRoundSync(x, e, gdp_idx, g);
    }
    sync(e);
    denseMaybe(h, e, ex, sc.ref("gdp_y"), gw.wo, sc.ref("m_out"), rows, c.gdpOutDim(), H, 0, false, 0.0, sl, es);
}

pub fn runDsa(
    m: *const weights.Model,
    x: Ctx,
    e: mtl.ComputeEncoder,
    dsa_idx: u32,
    d: *const weights.Dsa,
    kv_cache: mtl.Buffer,
    ix_cache: mtl.Buffer,
    mrows: Ref,
    rows: u32,
    max_pos: u32,
    use_sparse: bool,
) void {
    const h = holder(m);
    const ex = &h.exact;
    const dw = &h.dsas[dsa_idx];
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const es = exactScratch(x);
    const sl = exact_slices;
    const has_ix = (d.indexer != null);
    const qkv_dim = c.dsaQkvDim();
    const stride = if (has_ix) c.dsaQkvIxDim() else qkv_dim;
    const active_len = max_pos + 1;
    const splits: u32 = if (rows >= 64 or active_len <= 64) 1 else if (active_len <= 256) 4 else 16;
    const sparse_active = use_sparse and active_len > c.dsa_topk;
    const dsa_args = @import("kernels.zig").DsaArgs{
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

    if (d.ix_wk_bf16) |ixw| {
        ex.bf16DenseExact(e, sc.ref("x_mixer"), ixw.w, sc.ref("dsa_qkv"), qkv_dim, false, rows, H, c.ix_dim, H, stride);
    }
    if (d.indexer) |*ix| if (sparse_active) {
        k.layerNorm(e, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{
            .D = H,
            .x_stride = H,
            .y_stride = H,
            .eps = c.ix_norm_eps,
        });
        ex.bf16DenseExact(e, sc.ref("x_mixer"), ix.weights_proj.w, sc.ref("ix_w"), 0, false, rows, H, c.ix_heads, H, c.ix_heads);
    };

    var r0: u32 = 0;
    while (r0 < rows) {
        const ch = @min(kf_ex.chunk_cap, rows - r0);
        const x_ch = sc.ref("x_mixer").at(@as(usize, r0) * H * 2);
        const y_ch = sc.ref("dsa_qkv").at(@as(usize, r0) * stride * 2);
        if (kf16.canDense(&h.fp16, dw.wq, ch, es) and kf16.canDense(&h.fp16, dw.wk, ch, es) and kf16.canDense(&h.fp16, dw.wv, ch, es)) {
            const px = kf16.prepX(&h.fp16, e, x_ch, ch, H, H, false, 0.0, es);
            const ops = [_]kf16.WaveOp{
                .{ .w = dw.wq, .dst = y_ch, .y_stride = stride, .col_off = q_off, .out_f32 = false },
                .{ .w = dw.wk, .dst = y_ch, .y_stride = stride, .col_off = k_off, .out_f32 = false },
                .{ .w = dw.wv, .dst = y_ch, .y_stride = stride, .col_off = v_off, .out_f32 = false },
            };
            if (kf16.denseWave(&h.fp16, e, px, &ops, ch, es)) {
                r0 += ch;
                continue;
            }
            _ = kf16.densePrepared(&h.fp16, e, px, dw.wq, y_ch, ch, stride, q_off, false, es);
            _ = kf16.densePrepared(&h.fp16, e, px, dw.wk, y_ch, ch, stride, k_off, false, es);
            _ = kf16.densePrepared(&h.fp16, e, px, dw.wv, y_ch, ch, stride, v_off, false, es);
            r0 += ch;
            continue;
        }
        const for_dec = (ch <= kf_ex.max_decode_rows) or (ex.nax_fq5_s4 == null);
        ex.prepDense(e, x_ch, dw.wq.sign_in, ch, H, H, 0.0, sl, for_dec, es);
        if (for_dec) {
            const p0: usize = 0;
            const p1: usize = p0 + kf_ex.ExactPipelines.decPartialBytes(ch, dw.wq);
            const p2: usize = p1 + kf_ex.ExactPipelines.decPartialBytes(ch, dw.wk);
            const ops = [3]kf_ex.DecOp{
                .{ .w = dw.wq, .dst = y_ch, .y_stride = stride, .col_off = q_off, .es = es, .p_off = p0 },
                .{ .w = dw.wk, .dst = y_ch, .y_stride = stride, .col_off = k_off, .es = es, .p_off = p1 },
                .{ .w = dw.wv, .dst = y_ch, .y_stride = stride, .col_off = v_off, .es = es, .p_off = p2 },
            };
            for (ops) |op| ex.encodeDecGemv(e, op, ch, sl);
            sync(e);
            for (ops) |op| ex.encodeDecReduceInline(e, op, ch, sl);
            sync(e);
        } else {
            ex.denseEncoded(e, dw.wq, y_ch, ch, stride, q_off, false, sl, es);
            ex.denseEncoded(e, dw.wk, y_ch, ch, stride, k_off, false, sl, es);
            ex.denseEncoded(e, dw.wv, y_ch, ch, stride, v_off, false, sl, es);
        }
        r0 += ch;
    }

    const ln_w = if (d.indexer) |*ix| ix.k_norm_w else sc.ref("dsa_qkv");
    const ln_b = if (d.indexer) |*ix| ix.k_norm_b else sc.ref("dsa_qkv");
    k.dsaKvIxWrite(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, ln_w, ln_b, .{ .buf = ix_cache }, mrows, dsa_args);
    if (d.indexer != null and sparse_active) {
        denseMaybe(h, e, ex, sc.ref("ix_qn"), dw.ix_wq_b.?, sc.ref("ix_q"), rows, H, c.ix_heads * c.ix_dim, 0, false, 0.0, sl, es);
    }
    sync(e);

    if (d.indexer != null and sparse_active) {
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
    }

    if (splits == 1) {
        k.dsaMqaDirect(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, mrows, sc.ref("topk_idx"), sc.ref("dsa_y"), dsa_args);
    } else {
        k.dsaMqaAttend(e, sc.ref("dsa_qkv"), .{ .buf = kv_cache }, mrows, sc.ref("topk_idx"), sc.ref("dsa_partial"), dsa_args);
        sync(e);
        k.dsaMqaMerge(e, sc.ref("dsa_partial"), sc.ref("dsa_y"), dsa_args);
    }
    sync(e);
    denseMaybe(h, e, ex, sc.ref("dsa_y"), dw.wo, sc.ref("m_out"), rows, c.dsaOutDim(), H, 0, false, 0.0, sl, es);
}

pub fn runDenseFfn(m: *const weights.Model, x: Ctx, e: mtl.ComputeEncoder, ffn_idx: usize, rows: u32) void {
    const h = holder(m);
    const ex = &h.exact;
    const fw = &h.ffns[ffn_idx];
    const c = x.c;
    const sc = x.sc;
    const es = exactScratch(x);
    const sl = exact_slices;
    var r0: u32 = 0;
    while (r0 < rows) {
        const ch = @min(@as(u32, 2048), rows - r0);
        const x_ch = sc.ref("x_ffn").at(@as(usize, r0) * c.hidden * 2);
        const act_ch = sc.ref("dense_act").at(@as(usize, r0) * c.dense_inter * 2);
        const out_ch = sc.ref("f_out").at(@as(usize, r0) * c.hidden * 2);
        denseMaybe(h, e, ex, x_ch, fw.w1, act_ch, ch, c.hidden, c.dense_inter, 0, false, 0.0, sl, es);
        denseMaybe(h, e, ex, act_ch, fw.w2, out_ch, ch, c.dense_inter, c.hidden, 0, false, c.clamp_scale, sl, es);
        r0 += ch;
    }
}

pub fn runMoe(m: *const weights.Model, x: Ctx, e: mtl.ComputeEncoder, moe_idx: u32, mw: *const weights.Moe, rows: u32) void {
    const h = holder(m);
    const p = &h.pipes;
    const ex = &h.exact;
    const fm = &h.moes[moe_idx];
    const c = x.c;
    const sc = x.sc;
    const es = exactScratch(x);
    const sl = exact_slices;

    var r0: u32 = 0;
    while (r0 < rows) {
        const rem = rows - r0;
        var ch: u32 = @min(@as(u32, kf_ex.chunk_cap), rem);
        if (rem >= 4096 and
            kf16m.canMoe(&h.fp16_moe, &fm.routed, 4096, c.topk, es) and
            kf16.canGate(&h.fp16, 4096, c.hidden, c.experts, es) and
            kf16.canDense(&h.fp16, fm.down_proj, 4096, es) and
            kf16.canDense(&h.fp16, fm.shared_w1, 4096, es) and
            kf16.canDense(&h.fp16, fm.shared_w2, 4096, es) and
            kf16.canDense(&h.fp16, fm.up_proj, 4096, es))
        {
            ch = 4096;
        }
        const xs_ch = sc.ref("x_shortcut").at(@as(usize, r0) * c.hidden * 2);
        const xf_ch = sc.ref("x_ffn").at(@as(usize, r0) * c.hidden * 2);
        const rl_ch = sc.ref("rlogits").at(@as(usize, r0) * c.experts * 4);
        const tid_ch = sc.ref("tids").at(@as(usize, r0) * c.topk * 4);
        const tw_ch = sc.ref("tw").at(@as(usize, r0) * c.topk * 4);
        const lat_ch = sc.ref("lat_in").at(@as(usize, r0) * c.latent * 2);
        const sh_ch = sc.ref("sh_act").at(@as(usize, r0) * c.moe_inter * 2);
        const so_ch = sc.ref("s_out").at(@as(usize, r0) * c.hidden * 2);
        const ln_ch = sc.ref("lat_norm").at(@as(usize, r0) * c.latent * 2);
        const fo_ch = sc.ref("f_out").at(@as(usize, r0) * c.hidden * 2);

        var px_short: ?kf16.XPrep = null;
        if (kf16.canGate(&h.fp16, ch, c.hidden, c.experts, es) and kf16.canDense(&h.fp16, fm.down_proj, ch, es)) {
            px_short = kf16.prepX(&h.fp16, e, xs_ch, ch, c.hidden, c.hidden, false, 0.0, es);
            _ = kf16.gatePrepared(&h.fp16, e, px_short.?, mw.gate.w, rl_ch, ch, c.experts, c.hidden, c.experts, es);
        } else {
            ex.bf16DenseExact(e, xs_ch, mw.gate.w, rl_ch, 0, true, ch, c.hidden, c.experts, c.hidden, c.experts);
        }
        sync(e);
        x.k.routeTopk(e, rl_ch, mw.router_biases, tid_ch, tw_ch, ch, .{
            .experts = c.experts,
            .topk = c.topk,
            .routed_scale = c.routed_scale,
            .bias_on_logits = @intFromBool(c.router_bias_on_logits),
        });
        sync(e);
        const use_fp16_moe = kf16m.canMoe(&h.fp16_moe, &fm.routed, ch, c.topk, es) and
            kf16.canDense(&h.fp16, fm.down_proj, ch, es) and
            kf16.canDense(&h.fp16, fm.shared_w1, ch, es) and
            kf16.canDense(&h.fp16, fm.shared_w2, ch, es);
        var moe_l: kf16m.Layout = undefined;
        if (use_fp16_moe) {
            moe_l = kf16m.layout(es, ch, c.topk, fm.routed.inter, fm.routed.latent);
            kf16m.bucketOnly(ex, e, &fm.routed, moe_l, tid_ch, c.topk, es);
        }
        if (px_short) |px| {
            _ = kf16.densePrepared(&h.fp16, e, px, fm.down_proj, lat_ch, ch, c.latent, 0, false, es);
        } else {
            denseMaybe(h, e, ex, xs_ch, fm.down_proj, lat_ch, ch, c.hidden, c.latent, 0, false, 0.0, sl, es);
        }
        if (use_fp16_moe) {
            sync(e);
            kf16m.splitOnly(&h.fp16_moe, e, &fm.routed, moe_l, c.topk);
        }
        denseMaybe(h, e, ex, xf_ch, fm.shared_w1, sh_ch, ch, c.hidden, c.moe_inter, 0, false, 0.0, sl, es);
        denseMaybe(h, e, ex, sh_ch, fm.shared_w2, so_ch, ch, c.moe_inter, c.hidden, 0, false, c.clamp_scale, sl, es);
        if (use_fp16_moe)
            kf16m.moeChunk(&h.fp16, &h.fp16_moe, ex, e, &fm.routed, lat_ch, tid_ch, sc.ref("xp_out"), ch, c.topk, c.clamp_scale, es)
        else
            ex.moeChunk(e, &fm.routed, lat_ch, tid_ch, sc.ref("xp_out"), ch, c.topk, c.clamp_scale, sl, es);
        p.encodeCombineNorm(e, sc.ref("xp_out"), tw_ch, mw.expert_norm, ln_ch, ch, c.latent, c.topk, c.norm_eps);
        sync(e);
        denseMaybe(h, e, ex, ln_ch, fm.up_proj, fo_ch, ch, c.latent, c.hidden, 0, false, 0.0, sl, es);
        r0 += ch;
    }
}

pub fn runLmHead(m: *const weights.Model, x: Ctx, e: mtl.ComputeEncoder, h_ref: Ref, dst: Ref, rows: u32) void {
    const h = holder(m);
    denseMaybe(h, e, &h.exact, h_ref, h.lm_head, dst, rows, x.c.hidden, x.c.vocab, 0, true, 0.0, exact_slices, exactScratch(x));
}

pub fn fq2eAuxBytes(c: *const @import("config.zig").Config) usize {
    const dp: usize = 4 * c.topk;
    const mk: usize = @max(@as(usize, c.hidden), @max(@as(usize, c.dense_inter), @max(@as(usize, c.moe_inter), @as(usize, c.dsaOutDim()))));
    const mn: usize = @max(@as(usize, c.hidden), @max(@as(usize, c.moe_inter), @as(usize, c.latent)));
    return ((dp + 4) * mk * 4) + (dp * mk * 8) + (dp * 8 * mn * 8) + (dp * mn * 14) + ((dp + 4) * 1024 * 8) + (8 * 1024 * 1024);
}
pub fn fq2eMaxD(c: *const @import("config.zig").Config) usize {
    return @max(@as(usize, c.hidden), @max(@as(usize, c.dense_inter), @as(usize, c.dsaOutDim())));
}
pub fn fq2eDecK(c: *const @import("config.zig").Config) usize {
    return @max(@as(usize, c.hidden), @max(@as(usize, c.dense_inter), @as(usize, c.moe_inter)));
}
pub fn fq2eBuf(c: *const @import("config.zig").Config, rows: usize) usize {
    return @max(rows * fq2eMaxD(c), rows * c.topk * c.moe_inter);
}
