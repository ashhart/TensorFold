//! Per-block Metal encoding for NemoChonk: Wide Residual, fused/chunkwise-NAX GDP (3-Householder), fused/direct.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const Scratch = round.Scratch;

const Config = config.Config;
const Kernels = kernels.Kernels;
const Ref = kernels.Ref;

pub const Ctx = struct {
    c: *const Config,
    k: *const Kernels,
    st: *const State,
    sc: *const Scratch,
    has_aux: bool = false,

    pub inline fn auxMode(x: Ctx, rows: u32) kernels.XMode {
        if (!x.has_aux or rows > 16) return .bf16;
        if (rows <= 2) return .xf32;
        if (rows <= 5) return .bf16;
        return .wv;
    }
};

pub inline fn wideAuxFlags(rows: u32, has_extra: bool, has_read2: bool, want_aux1: bool, want_aux2: bool) u32 {
    var f: u32 = 0;
    if (has_extra) f |= 1;
    if (has_read2) f |= 2;
    if (want_aux1 and rows <= 2) f |= 8 else if (want_aux1 and rows >= 6 and rows <= 16) f |= 4;
    if (want_aux2 and has_read2 and rows <= 2) f |= 32 else if (want_aux2 and has_read2 and rows >= 6 and rows <= 16) f |= 16;
    return f;
}

/// Emit a buffer memory barrier only when encoding into a concurrent Metal compute encoder. On serial encoders Metal
pub inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub fn bindRefs(e: mtl.ComputeEncoder, refs: anytype) void {
    inline for (refs, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
}

pub fn denseUnpack(k: *const kernels.Kernels, e: mtl.ComputeEncoder, x_ref: Ref, w: kernels.DenseWeight, y_ref: Ref, out_f32: bool, a: kernels.DenseArgs, xp_wv: ?Ref, unpack_buf: Ref) void {
    if (a.rows >= 17 and w.raw_freed) {
        if (w.lbf11) |lw| {
            k.lbf11.unpackBf16(e, lw, unpack_buf, a.K, a.N);
            sync(e);
            var tmp = w;
            tmp.w = unpack_buf;
            tmp.raw_freed = false;
            k.denseWv(e, x_ref, tmp, y_ref, out_f32, a, xp_wv);
            return;
        }
    }
    k.denseWv(e, x_ref, w, y_ref, out_f32, a, xp_wv);
}

pub fn encodeGdpProj(x: Ctx, e: mtl.ComputeEncoder, g: *const weights.Gdp) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const stride = c.gdpQkvgDbDim();

    if (g.qkvg_exl3) |ew| {
        const sr = sc.exl3Refs();
        k.exl3.encodePrep(e, sc.ref("x_mixer"), ew, sc.rows, H, sr);
        sync(e);
        k.denseWv(e, sc.ref("x_mixer"), g.db_bf16.?, sc.ref("qkvg").at(@as(usize, c.gdpQkvgDim()) * 2), false, .{
            .K = H,
            .N = c.gdpDecayBetaDim(),
            .rows = sc.rows,
            .x_stride = H,
            .y_stride = stride,
        }, sc.ref("lbf11_xp"));
        const splits = k.exl3.denseBody(e, ew, sc.ref("qkvg"), sc.rows, stride, sr);
        if (splits != 0) {
            sync(e);
            k.exl3.encodeRotOut(e, sr.sums, ew.svh, sc.ref("qkvg"), sc.rows, ew.N, stride, splits);
        }
        return;
    }

    const da = kernels.DenseArgs{ .K = H, .N = stride, .rows = sc.rows, .x_stride = H, .y_stride = stride };
    if (sc.rows >= 17 and g.qkvg_fused.raw_freed) {
        denseUnpack(k, e, sc.ref("x_mixer"), g.qkvg_fused, sc.ref("qkvg"), false, da, null, sc.ref("lbf11_unpack"));
    } else {
        k.denseEx(e, sc.ref("x_mixer"), sc.ref("x_mixer_aux"), x.auxMode(sc.rows), g.qkvg_fused, sc.ref("qkvg"), false, false, da, null);
    }
}

/// Concurrent Wave 1: overlaps EXL3 qkvg matmul with BOTH db_bf16 and MoE gateDown.
pub fn encodeGdpProjWithGateDown(x: Ctx, e: mtl.ComputeEncoder, g: *const weights.Gdp, m: *const weights.Moe, rows: u32) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const stride = c.gdpQkvgDbDim();
    if (g.qkvg_exl3) |ew| {
        const sr = sc.exl3Refs();
        k.exl3.encodePrep(e, sc.ref("x_mixer"), ew, rows, H, sr);
        sync(e);
        k.denseWv(e, sc.ref("x_mixer"), g.db_bf16.?, sc.ref("qkvg").at(@as(usize, c.gdpQkvgDim()) * 2), false, .{
            .K = H,
            .N = c.gdpDecayBetaDim(),
            .rows = rows,
            .x_stride = H,
            .y_stride = stride,
        }, sc.ref("lbf11_xp"));
        encodeMoeGateDown(x, e, m, rows);
        const splits = k.exl3.denseBody(e, ew, sc.ref("qkvg"), rows, stride, sr);
        if (splits != 0) {
            sync(e);
            k.exl3.encodeRotOut(e, sr.sums, ew.svh, sc.ref("qkvg"), rows, ew.N, stride, splits);
        }
        return;
    }
    encodeGdpProj(x, e, g);
    encodeMoeGateDown(x, e, m, rows);
}

pub fn encodeGdpWo(x: Ctx, e: mtl.ComputeEncoder, g: *const weights.Gdp, wv_y: bool) void {
    const c = x.c;
    const sc = x.sc;
    const H = c.hidden;
    if (g.wo_exl3) |ew| {
        x.k.exl3.dense(e, sc.ref("gdp_y"), ew, sc.ref("m_out"), sc.rows, c.gdpOutDim(), H, sc.exl3Refs());
        return;
    }
    x.k.denseEx(e, sc.ref("gdp_y"), sc.ref("gdp_y"), if (wv_y) .wv else .bf16, g.wo, sc.ref("m_out"), false, false, .{
        .K = c.gdpOutDim(),
        .N = H,
        .rows = sc.rows,
        .x_stride = c.gdpOutDim(),
        .y_stride = H,
    }, sc.ref("lbf11_xp"));
}

pub fn encodeGdpWoWithRouted(x: Ctx, e: mtl.ComputeEncoder, g: *const weights.Gdp, wv_y: bool, m: *const weights.Moe, rows: u32, stage: *u8) void {
    if (g.wo_exl3) |ew| {
        const sc = x.sc;
        const sr = sc.exl3Refs();
        x.k.exl3.encodePrep(e, sc.ref("gdp_y"), ew, rows, x.c.gdpOutDim(), sr);
        sync(e);
        stepRoutedStage(x, e, m, rows, stage);
        const splits = x.k.exl3.denseBody(e, ew, sc.ref("m_out"), rows, x.c.hidden, sr);
        if (splits != 0) {
            sync(e);
            x.k.exl3.encodeRotOut(e, sr.sums, ew.svh, sc.ref("m_out"), rows, ew.N, x.c.hidden, splits);
        }
        return;
    }
    encodeGdpWo(x, e, g, wv_y);
    stepRoutedStage(x, e, m, rows, stage);
}

pub fn gdpWeightsOf(g: *const weights.Gdp) kernels.GdpWeights {
    return .{
        .conv_q = g.conv_q.gpuAddress(),
        .conv_k = g.conv_k.gpuAddress(),
        .conv_v = g.conv_v.gpuAddress(),
        .A_log = g.A_log.gpuAddress(),
        .dt_bias = g.dt_bias.gpuAddress(),
        .o_norm = g.o_norm.gpuAddress(),
    };
}

pub fn encodeGdpDec4Part1(x: Ctx, e: mtl.ComputeEncoder, gdp_idx: u32, g: *const weights.Gdp) void {
    const k = x.k;
    const sc = x.sc;
    const gst = x.st.gdpState(gdp_idx);
    const gw = gdpWeightsOf(g);
    const a = kernels.GdpArgs{ .log_rows = x.st.limits.log_rows, .eps = x.c.norm_eps, .h_num = x.c.gdp_heads, .decay_lower_bound = x.c.gdp_decay_lower_bound };
    e.setPipeline(k.gdp_dec4_commit);
    bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_u"), sc.ref("gseg") });
    e.setValue(gst, 3);
    e.setValue(gw, 4);
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.h_num * 4, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeGdpDec4Part2(x: Ctx, e: mtl.ComputeEncoder, gdp_idx: u32, g: *const weights.Gdp) void {
    const k = x.k;
    const sc = x.sc;
    const gst = x.st.gdpState(gdp_idx);
    const a = kernels.GdpArgs{ .log_rows = x.st.limits.log_rows, .eps = x.c.norm_eps, .h_num = x.c.gdp_heads, .decay_lower_bound = x.c.gdp_decay_lower_bound };
    e.setPipeline(k.gdp_onorm_tail);
    bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), sc.ref("gseg") });
    e.setValue(gst, 5);
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of(a.h_num * 4, 1, 1), mtl.Size.of(64, 1, 1));
}

pub fn encodeGdpChunkSync(x: Ctx, e: mtl.ComputeEncoder, gdp_idx: u32, g: *const weights.Gdp) void {
    const k = x.k;
    const sc = x.sc;
    const gst = x.st.gdpState(gdp_idx);
    const gw = gdpWeightsOf(g);
    const ca = round.gdpChunkArgs(sc.rows, sc.gdp_chunk_slot, x.c.norm_eps, x.c.gdp_heads, x.c.gdp_decay_lower_bound).args;

    e.setPipeline(k.gdp_chunk_qkv.?);
    bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_chunk_scr") });
    e.setValue(gst, 2);
    e.setValue(gw, 3);
    e.setValue(ca, 4);
    e.dispatchGroups(mtl.Size.of(ca.h_num, ca.nc, 1), mtl.Size.of(128, 1, 1));
    sync(e);

    e.setPipeline(k.gdp_chunk_wy.?);
    e.setBuffer(sc.gdp_chunk_scr, 0, 0);
    e.setValue(ca, 1);
    e.dispatchGroups(mtl.Size.of(ca.h_num, ca.nc, 1), mtl.Size.of(128, 1, 1));
    sync(e);

    e.setPipeline(k.gdp_chunk_recur_nax.?);
    bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_chunk_scr"), sc.ref("gdp_u") });
    e.setValue(gst, 3);
    e.setValue(ca, 4);
    e.dispatchGroups(mtl.Size.of(2, ca.h_num, 1), mtl.Size.of(128, 1, 1));
    sync(e);

    e.setPipeline(k.gdp_onorm);
    bindRefs(e, .{ sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y") });
    e.setValue(ca.eps, 3);
    e.dispatchGroups(mtl.Size.of(ca.h_num, ca.rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn encodeGdpRoundSync(x: Ctx, e: mtl.ComputeEncoder, gdp_idx: u32, g: *const weights.Gdp) void {
    const k = x.k;
    const sc = x.sc;
    const gst = x.st.gdpState(gdp_idx);
    const gw = gdpWeightsOf(g);
    const a = kernels.GdpArgs{ .log_rows = x.st.limits.log_rows, .eps = x.c.norm_eps, .h_num = x.c.gdp_heads, .decay_lower_bound = x.c.gdp_decay_lower_bound };

    e.setPipeline(k.gdp_conv);
    bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_gb"), sc.ref("gseg") });
    e.setValue(gst, 3);
    e.setValue(gw, 4);
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.h_num, sc.nseg, 1), mtl.Size.of(256, 1, 1));
    sync(e);

    e.setPipeline(k.gdp_state);
    bindRefs(e, .{ sc.ref("qkvg"), sc.ref("gdp_gb"), sc.ref("gdp_u"), sc.ref("gseg") });
    e.setValue(gst, 4);
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.h_num, sc.nseg, 1), mtl.Size.of(512, 1, 1));
    sync(e);

    e.setPipeline(k.gdp_onorm);
    bindRefs(e, .{ sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y") });
    e.setValue(a.eps, 3);
    e.dispatchGroups(mtl.Size.of(a.h_num, sc.rows, 1), mtl.Size.of(32, 1, 1));
}

pub const GdpDecodePath = struct { use_dec8: bool, wv_y: bool };

/// Select Nano-only 24-head dec8/wave-packed GDP decode when head count and unbounded decay match.
pub fn selectGdpDecodePath(c: *const Config, is_tree: bool, commit_nokept: bool, nseg: u32, rows: u32, has_lbf11: bool) GdpDecodePath {
    const nano_ok = c.gdp_heads == 24 and c.gdp_decay_lower_bound <= -1e20;
    const use_dec8 = (!is_tree and commit_nokept and nseg == 1 and rows <= 16 and has_lbf11 and nano_ok);
    return .{ .use_dec8 = use_dec8, .wv_y = use_dec8 and rows >= 6 };
}

/// Build GdpArgs carrying head count and decay lower bound for fused decode kernels.
pub fn gdpDecArgs(c: *const Config, log_rows: u32) kernels.GdpArgs {
    return .{ .log_rows = log_rows, .eps = c.norm_eps, .h_num = c.gdp_heads, .decay_lower_bound = c.gdp_decay_lower_bound };
}

pub fn runGdp(x: Ctx, e: mtl.ComputeEncoder, gdp_idx: u32, g: *const weights.Gdp) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;

    encodeGdpProj(x, e, g);
    sync(e);

    const path = selectGdpDecodePath(c, sc.is_tree, sc.gdp_commit_nokept, sc.nseg, sc.rows, g.wo_exl3 == null and g.wo.lbf11 != null);
    const use_dec8 = path.use_dec8;
    const wv_y = path.wv_y;
    if (use_dec8) {
        k.gdpDec8Wv(e, sc.ref("qkvg"), sc.ref("gdp_u"), sc.ref("gdp_head_ss"), sc.ref("gseg"), x.st.gdpState(gdp_idx), gdpWeightsOf(g), gdpDecArgs(c, 0));
        sync(e);
        if (sc.rows <= 2) {
            k.gwoOnormWv(e, sc.ref("gdp_u"), sc.ref("gdp_head_ss"), g.o_norm, g.wo, sc.ref("m_out"), sc.rows, c.gdpOutDim(), H, c.norm_eps);
            return;
        }
        k.gdpOnorm2d(e, sc.ref("gdp_u"), sc.ref("gdp_head_ss"), g.o_norm, sc.ref("gdp_y"), sc.rows, c.norm_eps, wv_y);
        sync(e);
        k.denseEx(e, sc.ref("gdp_y"), sc.ref("gdp_y"), if (wv_y) .wv else .bf16, g.wo, sc.ref("m_out"), false, false, .{
            .K = c.gdpOutDim(),
            .N = H,
            .rows = sc.rows,
            .x_stride = c.gdpOutDim(),
            .y_stride = H,
        }, sc.ref("lbf11_xp"));
        return;
    }
    if (sc.is_tree) {
        @import("layer_tree.zig").encodeGdpTreeCore(x, e, gdp_idx, g);
    } else if (sc.gdp_chunk_ok and !sc.force_seq_gdp and k.gdp_chunk_recur_nax != null) {
        encodeGdpChunkSync(x, e, gdp_idx, g);
    } else if (sc.gdp_commit_nokept) {
        k.gdpDecFast(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, x.st.gdpState(gdp_idx), gdpWeightsOf(g), gdpDecArgs(c, x.st.limits.log_rows), false);
    } else if (sc.rows <= 16) {
        k.gdpDec(e, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, x.st.gdpState(gdp_idx), gdpWeightsOf(g), gdpDecArgs(c, x.st.limits.log_rows));
    } else {
        encodeGdpRoundSync(x, e, gdp_idx, g);
    }
    sync(e);

    encodeGdpWo(x, e, g, false);
}

pub fn encodeDsaProjTo(x: Ctx, e: mtl.ComputeEncoder, d: *const weights.Dsa, dst: Ref, rows: u32, stride: u32) void {
    const H = x.c.hidden;
    if (d.qkv_exl3) |ew| {
        const sr = x.sc.exl3Refs();
        x.k.exl3.encodePrep(e, x.sc.ref("x_mixer"), ew, rows, H, sr);
        sync(e);
        if (d.ix_wk_bf16) |ixw| {
            x.k.denseWv(e, x.sc.ref("x_mixer"), ixw, dst.at(@as(usize, x.c.dsaQkvDim()) * 2), false, .{
                .K = H,
                .N = x.c.ix_dim,
                .rows = rows,
                .x_stride = H,
                .y_stride = stride,
            }, x.sc.ref("lbf11_xp"));
        }
        const splits = x.k.exl3.denseBody(e, ew, dst, rows, stride, sr);
        if (splits != 0) {
            sync(e);
            x.k.exl3.encodeRotOut(e, sr.sums, ew.svh, dst, rows, ew.N, stride, splits);
        }
        return;
    }
    x.k.denseEx(e, x.sc.ref("x_mixer"), x.sc.ref("x_mixer_aux"), x.auxMode(rows), d.qkv_fused, dst, false, false, .{
        .K = H,
        .N = stride,
        .rows = rows,
        .x_stride = H,
        .y_stride = stride,
    }, null);
}

pub fn encodeDsaProjToWithGateDown(x: Ctx, e: mtl.ComputeEncoder, d: *const weights.Dsa, dst: Ref, rows: u32, stride: u32, sparse_active: bool, m: *const weights.Moe) void {
    const H = x.c.hidden;
    const k = x.k;
    const sc = x.sc;
    if (d.qkv_exl3) |ew| {
        const sr = sc.exl3Refs();
        k.exl3.encodePrep(e, sc.ref("x_mixer"), ew, rows, H, sr);
        sync(e);
        if (d.ix_wk_bf16) |ixw| {
            k.denseWv(e, sc.ref("x_mixer"), ixw, dst.at(@as(usize, x.c.dsaQkvDim()) * 2), false, .{
                .K = H,
                .N = x.c.ix_dim,
                .rows = rows,
                .x_stride = H,
                .y_stride = stride,
            }, sc.ref("lbf11_xp"));
        }
        if (d.indexer) |*ix| if (sparse_active) {
            k.layerNorm(e, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{
                .D = H,
                .x_stride = H,
                .y_stride = H,
                .eps = x.c.ix_norm_eps,
            });
            k.denseWv(e, sc.ref("x_mixer"), ix.weights_proj, sc.ref("ix_w"), false, .{
                .K = H,
                .N = x.c.ix_heads,
                .rows = rows,
                .x_stride = H,
                .y_stride = x.c.ix_heads,
            }, null);
        };
        encodeMoeGateDown(x, e, m, rows);
        const splits = k.exl3.denseBody(e, ew, dst, rows, stride, sr);
        if (splits != 0) {
            sync(e);
            k.exl3.encodeRotOut(e, sr.sums, ew.svh, dst, rows, ew.N, stride, splits);
        }
        return;
    }
    encodeDsaProjTo(x, e, d, dst, rows, stride);
    if (d.indexer) |*ix| if (sparse_active) {
        k.layerNorm(e, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{
            .D = H,
            .x_stride = H,
            .y_stride = H,
            .eps = x.c.ix_norm_eps,
        });
        k.denseWv(e, sc.ref("x_mixer"), ix.weights_proj, sc.ref("ix_w"), false, .{
            .K = H,
            .N = x.c.ix_heads,
            .rows = rows,
            .x_stride = H,
            .y_stride = x.c.ix_heads,
        }, null);
    };
    encodeMoeGateDown(x, e, m, rows);
}

pub fn encodeDsaProj(x: Ctx, e: mtl.ComputeEncoder, d: *const weights.Dsa, rows: u32, stride: u32) void {
    encodeDsaProjTo(x, e, d, x.sc.ref("dsa_qkv"), rows, stride);
}

pub fn encodeDsaWo(x: Ctx, e: mtl.ComputeEncoder, d: *const weights.Dsa, rows: u32) void {
    const c = x.c;
    const sc = x.sc;
    const q_dim = c.dsaOutDim();
    const H = c.hidden;
    if (d.wo_exl3) |ew| {
        x.k.exl3.dense(e, sc.ref("dsa_y"), ew, sc.ref("m_out"), rows, q_dim, H, sc.exl3Refs());
        return;
    }
    x.k.denseWv(e, sc.ref("dsa_y"), d.wo, sc.ref("m_out"), false, .{
        .K = q_dim,
        .N = H,
        .rows = rows,
        .x_stride = q_dim,
        .y_stride = H,
    }, sc.ref("lbf11_xp"));
}

pub fn encodeDsaWoWithRouted(x: Ctx, e: mtl.ComputeEncoder, d: *const weights.Dsa, rows: u32, m: *const weights.Moe, stage: *u8) void {
    if (d.wo_exl3) |ew| {
        const sc = x.sc;
        const sr = sc.exl3Refs();
        x.k.exl3.encodePrep(e, sc.ref("dsa_y"), ew, rows, x.c.dsaOutDim(), sr);
        sync(e);
        stepRoutedStage(x, e, m, rows, stage);
        const splits = x.k.exl3.denseBody(e, ew, sc.ref("m_out"), rows, x.c.hidden, sr);
        if (splits != 0) {
            sync(e);
            x.k.exl3.encodeRotOut(e, sr.sums, ew.svh, sc.ref("m_out"), rows, ew.N, x.c.hidden, splits);
        }
        return;
    }
    encodeDsaWo(x, e, d, rows);
    stepRoutedStage(x, e, m, rows, stage);
}

pub fn runDsa(
    x: Ctx,
    e: mtl.ComputeEncoder,
    d: *const weights.Dsa,
    kv_cache: mtl.Buffer,
    ix_cache: mtl.Buffer,
    mrows: Ref,
    rows: u32,
    max_pos: u32,
    use_sparse: bool,
) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const has_ix = (d.indexer != null);
    const qkv_dim = c.dsaQkvDim();
    const stride = if (has_ix) c.dsaQkvIxDim() else qkv_dim;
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

    encodeDsaProj(x, e, d, rows, stride);
    if (d.indexer) |*ix| if (sparse_active) {
        // Independent reads of x_mixer -> run concurrently with QKV projection!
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
    sync(e);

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
            if (sc.force_scalar_dsa) {
                k.dsaIxScoresScalar(e, sc.ref("ix_q"), sc.ref("ix_w"), .{ .buf = ix_cache }, mrows, sc.ref("ix_scores"), active_len, sub_a);
            } else {
                k.dsaIxScores(e, sc.ref("ix_q"), sc.ref("ix_w"), .{ .buf = ix_cache }, mrows, sc.ref("ix_scores"), active_len, sc.nseg == 1, sub_a);
            }
            sync(e);
            if (sc.force_scalar_dsa) {
                k.dsaIxTopkSingle(e, sc.ref("ix_scores"), mrows, sc.ref("topk_idx"), sub_a);
            } else {
                k.dsaIxTopk(e, sc.ref("ix_scores"), mrows, sc.ref("topk_idx"), active_len, sc.dsaTopkScratch(), sub_a);
            }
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

    encodeDsaWo(x, e, d, rows);
}

pub fn runDenseFfn(x: Ctx, e: mtl.ComputeEncoder, df: *const weights.DenseFfn, rows: u32) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    if (df.w1_exl3) |ew1| if (df.w2_exl3) |ew2| {
        k.exl3.denseFfn(e, sc.ref("x_ffn"), ew1, ew2, sc.ref("f_out"), rows, c.clamp_scale, sc.exl3Refs());
        return;
    };
    const wv_act = (rows >= 6 and rows <= 16 and df.w1.lbf11 != null and df.w2.lbf11 != null and
        k.lbf11ChainWv(c.hidden, c.dense_inter, c.hidden, rows));
    k.denseEx(e, sc.ref("x_ffn"), sc.ref("x_ffn_aux"), x.auxMode(rows), df.w1, sc.ref("dense_act"), false, wv_act, .{
        .K = c.hidden,
        .N = c.dense_inter,
        .rows = rows,
        .x_stride = c.hidden,
        .y_stride = c.dense_inter,
        .clamp_scale = c.clamp_scale,
    }, x.sc.ref("lbf11_xp"));
    sync(e);
    k.denseEx(e, sc.ref("dense_act"), sc.ref("dense_act"), if (wv_act) .wv else .bf16, df.w2, sc.ref("f_out"), false, false, .{
        .K = c.dense_inter,
        .N = c.hidden,
        .rows = rows,
        .x_stride = c.dense_inter,
        .y_stride = c.hidden,
    }, x.sc.ref("lbf11_xp"));
}

// --- MoE individual stage helpers (cleanly composable for both standalone & concurrent Mixer||MoE schedules!) ---
const moe = @import("layer_moe.zig");
pub const encodeMoeGateDown = moe.encodeMoeGateDown;
pub const encodeMoeTopk = moe.encodeMoeTopk;
pub const useP4SlabPrefill = moe.useP4SlabPrefill;
pub const encodeMoePlan = moe.encodeMoePlan;
pub const encodeMoeGatherX = moe.encodeMoeGatherX;
pub const encodeMoeXpW1 = moe.encodeMoeXpW1;
pub const encodeMoeXpW2 = moe.encodeMoeXpW2;
pub const encodeMoeCombineNorm = moe.encodeMoeCombineNorm;
pub const encodeMoeUp = moe.encodeMoeUp;
pub const encodeMoeSharedW1 = moe.encodeMoeSharedW1;
pub const encodeMoeSharedW1WithRouted = moe.encodeMoeSharedW1WithRouted;
pub const encodeMoeSharedW2 = moe.encodeMoeSharedW2;
pub const encodeMoeSharedW2WithRouted = moe.encodeMoeSharedW2WithRouted;
pub const stepRoutedStage = moe.stepRoutedStage;
pub const runMoe = moe.runMoe;
pub const runMoeFrom = moe.runMoeFrom;

const conc = @import("layer_concurrent.zig");
pub const FfnBridge = conc.FfnBridge;
pub const runGdpMoeConcurrent = conc.runGdpMoeConcurrent;
pub const runDsaMoeConcurrent = conc.runDsaMoeConcurrent;
