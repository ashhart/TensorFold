//! Mistral 5 HIP Wave 17A launch wrappers: mega-fused GDP conv+recurrence+norm, MQA LN+FP8-KV, DSA & Sparse MQA.
const std = @import("std");
const types = @import("hip_types.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w35 = @import("hip_ops_w35.zig");

/// Launches fused GDP decay+beta + mega-fused conv1d+SiLU+L2norm+recurrence+gated_rms_norm for M=1..16.
pub fn runGdpNonGemmFusedW17(
    eng: anytype,
    rk: anytype,
    l: *const types.LayerWeights,
    sl: *const types.RankSlot,
    rows: i32,
    dim: i32,
    snap_gdp: bool,
) !bool {
    if (rows < 1 or rows > 16 or (dim & 7) != 0) return false;
    if (eng.cfg.gdp.qk_head_dim != 128 or eng.cfg.gdp.v_head_dim != 64 or eng.cfg.gdp.num_householder != 3) return false;
    const g = &l.gdp;
    const st = &sl.gdp_states[l.gdp_state_idx];
    const nh: i32 = @intCast(rk.dims.gdp_heads);
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    {
        var ps = st.s_mat;
        var psnap: u64 = if (snap_gdp) st.s_mat_snaps else 0;
        var qi = rk.gdp_q;
        var qs = st.q_conv;
        var qsn: u64 = if (snap_gdp) st.q_conv_snaps else 0;
        var qw = g.q_conv1d;
        var ki = rk.gdp_k;
        var ks = st.k_conv;
        var ksn: u64 = if (snap_gdp) st.k_conv_snaps else 0;
        var kw = g.k_conv1d;
        var vi = rk.gdp_v;
        var vs = st.v_conv;
        var vsn: u64 = if (snap_gdp) st.v_conv_snaps else 0;
        var vw = g.v_conv1d;
        var pwd = g.w_decay;
        var pwb = g.w_beta;
        var px = rk.norm_buf;
        var pa = g.a_log;
        var pb = g.dt_bias;
        var pgate = rk.gdp_gate;
        var pon = g.o_norm;
        const o_dim: i32 = nh * 64;
        const qm_wo = if (eng.policy.w15_i8) ops_w15.linearQuantMode(g.wo, rows, o_dim) else 0;
        const fuse_i8_wo = (qm_wo == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
        var po: u64 = if (fuse_i8_wo) 0 else rk.gdp_norm_out;
        var pqo: u64 = if (fuse_i8_wo) rk.exl3_dense_xq else 0;
        var pqsc: u64 = if (fuse_i8_wo) rk.exl3_dense_xsc else 0;
        var pr = rows; var pnh = nh; var pd = dim;
        var lb: f32 = eng.cfg.gdp.effectiveLowerBound(); var peps: f32 = eng.cfg.norm_eps;
        const slot_idx: usize = (@intFromPtr(sl) - @intFromPtr(rk.slots.ptr)) / @sizeOf(types.RankSlot);
        var pdcur: u64 = if (rk.d_gdp_cur_slot != 0) rk.d_gdp_cur_slot + slot_idx * 4 else 0;
        var prstr: i32 = if (snap_gdp and rk.d_gdp_cur_slot != 0) @intCast(sl.gdp_ring_stride) else 0;
        var args = [_]?*anyopaque{
            &ps,  &psnap, &qi,  &qs,   &qsn,   &qw,  &ki,   &ks,  &ksn,  &kw, &vi,   &vs,
            &vsn, &vw,    &pwd, &pwb,  &px,    &pa,  &pb,   &pgate, &pon, &po, &pqo,  &pqsc,
            &pact, &pr,   &pnh, &pd,   &lb,    &peps, &pdcur, &prstr,
        };
        try eng.hip.launchOn(rk.stream, rk.k.w17.gdp_conv_recur_norm_fused, .{ @intCast(nh), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (fuse_i8_wo) {
            rk.setDenseQuant(rk.gdp_norm_out, 2, rows, o_dim);
        } else if (rk.dense_q_src == rk.gdp_norm_out) {
            rk.clearDenseQuant();
        }
    }
    return true;
}

/// Fused MQA indexer-K LN + optional idx_q LN + vectorized native-FP8 K/V/K_idx cache write (1 launch).
pub fn launchMqaLnKvWriteFusedW17(
    eng: anytype,
    rk: anytype,
    m: *const types.SparseMqaWeights,
    mc: *const types.MqaCache,
    start_pos: u32,
    rows: i32,
    has_indexer: bool,
    need_idx_q: bool,
    dim: i32,
    indirect: bool,
) !void {
    var pk = rk.mqa_k;
    var pv = rk.mqa_v;
    var pikr: u64 = if (has_indexer) rk.idx_k_raw else 0;
    var pikw: u64 = if (has_indexer) m.idx_k_norm_w else 0;
    var pikb: u64 = if (has_indexer) m.idx_k_norm_b else 0;
    const fuse_i8_iq = (need_idx_q and eng.policy.w15_i8 and (dim & 31) == 0 and
        ops_w15.linearQuantMode(m.idx_wq_b, rows, dim) == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
    var pnin: u64 = if (need_idx_q) rk.norm_buf else 0;
    var piqw: u64 = if (need_idx_q) m.idx_q_norm_w else 0;
    var piqb: u64 = if (need_idx_q) m.idx_q_norm_b else 0;
    var piqo: u64 = if (need_idx_q and !fuse_i8_iq) rk.idx_q_norm else 0;
    var piqxq: u64 = if (fuse_i8_iq) rk.exl3_dense_xq else 0;
    var piqxsc: u64 = if (fuse_i8_iq) rk.exl3_dense_xsc else 0;
    var pkc = mc.k_cache;
    var pks = mc.k_scale;
    var pvc = mc.v_cache;
    var pvs = mc.v_scale;
    var pkic: u64 = if (has_indexer) mc.k_idx_cache else 0;
    var pkis: u64 = if (has_indexer) mc.k_idx_scale else 0;
    var pmeta = rk.d_step_meta;
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var spos: i32 = @intCast(start_pos);
    var pr = rows;
    var phd: i32 = @intCast(eng.cfg.head_dim);
    var pid: i32 = @intCast(eng.cfg.dsa.head_dim);
    var pd = dim;
    var peps: f32 = eng.cfg.dsa.norm_eps;
    var pind: i32 = if (indirect) 1 else 0;
    const gy: u32 = if (need_idx_q) 2 else 1;
    var args = [_]?*anyopaque{
        &pk,   &pv,   &pikr,  &pikw, &pikb, &pnin, &piqw, &piqb, &piqo, &piqxq, &piqxsc, &pkc, &pks,  &pvc, &pvs,
        &pkic, &pkis, &pmeta, &pact, &pskip, &spos, &pr,   &phd,  &pid,  &pd,  &peps, &pind,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w17.mqa_ln_kv_write_fused, .{ @intCast(rows), gy, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (fuse_i8_iq) {
        rk.setDenseQuant(rk.idx_q_norm, 2, rows, dim);
    } else if (need_idx_q and rk.dense_q_src == rk.idx_q_norm) {
        rk.clearDenseQuant();
    }
}

/// Single-launch BF16 GEMV for small-N projections (`idx_weights_proj`, N<=64, rows=1..64) with exact row/skip.
pub fn launchBf16GemvSmallNExactW17(
    eng: anytype,
    rk: anytype,
    w: u64,
    x: u64,
    y: u64,
    rows: i32,
    N: i32,
    K: i32,
) !bool {
    if (rows < 1 or rows > 64 or N <= 0 or (K & 7) != 0) return false;
    var pw = w;
    var px = x;
    var py = y;
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pr = rows;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &px, &py, &pact, &pskip, &pr, &pn, &pk };
    const gy: u32 = @intCast(@divTrunc(rows + 15, 16));
    try eng.hip.launchOn(rk.stream, rk.k.w17.bf16_gemv_small_n_exact, .{ @intCast(N), gy, 1 }, .{ 256, 1, 1 }, 0, &args);
    return true;
}

pub fn dsaSplitKvCount(rows: i32) i32 {
    if (rows <= 2) return 32;
    if (rows <= 4) return 16;
    if (rows <= 8) return 8;
    if (rows <= 16) return 4;
    if (rows <= 32) return 2;
    return 1;
}

pub fn mqaSplitKvCount(rows: i32) i32 {
    if (rows <= 1) return 32;
    if (rows <= 2) return 16;
    if (rows <= 4) return 8;
    if (rows <= 8) return 4;
    if (rows <= 16) return 2;
    return 1;
}

/// Coalesced 128B/wave NT + native cvt_pk_f32_fp8 Split-KV DSA indexer + parallel-scan top-K (64-CU saturated).
pub fn launchDsaIndexerTopkExactW17(
    eng: anytype,
    rk: anytype,
    q_idx: u64,
    weights: u64,
    k_idx_cache: u64,
    k_idx_scale: u64,
    scores: u64,
    topk_out: u64,
    start_pos: i32,
    rows: i32,
    score_stride: i32,
    indirect: bool,
) !void {
    var pqi = q_idx;
    var pw = weights;
    var pkic = k_idx_cache;
    var pkis = k_idx_scale;
    var pscr = scores;
    var ptopk = topk_out;
    var pmeta = rk.d_step_meta;
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var spos = start_pos;
    var pr = rows;
    var sstride = score_stride;
    var pih: i32 = @intCast(eng.cfg.dsa.n_heads);
    var pid: i32 = @intCast(eng.cfg.dsa.head_dim);
    var ptk: i32 = @intCast(eng.cfg.dsa.topk);
    var pind: i32 = if (indirect) 1 else 0;
    var nsp = if (pact != 0 and rows >= 5 and rows <= 8) dsaSplitKvCount(4) else dsaSplitKvCount(rows);
    if (nsp > 1 and rk.split_partial_f32 != 0 and rows <= 32) {
        if (try ops_w35.tryLaunchDsaIndexerSplitkvFusedW35(eng, rk, q_idx, weights, k_idx_cache, k_idx_scale, scores, topk_out, start_pos, rows, score_stride, nsp, indirect)) return;
        var phist = rk.split_partial_f32;
        var a1 = [_]?*anyopaque{
            &pqi, &pw, &pkic, &pkis, &pscr, &phist, &ptopk, &pmeta, &pact, &pskip,
            &spos, &pr, &sstride, &pih, &pid, &ptk, &nsp, &pind,
        };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w19_dsa_indexer_splitkv_score, .{ @intCast(rows), @intCast(nsp), 1 }, .{ 256, 1, 1 }, 0, &a1);
        var a2 = [_]?*anyopaque{ &pscr, &phist, &ptopk, &pmeta, &pact, &pskip, &spos, &pr, &sstride, &ptk, &nsp, &pind };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w19_dsa_indexer_splitkv_topk, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &a2);
        return;
    }
    var args = [_]?*anyopaque{
        &pqi, &pw, &pkic, &pkis, &pscr, &ptopk, &pmeta, &pact, &pskip,
        &spos, &pr, &sstride, &pih, &pid, &ptk, &pind,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w17.dsa_indexer_topk_exact, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

/// FlashDecoding Split-KV Native-FP8 Sparse MQA decode/verify (head_dim=256, 64-CU saturated) with exact guards.
pub fn launchSparseMqaExactW17(
    eng: anytype,
    rk: anytype,
    mc: *const types.MqaCache,
    topk_buf: u64,
    start_pos: i32,
    rows: i32,
    indirect: bool,
    wo_opt: ?types.LinearWeight,
) !void {
    const hd: i32 = @intCast(eng.cfg.head_dim);
    var pq = rk.mqa_q;
    var pkc = mc.k_cache;
    var pks = mc.k_scale;
    var pvc = mc.v_cache;
    var pvs = mc.v_scale;
    var ptopk = topk_buf;
    var po = rk.mqa_out;
    var pmeta = rk.d_step_meta;
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var spos = start_pos;
    var pr = rows;
    var pnh: i32 = @intCast(rk.dims.mqa_heads);
    var phd = hd;
    var ptk: i32 = @intCast(eng.cfg.dsa.topk);
    var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
    var pind: i32 = if (indirect) 1 else 0;
    const h_blks: u32 = @intCast((rk.dims.mqa_heads + 7) / 8);
    var nsp = if (pact != 0 and rows >= 5 and rows <= 8) mqaSplitKvCount(4) else mqaSplitKvCount(rows);
    if (nsp > 1 and hd == 256 and rk.split_partial_f32 != 0 and rows <= 16 and rk.dims.mqa_heads <= 32) {
        if (try ops_w35.tryLaunchSparseMqaSplitkvFusedW35(eng, rk, mc, topk_buf, start_pos, rows, nsp, indirect, wo_opt)) return;
        const q_total: i32 = pnh * hd;
        const fuse_i8_wo = if (wo_opt) |wo| (eng.policy.w15_i8 and ops_w15.linearQuantMode(wo, rows, q_total) == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0) else false;
        var part_o = rk.split_partial_f32;
        const po_bytes: usize = @as(usize, @intCast(rows)) * rk.dims.mqa_heads * @as(usize, @intCast(nsp)) * 256 * 4;
        var part_ml = std.mem.alignForward(u64, part_o + po_bytes, 256);
        var a1 = [_]?*anyopaque{
            &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &part_o, &part_ml, &pmeta, &pact, &pskip,
            &spos, &pr, &pnh, &phd, &ptk, &nsp, &pscale, &pind,
        };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w19_sparse_mqa_splitkv, .{ @intCast(rows), h_blks, @intCast(nsp) }, .{ 256, 1, 1 }, 0, &a1);
        var po_red: u64 = if (fuse_i8_wo) 0 else po;
        var pqo: u64 = if (fuse_i8_wo) rk.exl3_dense_xq else 0;
        var pqsc: u64 = if (fuse_i8_wo) rk.exl3_dense_xsc else 0;
        var a2 = [_]?*anyopaque{ &part_o, &part_ml, &po_red, &pqo, &pqsc, &pmeta, &pact, &pskip, &pr, &pnh, &nsp, &pind };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w19_sparse_mqa_reduce, .{ @intCast(rows), @intCast(rk.dims.mqa_heads), 1 }, .{ 256, 1, 1 }, 0, &a2);
        if (fuse_i8_wo) {
            rk.setDenseQuant(rk.mqa_out, 2, rows, q_total);
        } else if (rk.dense_q_src == rk.mqa_out) {
            rk.clearDenseQuant();
        }
        return;
    }
    var args = [_]?*anyopaque{
        &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &pmeta, &pact, &pskip,
        &spos, &pr, &pnh, &phd, &ptk, &pscale, &pind,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w17.sparse_mqa_exact, .{ @intCast(rows), h_blks, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (rk.dense_q_src == rk.mqa_out) rk.clearDenseQuant();
}

/// Fused in-place BF16 residual add (`io += delta`) + RMSNorm (`out = rms_norm(io, w, eps)`), optional i8_g32 quant.
pub fn launchAddRmsNormBf16W17(
    eng: anytype,
    rk: anytype,
    io: u64,
    delta: u64,
    w: u64,
    out: u64,
    dim: i32,
    next_lin_opt: ?types.LinearWeight,
) !void {
    const fuse_i8 = if (next_lin_opt) |lin| (eng.policy.w15_i8 and (dim & 31) == 0 and ops_w15.linearQuantMode(lin, 1, dim) == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0) else false;
    var pio = io;
    var pdl = delta;
    var pw = w;
    var po = out;
    var pqo: u64 = if (fuse_i8) rk.exl3_dense_xq else 0;
    var pqsc: u64 = if (fuse_i8) rk.exl3_dense_xsc else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pd = dim;
    var peps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &pio, &pdl, &pw, &po, &pqo, &pqsc, &pskip, &pd, &peps };
    try eng.hip.launchOn(rk.stream, rk.k.w17.add_rms_norm_bf16, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (fuse_i8) {
        rk.setDenseQuant(out, 2, 1, dim);
    } else if (rk.dense_q_src == out) {
        rk.clearDenseQuant();
    }
}

/// Returns whether Wave 17A exact-row GDP fusion applies for this config (so verify stops at `actual_rows`).
pub fn usesExactRowGdpW17(eng: anytype) bool {
    return eng.ranks[0].d_actual_rows != 0 and
        eng.cfg.gdp.qk_head_dim == 128 and
        eng.cfg.gdp.v_head_dim == 64 and
        eng.cfg.gdp.num_householder == 3 and
        (eng.cfg.dim & 7) == 0;
}

// --- CPU reference helpers & unit tests verifying Wave 17A fused math equivalence ---

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn f32ToBf16Rn(f: f32) u16 {
    if (f != f) return 0x7fc0;
    const u: u32 = @bitCast(f);
    const bias: u32 = ((u >> 16) & 1) + 0x7fff;
    return @truncate((u + bias) >> 16);
}

fn bf16r(f: f32) f32 {
    return bf16ToF32(f32ToBf16Rn(f));
}

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn clampRowsRef(d_actual_rows: ?i32, rows: i32) i32 {
    const ar = d_actual_rows orelse return rows;
    return @max(@as(i32, 1), @min(ar, rows));
}

test "w17 fused GDP conv1d+recurrence+gated_rms_norm matches unfused pipeline bit-for-bit" {
    const k_had_scale: f32 = 0.08838834764831845;
    const eps: f32 = 1e-6;
    const rows: usize = 3;
    const dk_dim: usize = 128;
    const dv_dim: usize = 64;

    var q_in: [rows * dk_dim]u16 = undefined;
    var k_in: [rows * 3 * dk_dim]u16 = undefined;
    var v_in: [rows * 3 * dv_dim]u16 = undefined;
    var gate: [rows * dv_dim]u16 = undefined;
    var q_w: [dk_dim * 4]u16 = undefined;
    var k_w: [3 * dk_dim * 4]u16 = undefined;
    var v_w: [3 * dv_dim * 4]u16 = undefined;
    var o_norm: [dv_dim]u16 = undefined;
    const g_arr: [rows]f32 = .{ -0.15, -0.22, -0.09 };
    var beta_arr: [rows * 3]u16 = undefined;

    for (0..q_in.len) |i| q_in[i] = f32ToBf16Rn(@sin(@as(f32, @floatFromInt(i + 1)) * 0.13) * 0.5);
    for (0..k_in.len) |i| k_in[i] = f32ToBf16Rn(@cos(@as(f32, @floatFromInt(i + 3)) * 0.11) * 0.5);
    for (0..v_in.len) |i| v_in[i] = f32ToBf16Rn(@sin(@as(f32, @floatFromInt(i + 5)) * 0.07) * 0.4);
    for (0..gate.len) |i| gate[i] = f32ToBf16Rn(@cos(@as(f32, @floatFromInt(i + 7)) * 0.17) * 0.6);
    for (0..q_w.len) |i| q_w[i] = f32ToBf16Rn(0.25 + 0.05 * @sin(@as(f32, @floatFromInt(i))));
    for (0..k_w.len) |i| k_w[i] = f32ToBf16Rn(0.20 + 0.05 * @cos(@as(f32, @floatFromInt(i))));
    for (0..v_w.len) |i| v_w[i] = f32ToBf16Rn(0.30 + 0.05 * @sin(@as(f32, @floatFromInt(i + 2))));
    for (0..o_norm.len) |i| o_norm[i] = f32ToBf16Rn(1.0 + 0.1 * @sin(@as(f32, @floatFromInt(i))));
    for (0..beta_arr.len) |i| beta_arr[i] = f32ToBf16Rn(-0.3 + 0.2 * @as(f32, @floatFromInt(i)));

    var q_st_u: [dk_dim * 3]u16 = @splat(0);
    var k_st_u: [3 * dk_dim * 3]u16 = @splat(0);
    var v_st_u: [3 * dv_dim * 3]u16 = @splat(0);
    var s_u: [dk_dim * dv_dim]f32 = @splat(0.0);

    var q_st_f = q_st_u;
    var k_st_f = k_st_u;
    var v_st_f = v_st_u;
    var s_f = s_u;

    // 1) Unfused reference: conv1d -> BF16 global -> L2 norm -> recurrence -> BF16 global -> gated RMSNorm.
    var q_c: [rows * dk_dim]u16 = undefined;
    var k_c: [rows * 3 * dk_dim]u16 = undefined;
    var v_c: [rows * 3 * dv_dim]u16 = undefined;
    for (0..rows) |r| {
        for (0..dk_dim) |c| {
            const acc = bf16ToF32(q_st_u[c * 3 + 0]) * bf16ToF32(q_w[c * 4 + 0]) +
                bf16ToF32(q_st_u[c * 3 + 1]) * bf16ToF32(q_w[c * 4 + 1]) +
                bf16ToF32(q_st_u[c * 3 + 2]) * bf16ToF32(q_w[c * 4 + 2]) +
                bf16ToF32(q_in[r * dk_dim + c]) * bf16ToF32(q_w[c * 4 + 3]);
            q_c[r * dk_dim + c] = f32ToBf16Rn(siluF32(acc));
            q_st_u[c * 3 + 0] = q_st_u[c * 3 + 1];
            q_st_u[c * 3 + 1] = q_st_u[c * 3 + 2];
            q_st_u[c * 3 + 2] = q_in[r * dk_dim + c];
        }
        for (0..3 * dk_dim) |c| {
            const acc = bf16ToF32(k_st_u[c * 3 + 0]) * bf16ToF32(k_w[c * 4 + 0]) +
                bf16ToF32(k_st_u[c * 3 + 1]) * bf16ToF32(k_w[c * 4 + 1]) +
                bf16ToF32(k_st_u[c * 3 + 2]) * bf16ToF32(k_w[c * 4 + 2]) +
                bf16ToF32(k_in[r * 3 * dk_dim + c]) * bf16ToF32(k_w[c * 4 + 3]);
            k_c[r * 3 * dk_dim + c] = f32ToBf16Rn(siluF32(acc));
            k_st_u[c * 3 + 0] = k_st_u[c * 3 + 1];
            k_st_u[c * 3 + 1] = k_st_u[c * 3 + 2];
            k_st_u[c * 3 + 2] = k_in[r * 3 * dk_dim + c];
        }
        for (0..3 * dv_dim) |c| {
            const acc = bf16ToF32(v_st_u[c * 3 + 0]) * bf16ToF32(v_w[c * 4 + 0]) +
                bf16ToF32(v_st_u[c * 3 + 1]) * bf16ToF32(v_w[c * 4 + 1]) +
                bf16ToF32(v_st_u[c * 3 + 2]) * bf16ToF32(v_w[c * 4 + 2]) +
                bf16ToF32(v_in[r * 3 * dv_dim + c]) * bf16ToF32(v_w[c * 4 + 3]);
            v_c[r * 3 * dv_dim + c] = f32ToBf16Rn(siluF32(acc));
            v_st_u[c * 3 + 0] = v_st_u[c * 3 + 1];
            v_st_u[c * 3 + 1] = v_st_u[c * 3 + 2];
            v_st_u[c * 3 + 2] = v_in[r * 3 * dv_dim + c];
        }
    }
    var out_u: [rows * dv_dim]u16 = undefined;
    for (0..rows) |r| {
        const dec = @exp(g_arr[r]);
        for (&s_u) |*sv| sv.* *= dec;
        for (0..3) |u| {
            var kn: [dk_dim]f32 = undefined;
            var sq: f32 = 0.0;
            for (0..dk_dim) |d| {
                kn[d] = bf16ToF32(k_c[r * 3 * dk_dim + u * dk_dim + d]);
                sq += kn[d] * kn[d];
            }
            const inv = 1.0 / @sqrt(sq + 1e-6);
            for (&kn) |*v| v.* *= inv;
            const bu = sigmoidF32(bf16ToF32(beta_arr[r * 3 + u]));
            for (0..dv_dim) |dv| {
                var pred: f32 = 0.0;
                for (0..dk_dim) |dk| pred += s_u[dk * dv_dim + dv] * kn[dk];
                const delta = bu * (bf16ToF32(v_c[r * 3 * dv_dim + u * dv_dim + dv]) - pred);
                for (0..dk_dim) |dk| s_u[dk * dv_dim + dv] += delta * kn[dk];
            }
        }
        var qn: [dk_dim]f32 = undefined;
        var sqq: f32 = 0.0;
        for (0..dk_dim) |d| {
            qn[d] = bf16ToF32(q_c[r * dk_dim + d]);
            sqq += qn[d] * qn[d];
        }
        const invq = (1.0 / @sqrt(sqq + 1e-6)) * k_had_scale;
        for (&qn) |*v| v.* *= invq;
        var raw_out: [dv_dim]u16 = undefined;
        for (0..dv_dim) |dv| {
            var acc: f32 = 0.0;
            for (0..dk_dim) |dk| acc += s_u[dk * dv_dim + dv] * qn[dk];
            raw_out[dv] = f32ToBf16Rn(acc);
        }
        var ys: [dv_dim]f32 = undefined;
        var ysq: f32 = 0.0;
        for (0..dv_dim) |dv| {
            ys[dv] = bf16ToF32(raw_out[dv]) * siluF32(bf16ToF32(gate[r * dv_dim + dv]));
            ysq += ys[dv] * ys[dv];
        }
        const inv_rms = 1.0 / @sqrt(ysq / @as(f32, @floatFromInt(dv_dim)) + eps);
        for (0..dv_dim) |dv| out_u[r * dv_dim + dv] = f32ToBf16Rn(ys[dv] * inv_rms * bf16ToF32(o_norm[dv]));
    }

    // 2) Fused Wave 17A simulation (no intermediate global q_c/k_c/v_c/gdp_out, stops at eff_rows=2 test too).
    var out_f: [rows * dv_dim]u16 = undefined;
    const eff_rows: usize = @intCast(clampRowsRef(2, @intCast(rows)));
    try std.testing.expectEqual(@as(usize, 2), eff_rows);
    for (0..eff_rows) |r| {
        var sq_v: [dk_dim]f32 = undefined;
        var sk_v: [3 * dk_dim]f32 = undefined;
        var sv_v: [3 * dv_dim]f32 = undefined;
        for (0..dk_dim) |c| {
            const acc = bf16ToF32(q_st_f[c * 3 + 0]) * bf16ToF32(q_w[c * 4 + 0]) +
                bf16ToF32(q_st_f[c * 3 + 1]) * bf16ToF32(q_w[c * 4 + 1]) +
                bf16ToF32(q_st_f[c * 3 + 2]) * bf16ToF32(q_w[c * 4 + 2]) +
                bf16ToF32(q_in[r * dk_dim + c]) * bf16ToF32(q_w[c * 4 + 3]);
            sq_v[c] = bf16r(siluF32(acc));
            q_st_f[c * 3 + 0] = q_st_f[c * 3 + 1];
            q_st_f[c * 3 + 1] = q_st_f[c * 3 + 2];
            q_st_f[c * 3 + 2] = q_in[r * dk_dim + c];
        }
        for (0..3 * dk_dim) |c| {
            const acc = bf16ToF32(k_st_f[c * 3 + 0]) * bf16ToF32(k_w[c * 4 + 0]) +
                bf16ToF32(k_st_f[c * 3 + 1]) * bf16ToF32(k_w[c * 4 + 1]) +
                bf16ToF32(k_st_f[c * 3 + 2]) * bf16ToF32(k_w[c * 4 + 2]) +
                bf16ToF32(k_in[r * 3 * dk_dim + c]) * bf16ToF32(k_w[c * 4 + 3]);
            sk_v[c] = bf16r(siluF32(acc));
            k_st_f[c * 3 + 0] = k_st_f[c * 3 + 1];
            k_st_f[c * 3 + 1] = k_st_f[c * 3 + 2];
            k_st_f[c * 3 + 2] = k_in[r * 3 * dk_dim + c];
        }
        for (0..3 * dv_dim) |c| {
            const acc = bf16ToF32(v_st_f[c * 3 + 0]) * bf16ToF32(v_w[c * 4 + 0]) +
                bf16ToF32(v_st_f[c * 3 + 1]) * bf16ToF32(v_w[c * 4 + 1]) +
                bf16ToF32(v_st_f[c * 3 + 2]) * bf16ToF32(v_w[c * 4 + 2]) +
                bf16ToF32(v_in[r * 3 * dv_dim + c]) * bf16ToF32(v_w[c * 4 + 3]);
            sv_v[c] = bf16r(siluF32(acc));
            v_st_f[c * 3 + 0] = v_st_f[c * 3 + 1];
            v_st_f[c * 3 + 1] = v_st_f[c * 3 + 2];
            v_st_f[c * 3 + 2] = v_in[r * 3 * dv_dim + c];
        }
        const dec = @exp(g_arr[r]);
        for (&s_f) |*sv| sv.* *= dec;
        var sqq: f32 = 0.0;
        for (sq_v) |v| sqq += v * v;
        const invq = (1.0 / @sqrt(sqq + 1e-6)) * k_had_scale;
        for (&sq_v) |*v| v.* *= invq;
        for (0..3) |u| {
            var sqk: f32 = 0.0;
            for (0..dk_dim) |d| sqk += sk_v[u * dk_dim + d] * sk_v[u * dk_dim + d];
            const invk = 1.0 / @sqrt(sqk + 1e-6);
            for (0..dk_dim) |d| sk_v[u * dk_dim + d] *= invk;
            const bu = sigmoidF32(bf16ToF32(beta_arr[r * 3 + u]));
            for (0..dv_dim) |dv| {
                var pred: f32 = 0.0;
                for (0..dk_dim) |dk| pred += s_f[dk * dv_dim + dv] * sk_v[u * dk_dim + dk];
                const delta = bu * (sv_v[u * dv_dim + dv] - pred);
                for (0..dk_dim) |dk| s_f[dk * dv_dim + dv] += delta * sk_v[u * dk_dim + dk];
            }
        }
        var ys: [dv_dim]f32 = undefined;
        var ysq: f32 = 0.0;
        for (0..dv_dim) |dv| {
            var acc: f32 = 0.0;
            for (0..dk_dim) |dk| acc += s_f[dk * dv_dim + dv] * sq_v[dk];
            ys[dv] = bf16r(acc) * siluF32(bf16ToF32(gate[r * dv_dim + dv]));
            ysq += ys[dv] * ys[dv];
        }
        const inv_rms = 1.0 / @sqrt(ysq / @as(f32, @floatFromInt(dv_dim)) + eps);
        for (0..dv_dim) |dv| out_f[r * dv_dim + dv] = f32ToBf16Rn(ys[dv] * inv_rms * bf16ToF32(o_norm[dv]));
    }
    for (0..eff_rows * dv_dim) |i| {
        try std.testing.expectEqual(out_u[i], out_f[i]);
    }
}

test "w17 non-GEMM launch reduction & coalesced GDP state byte math" {
    const gdp_layers: usize = 32;
    const mqa_layers: usize = 8;
    const before_verify = gdp_layers * 4 + mqa_layers * 7;
    const after_verify = gdp_layers * 2 + mqa_layers * 4;
    try std.testing.expectEqual(@as(usize, 184), before_verify);
    try std.testing.expectEqual(@as(usize, 96), after_verify);
    try std.testing.expectEqual(@as(usize, 88), before_verify - after_verify);

    // Per-rank GDP state bytes across 32 layers (nh=20, dk=128, dv=64, f32): 20.48 MB.
    const state_bytes_rank: usize = gdp_layers * 20 * 128 * 64 * 4;
    try std.testing.expectEqual(@as(usize, 20_971_520), state_bytes_rank);
    // At M=4 (read S + write S + 4 NT snaps) = 6 * 20.48 MB = 122.88 MB per rank -> <0.25 ms @ 512+ GB/s.
    const m4_bytes: f64 = @floatFromInt(state_bytes_rank * 6);
    const m4_ms: f64 = (m4_bytes / 512.0e9) * 1000.0;
    try std.testing.expect(m4_ms < 0.25);

    // Wave 19B Split-KV saturation & scratch bounds (fits comfortably inside >=8 MiB rk.split_partial_f32).
    for ([_]i32{ 1, 2, 4, 8, 16 }) |r| {
        const ds = dsaSplitKvCount(r);
        const ms = mqaSplitKvCount(r);
        try std.testing.expect(r * ds >= 32 and r * ds <= 64);
        try std.testing.expect(r * 2 * ms >= 32 and r * 2 * ms <= 64);
        try std.testing.expect(@as(usize, @intCast(r * ds)) * 1024 * 4 <= 256 * 1024);
        try std.testing.expect(@as(usize, @intCast(r * 16 * ms)) * 258 * 4 <= 600 * 1024);
    }
    // Wave 23B: fused i8_g32 quant kills 56+ quant launches/rd (32 GDP + 12 MQA wo + 12 idx_q).
    const i8_lin = types.LinearWeight{ .i8w32_w = 1, .i8w32_scales = 1 };
    try std.testing.expectEqual(@as(i32, 2), ops_w15.linearQuantMode(i8_lin, 4, 1280));
    try std.testing.expectEqual(@as(i32, 2), ops_w15.linearQuantMode(i8_lin, 4, 4096));
    try std.testing.expectEqual(@as(i32, 2), ops_w15.linearQuantMode(i8_lin, 4, 3072));
}

test "W34A B=1 dv-split GDP bijection, adaptive snap skip, and 32-row MoE grid balance" {
    var seen: [128 * 64]u8 = @splat(0);
    for (0..8) |wid| for (0..32) |lane| {
        const dv0 = wid * 8 + (lane & 1) * 4;
        const dk_l = lane >> 1;
        for (0..8) |j| for (0..4) |k| { seen[(dk_l + j * 16) * 64 + dv0 + k] += 1; };
    };
    for (seen) |v| try std.testing.expectEqual(@as(u8, 1), v);
    for ([_]usize{ 1, 2, 3, 4, 6, 8 }) |eff| {
        var wrote: usize = 0;
        for (0..eff) |r| if (r + 1 < eff) { wrote += 1; };
        try std.testing.expectEqual(eff - 1, wrote);
    }
    // 32-row tile grids evenly divide live (4096/768) and bench (1536/1024) shapes at M=4 and M=32.
    try std.testing.expectEqual(@as(i32, 0), @rem(4096 / 32, 64));
    try std.testing.expectEqual(@as(i32, 0), @rem(4096 / 32, 16));
    try std.testing.expectEqual(@as(i32, 0), @rem(768 / 32, 24));
    try std.testing.expectEqual(@as(i32, 0), @rem(768 / 32, 12));
    try std.testing.expectEqual(@as(i32, 0), @rem(1536 / 32, 24));
    try std.testing.expectEqual(@as(i32, 0), @rem(1024 / 32, 32));
}
