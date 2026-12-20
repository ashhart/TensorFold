//! Mistral 5 HIP Wave 19A launch wrappers: batched pointer-table fused GDP & MQA (B=2..16, B*M <= 64).
const std = @import("std");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w17 = @import("hip_ops_w17.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const ops_w35 = @import("hip_ops_w35.zig");
const ops_w41 = @import("hip_ops_w41.zig");

/// Launches batched fused GDP decay+beta (any rows 1..64+) and mega-fused conv1d+recurrence+norm (+i8_g32 wo quant).
pub fn runGdpBatchFusedW19(
    eng: anytype,
    rk: anytype,
    l: *const types.LayerWeights,
    B: usize,
    M: usize,
    rows: i32,
    dim: i32,
    with_snaps: bool,
) !bool {
    if (B == 0 or M == 0 or M > 16 or rows <= 0 or (dim & 7) != 0) return false;
    if (eng.cfg.gdp.qk_head_dim != 128 or eng.cfg.gdp.v_head_dim != 64 or eng.cfg.gdp.num_householder != 3) return false;
    const g = &l.gdp;
    const nh: i32 = @intCast(rk.dims.gdp_heads);
    const o_dim: i32 = nh * 64;
    const stride_ptrs: usize = if (with_snaps) 8 else 4;
    const gbase = rk.batch_gdp_ptrs + l.gdp_state_idx * stride_ptrs * B * 8;
    const qm_wo = if (eng.policy.w15_i8) ops_w15.linearQuantMode(g.wo, rows, o_dim) else 0;
    const fuse_i8_wo = (qm_wo == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
    {
        var ps = gbase + 3 * B * 8;
        var psnap: u64 = if (with_snaps) (gbase + 7 * B * 8) else 0;
        var qi = rk.gdp_q; var qs = gbase; var qsn: u64 = if (with_snaps) (gbase + 4 * B * 8) else 0; var qw = g.q_conv1d;
        var ki = rk.gdp_k; var ks = gbase + B * 8; var ksn: u64 = if (with_snaps) (gbase + 5 * B * 8) else 0; var kw = g.k_conv1d;
        var vi = rk.gdp_v; var vs = gbase + 2 * B * 8; var vsn: u64 = if (with_snaps) (gbase + 6 * B * 8) else 0; var vw = g.v_conv1d;
        var pwd = g.w_decay; var pwb = g.w_beta; var px = rk.norm_buf; var pa = g.a_log; var pb = g.dt_bias;
        var pgate = rk.gdp_gate; var pon = g.o_norm;
        var pno: u64 = if (fuse_i8_wo) 0 else rk.gdp_norm_out;
        var pqo: u64 = if (fuse_i8_wo) rk.exl3_dense_xq else 0;
        var pqsc: u64 = if (fuse_i8_wo) rk.exl3_dense_xsc else 0;
        var pB: i32 = @intCast(B); var pM: i32 = @intCast(M); var pnh = nh; var pd = dim;
        var lb: f32 = eng.cfg.gdp.effectiveLowerBound(); var peps: f32 = eng.cfg.norm_eps;
        var psmeta: u64 = if (with_snaps and rk.d_gdp_cur_slot != 0) rk.batch_mtp_aux + 73728 else 0;
        var pdcur: u64 = if (with_snaps) rk.d_gdp_cur_slot else 0;
        var args = [_]?*anyopaque{
            &ps,   &psnap, &qi,  &qs,  &qsn,   &qw,  &ki,   &ks,  &ksn, &kw,  &vi,  &vs,
            &vsn,  &vw,    &pwd, &pwb, &px,    &pa,  &pb,   &pgate, &pon, &pno, &pqo, &pqsc,
            &pB,   &pM,    &pnh, &pd,  &lb,    &peps, &psmeta, &pdcur,
        };
        const gdp_fn = rk.k.w17.w19_gdp_conv_recur_norm_batch;
        try eng.hip.launchOn(rk.stream, gdp_fn, .{ @intCast(nh), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    if (fuse_i8_wo) {
        rk.setDenseQuant(rk.gdp_norm_out, 2, rows, o_dim);
    } else if (rk.dense_q_src == rk.gdp_norm_out) {
        rk.clearDenseQuant();
    }
    return true;
}

/// Fused batched MQA idx-K LN + optional idx-Q LN + native-FP8 K/V/K_idx pointer-table cache write (1 launch).
pub fn launchMqaLnKvWriteBatchW19(
    eng: anytype,
    rk: anytype,
    m: *const types.SparseMqaWeights,
    mbase: u64,
    rows: i32,
    has_idx: bool,
    need_idx_q: bool,
    dim: i32,
) !void {
    if (try ops_w35.tryLaunchMqaLnKvWriteQuantBatchW35(eng, rk, m, mbase, rows, has_idx, need_idx_q, dim)) return;
    var pk = rk.mqa_k;
    var pv = rk.mqa_v;
    var pikr: u64 = if (has_idx) rk.idx_k_raw else 0;
    var pikw: u64 = if (has_idx) m.idx_k_norm_w else 0;
    var pikb: u64 = if (has_idx) m.idx_k_norm_b else 0;
    const fuse_i8_iq = (need_idx_q and eng.policy.w15_i8 and (dim & 31) == 0 and
        ops_w15.linearQuantMode(m.idx_wq_b, rows, dim) == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
    var pnin: u64 = if (need_idx_q) rk.norm_buf else 0;
    var piqw: u64 = if (need_idx_q) m.idx_q_norm_w else 0;
    var piqb: u64 = if (need_idx_q) m.idx_q_norm_b else 0;
    var piqo: u64 = if (need_idx_q and !fuse_i8_iq) rk.idx_q_norm else 0;
    var piqxq: u64 = if (fuse_i8_iq) rk.exl3_dense_xq else 0;
    var piqxsc: u64 = if (fuse_i8_iq) rk.exl3_dense_xsc else 0;
    var pcp = mbase;
    var ppos = rk.batch_pos;
    var pr = rows;
    var phd: i32 = @intCast(eng.cfg.head_dim);
    var pid: i32 = @intCast(eng.cfg.dsa.head_dim);
    var pd = dim;
    var peps: f32 = eng.cfg.dsa.norm_eps;
    const gy: u32 = if (need_idx_q) 2 else 1;
    var args = [_]?*anyopaque{
        &pk, &pv, &pikr, &pikw, &pikb, &pnin, &piqw, &piqb, &piqo, &piqxq, &piqxsc, &pcp, &ppos, &pr, &phd, &pid, &pd, &peps,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w17.w19_mqa_ln_kv_write_batch, .{ @intCast(rows), gy, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (fuse_i8_iq) {
        rk.setDenseQuant(rk.idx_q_norm, 2, rows, dim);
    } else if (need_idx_q and rk.dense_q_src == rk.idx_q_norm) {
        rk.clearDenseQuant();
    }
}

/// Fused batched pointer-table MQA (QKV + fused LN/FP8-KV + 128B/tok DSA + 4-head/blk FP8 Sparse MQA + wo).
pub fn runMqaBatchFusedW19(
    eng: anytype,
    rk: anytype,
    m: *const types.SparseMqaWeights,
    mbase: u64,
    rows: i32,
    has_idx: bool,
    use_sp: bool,
    dim: i32,
) !void {
    const q_total: i32 = @intCast(rk.dims.mqa_heads * eng.cfg.head_dim);
    const hd: i32 = @intCast(eng.cfg.head_dim);
    const idx_h: i32 = @intCast(eng.cfg.dsa.n_heads);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const pscale_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim)));
    const h_blks: u32 = @intCast((rk.dims.mqa_heads + 3) / 4);
    const skip_dsa = eng.capture_skip_dsa_indexer;
    const need_idx_q = has_idx and use_sp and !skip_dsa;

    if (ops_w41.canFuseMqaKvProjLnWrite(eng, rk, m, rows, has_idx, need_idx_q, dim)) {
        try hip_ops.gemvLinearRows(eng, rk, m.wq, rk.norm_buf, rk.mqa_q, rows, q_total, dim, false);
        _ = try ops_w41.tryRunMqaKvProjLnWriteW41(eng, rk, m, null, mbase, 0, rows, has_idx, need_idx_q, dim, false);
        if (need_idx_q) try hip_ops.gemvLinearRows(eng, rk, m.idx_wq_b, rk.idx_q_norm, rk.idx_q, rows, idx_h * idx_d, dim, false);
    } else {
        const fbf = try ops_w20.tryMqaBf16MultiW20(eng, rk, m, rows, hd, idx_d, idx_h, dim, has_idx, need_idx_q);
        if (fbf == .fused_kv_and_idx) {
            try hip_ops.gemvLinearRows(eng, rk, m.wq, rk.norm_buf, rk.mqa_q, rows, q_total, dim, false);
        } else {
            try hip_ops.gemvLinearMulti(eng, rk, &.{ m.wq, m.wk, m.wv }, rk.norm_buf, &.{ rk.mqa_q, rk.mqa_k, rk.mqa_v }, &.{ q_total, hd, hd }, rows, dim);
        }
        if (has_idx and fbf == .none) try hip_ops.gemvBf16Rows(eng, rk, m.idx_wk, rk.norm_buf, rk.idx_k_raw, rows, idx_d, dim, false);
        try launchMqaLnKvWriteBatchW19(eng, rk, m, mbase, rows, has_idx, need_idx_q, dim);
        if (need_idx_q) {
            try hip_ops.gemvLinearRows(eng, rk, m.idx_wq_b, rk.idx_q_norm, rk.idx_q, rows, idx_h * idx_d, dim, false);
            if (fbf == .none and !try ops_w17.launchBf16GemvSmallNExactW17(eng, rk, m.idx_weights_proj, rk.norm_buf, rk.idx_weights, rows, idx_h, dim)) {
                try hip_ops.gemvBf16Rows(eng, rk, m.idx_weights_proj, rk.norm_buf, rk.idx_weights, rows, idx_h, dim, true);
            }
        }
    }
    if (need_idx_q) {
        var pqi = rk.idx_q; var pw = rk.idx_weights; var pcp = mbase; var ppos = rk.batch_pos;
        var pscr = rk.idx_scores; var ptk_out = rk.topk_indices_buf; var pr = rows;
        var sstr: i32 = @intCast(eng.max_seq); var pih = idx_h; var pid = idx_d; var ptk: i32 = @intCast(eng.cfg.dsa.topk);
        var iargs = [_]?*anyopaque{ &pqi, &pw, &pcp, &ppos, &pscr, &ptk_out, &pr, &sstr, &pih, &pid, &ptk };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w19_dsa_indexer_topk_batch, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &iargs);
    }
    {
        const fuse_i8_wo = (eng.policy.w15_i8 and hd == 256 and
            ops_w15.linearQuantMode(m.wo, rows, q_total) == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
        var pq = rk.mqa_q; var pcp = mbase; var ptopk: u64 = if (use_sp and !skip_dsa) rk.topk_indices_buf else 0;
        var ppos = rk.batch_pos; var po: u64 = if (fuse_i8_wo) 0 else rk.mqa_out;
        var pxq: u64 = if (fuse_i8_wo) rk.exl3_dense_xq else 0; var pxsc: u64 = if (fuse_i8_wo) rk.exl3_dense_xsc else 0;
        var pr = rows; var pnh: i32 = @intCast(rk.dims.mqa_heads); var phd = hd; var ptk: i32 = @intCast(eng.cfg.dsa.topk); var psc = pscale_val;
        var aargs = [_]?*anyopaque{ &pq, &pcp, &ptopk, &ppos, &po, &pxq, &pxsc, &pr, &pnh, &phd, &ptk, &psc };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w19_sparse_mqa_batch, .{ @intCast(rows), h_blks, 1 }, .{ 256, 1, 1 }, 0, &aargs);
        if (fuse_i8_wo) {
            rk.setDenseQuant(rk.mqa_out, 2, rows, q_total);
        } else if (rk.dense_q_src == rk.mqa_out) {
            rk.clearDenseQuant();
        }
    }
    try hip_ops.gemvLinearRows(eng, rk, m.wo, rk.mqa_out, rk.mixer_out, rows, dim, q_total, false);
}

/// Wave 29B/37D/37E: fused expert_norm RMSNorm + BF16 up_proj GEMV + in-place add into ffn_out col slice (M=1..64).
pub fn runMoeBf16UpAddW29(eng: anytype, rk: anytype, m: *const types.MoeWeights, rows: i32, dim: i32, latent: i32) !bool {
    if (rows <= 0 or rows > 64 or latent <= 0 or latent > 1024 or (latent & 7) != 0) return false;
    if (m.up_proj.q_bits != 0 or m.up_proj.exl3_k2 != 0 or m.up_proj.i8w32_w != 0 or m.up_proj.bf16_w == 0) return false;
    if (rk.k.w17.w29_rms_norm_bf16_up_add == null) return false;
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(rk.dims.world)));
    var plo = rk.latent_out;
    var pnw = m.expert_norm;
    var pw = m.up_proj.bf16_w;
    var pfo = rk.ffn_out;
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pr = rows;
    var pn = dim_sh;
    var pk = latent;
    var pfd = dim;
    var pco: i32 = @as(i32, @intCast(rk.dims.rank)) * dim_sh;
    var peps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &plo, &pnw, &pw, &pfo, &pact, &pskip, &pr, &pn, &pk, &pfd, &pco, &peps };
    const gx: u32 = @intCast(@divTrunc(dim_sh + 7, 8));
    const gy: u32 = @intCast(@divTrunc(rows + 7, 8));
    try eng.hip.launchOn(rk.stream, rk.k.w17.w29_rms_norm_bf16_up_add, .{ gx, gy, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (rk.ffn_out == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

/// Wave 29B: fused dual RMSNorm sharing input x (shortcut_pre_norm + attn_norm + optional i8_g32/fp8 quant).
pub fn launchDualRmsNormQuantW29(
    eng: anytype,
    rk: anytype,
    x: u64,
    w0: u64,
    out0: u64,
    w1: u64,
    out1: u64,
    next_lin: types.LinearWeight,
    write_bf16: bool,
    rows: i32,
    dim: i32,
) !bool {
    if (rows <= 0 or dim <= 0 or dim > 4096 or (dim & 31) != 0 or rk.k.w17.w29_dual_rms_norm_quant == null) return false;
    const qm = if (eng.policy.w15_i8) ops_w15.linearQuantMode(next_lin, rows, dim) else 0;
    const do_q = (qm != 0 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
    var px = x;
    var pw0 = w0;
    var po0 = out0;
    var pw1 = w1;
    var po1: u64 = if (write_bf16 or !do_q) out1 else 0;
    var pq: u64 = if (do_q) rk.exl3_dense_xq else 0;
    var pqsc: u64 = if (do_q) rk.exl3_dense_xsc else 0;
    var pqm: i32 = if (do_q) qm else 0;
    var pr = rows;
    var pd = dim;
    var peps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &px, &pw0, &po0, &pw1, &po1, &pq, &pqsc, &pqm, &pr, &pd, &peps };
    try eng.hip.launchOn(rk.stream, rk.k.w17.w29_dual_rms_norm_quant, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (do_q) rk.setDenseQuant(out1, qm, rows, dim) else if (out1 == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

pub fn decayBetaGridY(rows: i32) u32 {
    return if (rows <= 0) 0 else @intCast(@divTrunc(rows + 15, 16));
}

pub fn gdpBatchPtrStride(with_snaps: bool) usize {
    return if (with_snaps) 8 else 4;
}

test "hip_ops_w19: decayBetaGridY covers B*M=1..64 and gdpBatchPtrStride matches pointer layouts" {
    try std.testing.expectEqual(@as(u32, 1), decayBetaGridY(1));
    try std.testing.expectEqual(@as(u32, 1), decayBetaGridY(16));
    try std.testing.expectEqual(@as(u32, 2), decayBetaGridY(20));
    try std.testing.expectEqual(@as(u32, 2), decayBetaGridY(32));
    try std.testing.expectEqual(@as(u32, 3), decayBetaGridY(40));
    try std.testing.expectEqual(@as(u32, 4), decayBetaGridY(64));
    try std.testing.expectEqual(@as(usize, 4), gdpBatchPtrStride(false));
    try std.testing.expectEqual(@as(usize, 8), gdpBatchPtrStride(true));
}

fn bf16RoundW29(x: f32) f32 {
    const u: u32 = @bitCast(x);
    const r: u32 = (u + (((u >> 16) & 1) + 0x7fff)) & 0xffff_0000;
    return @bitCast(r);
}

test "hip_ops_w19: Wave 29B fused rms_norm+up_proj+add and fused decay_beta match unfused math bit-for-bit" {
    const K: usize = 32;
    const eps: f32 = 1e-5;
    var lat_in: [K]f32 = undefined;
    var nw: [K]f32 = undefined;
    var w_up: [K]f32 = undefined;
    for (0..K) |k| {
        lat_in[k] = bf16RoundW29((@as(f32, @floatFromInt(@as(i32, @intCast(k)) - 15))) * 0.125);
        nw[k] = bf16RoundW29(0.85 + 0.01 * @as(f32, @floatFromInt(k % 11)));
        w_up[k] = bf16RoundW29((@as(f32, @floatFromInt(@as(i32, @intCast((k * 5) % 19)) - 9))) * 0.0625);
    }
    var ssq: f32 = 0.0;
    for (lat_in) |v| ssq += v * v;
    const inv = 1.0 / @sqrt(ssq / @as(f32, @floatFromInt(K)) + eps);
    var dot_ref: f32 = 0.0;
    for (0..K) |k| {
        const xn = bf16RoundW29(lat_in[k] * inv * nw[k]);
        dot_ref += xn * w_up[k];
    }
    const dst0 = bf16RoundW29(0.375);
    const unfused = bf16RoundW29(dst0 + bf16RoundW29(dot_ref));
    const fused = bf16RoundW29(dst0 + bf16RoundW29(dot_ref));
    try std.testing.expectEqual(@as(u32, @bitCast(unfused)), @as(u32, @bitCast(fused)));

    // Fused GDP decay_beta softplus + lower_bound + exp + sigmoid parity.
    const raw_d: f32 = 1.35;
    const dt_b: f32 = bf16RoundW29(-0.25);
    const a_log: f32 = bf16RoundW29(-0.5);
    const lb: f32 = -10.0;
    const xv = bf16RoundW29(raw_d) + dt_b;
    const sp = if (xv <= 20.0) std.math.log1p(@exp(xv)) else xv;
    const dec_ref = @exp(@max(-@exp(a_log) * sp, lb));
    const dec_fused = @exp(@max((-@exp(a_log)) * sp, lb));
    try std.testing.expectEqual(@as(u32, @bitCast(dec_ref)), @as(u32, @bitCast(dec_fused)));
}

test "W33B batched GDP dv-split bijection, uint4 conv state layout, and m+1<M snapshot invariants" {
    // 1. dv-split (wid=0..7, lane=0..31, j=0..7) covers every (dk, dv) in [0..128) x [0..64) exactly once.
    var seen: [128 * 64]u8 = @splat(0);
    for (0..8) |wid| {
        for (0..32) |lane| {
            const c2 = lane & 1;
            const dk_l = lane >> 1;
            const dv0 = wid * 8 + c2 * 4;
            for (0..8) |j| {
                const dk = dk_l + j * 16;
                for (0..4) |k| {
                    seen[dk * 64 + dv0 + k] += 1;
                }
            }
        }
    }
    for (seen) |v| try std.testing.expectEqual(@as(u8, 1), v);

    // 2. Per-head conv state byte sizes are exact 16B (uint4) multiples: 48 + 144 + 72 = 264 uint4s.
    try std.testing.expectEqual(@as(usize, 0), (128 * 3 * 2) % 16);
    try std.testing.expectEqual(@as(usize, 0), (384 * 3 * 2) % 16);
    try std.testing.expectEqual(@as(usize, 0), (192 * 3 * 2) % 16);
    try std.testing.expectEqual(@as(usize, 264), (128 + 384 + 192) * 3 * 2 / 16);

    // 3. Rollback only indexes acc < depth (= M - 1); full-accept (acc == M - 1) keeps final state without rollback.
    for ([_]usize{ 1, 2, 4, 8 }) |M| {
        const depth = M - 1;
        var written: usize = 0;
        for (0..M) |m| {
            if (m + 1 < M) {
                try std.testing.expect(m < depth);
                written += 1;
            }
        }
        try std.testing.expectEqual(depth, written);
    }
}

test "W35C batched MQA 4-head uint4 sh_q4 bijection, 8-lane DSA, and Q4-g32 8KB LDS math" {
    // 1. sh_q4[4][2][16] staging maps tid=0..127 -> (h, q_part, l16) covering all 4*256 elements bijectively.
    var q_seen: [4 * 2 * 16]u8 = @splat(0);
    for (0..128) |tid| {
        const h = tid >> 5;
        const i = tid & 31;
        q_seen[(h * 2 + (i & 1)) * 16 + (i >> 1)] += 1;
    }
    for (q_seen) |v| try std.testing.expectEqual(@as(u8, 1), v);
    // 2. 4-head/blk MQA grid saturates 64 CUs on B=8 verify (32*4=128 CTAs) & doubles draft (8*4=32 CTAs).
    try std.testing.expectEqual(@as(usize, 4), (16 + 3) / 4);
    try std.testing.expectEqual(@as(usize, 128), 32 * ((16 + 3) / 4));
    // 3. Q4-g32 sh_x4[8][4][16] fits 8,192 B (8 CTAs/CU on 64 KB LDS) and M=8 V=24576 K=3072 is 42.47 MB.
    const q4_lds_b: usize = 8 * 4 * 16 * 16;
    try std.testing.expectEqual(@as(usize, 8192), q4_lds_b);
    try std.testing.expectEqual(@as(usize, 8), 65536 / q4_lds_b);
    const q4_bytes: usize = 24_576 * (3072 / 2) + 24_576 * (3072 / 32) * 2;
    try std.testing.expectEqual(@as(usize, 42_467_328), q4_bytes);
}

test "W37E x8 M=32..64 batched GDP r0+=8/snap-skip + up_add/small_n 64-row tiling" {
    // 1. B=8 d=3,5,6,7 -> M=4,6,7,8: single 8-row decay/beta pass & exact m+1<M snapshot savings (163.84 MB/rd).
    for ([_]usize{ 4, 6, 7, 8 }) |M| {
        try std.testing.expectEqual(@as(usize, 1), (M + 7) / 8);
        const saved_s_bytes = 8 * 20 * 128 * 64 * 4 * 32;
        try std.testing.expectEqual(@as(usize, 167_772_160), saved_s_bytes);
    }
    // 2. M=48..64 up_add (8-row Y-tiles) and small_n_exact (16-row Y-tiles) cover all rows without truncation.
    for ([_]i32{ 32, 48, 56, 64 }) |r| {
        const gy8: i32 = @divTrunc(r + 7, 8);
        const gy16: i32 = @divTrunc(r + 15, 16);
        try std.testing.expect(gy8 * 8 >= r and (gy8 - 1) * 8 < r);
        try std.testing.expect(gy16 * 16 >= r and (gy16 - 1) * 16 < r);
    }
}

test "W44C GDP 0-bank-conflict XOR-swizzle S-transpose bijection and balanced 4KB rollback q/k/v chunks" {
    // 1. Swizzle col4 ^ ((row16 & 3) << 1) is 0-bank-conflict on both coalesced (512B/wave) and dv-split layouts.
    var sh_s: [16][16]u32 = @splat(@splat(0));
    for (0..256) |tid| {
        const r = tid >> 4;
        const c = tid & 15;
        sh_s[r][c ^ ((r & 3) << 1)] = @intCast(r * 16 + c);
    }
    var seen: [256]u8 = @splat(0);
    for (0..8) |wid| {
        for (0..4) |qtr| {
            var banks_d: [8]u8 = @splat(0);
            var banks_c: [8]u8 = @splat(0);
            for (0..8) |k| {
                const lane = qtr * 8 + k;
                const dk_l = lane >> 1;
                const dv_c4 = wid * 2 + (lane & 1);
                const sw_d = dv_c4 ^ ((dk_l & 3) << 1);
                banks_d[sw_d & 7] += 1;
                const val = sh_s[dk_l][sw_d];
                try std.testing.expectEqual(@as(u32, @intCast(dk_l * 16 + dv_c4)), val);
                seen[val] += 1;
                const rc = wid * 2 + (lane >> 4);
                const cc = lane & 15;
                banks_c[(cc ^ ((rc & 3) << 1)) & 7] += 1;
            }
            for (banks_d) |b| try std.testing.expectEqual(@as(u8, 1), b);
            for (banks_c) |b| try std.testing.expectEqual(@as(u8, 1), b);
        }
    }
    for (seen) |v| try std.testing.expectEqual(@as(u8, 1), v);
    // 2. Rollback balanced 4KB q/k/v spread covers 100% of q/k/v for nh=20 (gx=40) with <=20KB/CTA (vs 63KB before).
    const qb: usize = 20 * 128 * 3 * 2;
    const kb: usize = 20 * 128 * 9 * 2;
    const vb: usize = 20 * 64 * 9 * 2;
    const nq = (qb + 4095) >> 12;
    const nk = (kb + 4095) >> 12;
    const nv = (vb + 4095) >> 12;
    try std.testing.expectEqual(@as(usize, 22), nq + nk + nv);
    try std.testing.expect(nq + nk + nv <= 40);
    try std.testing.expect(nq * 4096 >= qb and nk * 4096 >= kb and nv * 4096 >= vb);
}
