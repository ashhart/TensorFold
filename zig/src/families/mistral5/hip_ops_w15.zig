//! Mistral 5 HIP Wave 15 launch wrappers: native gfx1201 INT8/FP8/MXFP4/EXL3 WMMA & Q2/Q4 MTP GEMV.
const std = @import("std");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w16 = @import("hip_ops_w16.zig");
const ops_w20 = @import("hip_ops_w20.zig");

/// Returns fused dense activation quantization mode: 1 = FP8-row (FP8 or i8w32 M>=256), 2 = INT8-g32, 0 = none.
pub fn linearQuantMode(lin: types.LinearWeight, rows: i32, K: i32) i32 {
    if (rows <= 0 or K < 32 or (K & 31) != 0) return 0;
    if (lin.q_bits != 0 or lin.exl3_k2 != 0 or lin.bf16_w != 0) return 0;
    if (lin.i8w32_w != 0) return if (rows >= 256) 1 else 2;
    if (lin.w != 0 and rows >= 2) return 1;
    return 0;
}

pub fn nextConsumerQuantMode(eng: anytype, rk: anytype, read_li: ?usize, read_kind: u8, rows: i32) i32 {
    if (!eng.policy.w15_i8) return 0;
    const dim: i32 = @intCast(eng.cfg.dim);
    if (dim > 4096 or (dim & 31) != 0 or rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0) return 0;
    return switch (read_kind) {
        1 => blk: {
            const l = &rk.layers[read_li.?];
            if (l.spec.mixer == .gdp) break :blk linearQuantMode(l.gdp.wq, rows, dim);
            if (l.spec.mixer == .sparse_mqa) break :blk linearQuantMode(l.mqa.wq, rows, dim);
            break :blk 0;
        },
        2 => blk: {
            const l = &rk.layers[read_li.?];
            if (l.spec.ffn == .dense_ffn) break :blk linearQuantMode(l.dense_ffn.w1, rows, dim);
            if (l.spec.ffn == .moe) break :blk linearQuantMode(l.moe.shared_w1, rows, dim);
            break :blk 0;
        },
        3 => linearQuantMode(rk.layers[read_li.?].moe.down_proj, rows, dim),
        4 => linearQuantMode(rk.lm_head, rows, dim),
        else => 0,
    };
}

/// Fused wide-residual read + RMSNorm -> BF16 + FP8-row / INT8-g32 quant (exact rows aware).
pub fn wideReadNormForLinear(eng: anytype, rk: anytype, streams: u64, read_logit: u64, norm_w: u64, out: u64, next_lin: types.LinearWeight, write_bf16: bool, rows: i32) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    const qm = if (eng.policy.w15_i8) linearQuantMode(next_lin, rows, dim) else 0;
    const pact: u64 = exactRowsPtr(eng, rk);
    if ((qm != 0 or pact != 0) and dim <= 4096 and (dim & 31) == 0 and (qm == 0 or (rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0))) {
        var pst = streams; var prl = read_logit; var pnw = norm_w;
        var pout: u64 = if (write_bf16 or qm == 0) out else 0;
        var pq: u64 = if (qm != 0) rk.exl3_dense_xq else 0; var pqsc: u64 = if (qm != 0) rk.exl3_dense_xsc else 0;
        var pa = pact; var pqm = qm; var pr = rows; var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
        var pdim = dim; var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &pst, &prl, &pnw, &pout, &pq, &pqsc, &pa, &pqm, &pr, &pnres, &pdim, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.w15.w16_wide_read_rms_norm_quant, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (qm != 0) rk.setDenseQuant(out, qm, rows, dim) else if (out == rk.dense_q_src) rk.clearDenseQuant();
        return;
    }
    try hip_ops.wideReadNormRows(eng, rk, streams, read_logit, norm_w, out, rows);
}

/// Fused RMSNorm -> optional BF16 + FP8-row / INT8-g32 quant (exact rows & skip-flag aware).
pub fn rmsNormForLinear(eng: anytype, rk: anytype, x: u64, w: u64, out: u64, next_lin: types.LinearWeight, write_bf16: bool, rows: i32, dim: i32) !void {
    const qm = if (eng.policy.w15_i8) linearQuantMode(next_lin, rows, dim) else 0;
    const pact: u64 = exactRowsPtr(eng, rk);
    const pskip: u64 = skipFlagPtr(eng, rk);
    if ((qm != 0 or pact != 0 or pskip != 0) and dim <= 4096 and (dim & 31) == 0 and (qm == 0 or (rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0))) {
        var px = x; var pw = w; var pout: u64 = if (write_bf16 or qm == 0) out else 0;
        var pq: u64 = if (qm != 0) rk.exl3_dense_xq else 0; var pqsc: u64 = if (qm != 0) rk.exl3_dense_xsc else 0;
        var pa = pact; var ps = pskip; var pqm = qm; var pr = rows; var pd = dim; var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &px, &pw, &pout, &pq, &pqsc, &pa, &ps, &pqm, &pr, &pd, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.w15.w16_rms_norm_quant, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (qm != 0) rk.setDenseQuant(out, qm, rows, dim) else if (out == rk.dense_q_src) rk.clearDenseQuant();
        return;
    }
    try hip_ops.rmsNormRows(eng, rk, x, w, out, rows, dim);
}

/// Fused clamped_relu2 -> FP8-row / INT8-g32 quant directly into dense_xq (exact rows aware).
pub fn clampedRelu2ForLinear(eng: anytype, rk: anytype, w2: types.LinearWeight, buf: u64, rows: i32, K: i32) !void {
    const qm = if (eng.policy.w15_i8) linearQuantMode(w2, rows, K) else 0;
    if (qm != 0 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0) {
        var px = buf; var pq = rk.exl3_dense_xq; var pqsc = rk.exl3_dense_xsc; var pa = exactRowsPtr(eng, rk);
        var pqm = qm; var pr = rows; var pk = K;
        var sc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var inv: f32 = 1.0 / sc;
        var args = [_]?*anyopaque{ &px, &pq, &pqsc, &pa, &pqm, &pr, &pk, &sc, &inv };
        const grid: [3]u32 = if (qm == 2) .{ @intCast(@divTrunc(@divTrunc(K, 32) + 31, 32)), @intCast(rows), 1 } else .{ @intCast(rows), 1, 1 };
        try eng.hip.launchOn(rk.stream, rk.k.w15.w16_clamped_relu2_quant, grid, .{ 256, 1, 1 }, 0, &args);
        rk.setDenseQuant(buf, qm, rows, K);
        return;
    }
    try hip_ops.clampedRelu2(eng, rk, buf, buf, @as(i64, rows) * K);
}

/// Fused GDP gated RMSNorm (group_size=64) -> FP8-row / INT8-g32 quant directly for g.wo (exact rows aware).
pub fn gdpGatedRmsNormForWo(eng: anytype, rk: anytype, g: *const types.GdpWeights, rows: i32, nh: i32, o_dim: i32, skip_wo: bool) !void {
    _ = skip_wo;
    const qm = if (eng.policy.w15_i8) linearQuantMode(g.wo, rows, o_dim) else 0;
    if (qm != 0 and eng.cfg.gdp.v_head_dim == 64 and o_dim <= 4096 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0) {
        var px = rk.gdp_out; var pgate = rk.gdp_gate; var pw = g.o_norm;
        var pq = rk.exl3_dense_xq; var pqsc = rk.exl3_dense_xsc; var pa = exactRowsPtr(eng, rk);
        var pqm = qm; var pr = rows; var png = nh; var peps: f32 = eng.cfg.norm_eps;
        var args = [_]?*anyopaque{ &px, &pgate, &pw, &pq, &pqsc, &pa, &pqm, &pr, &png, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.w15.w16_gdp_gated_rms_norm_quant, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        rk.setDenseQuant(rk.gdp_norm_out, qm, rows, o_dim);
        return;
    }
    var px = rk.gdp_out; var pgate = rk.gdp_gate; var pw = g.o_norm; var po = rk.gdp_norm_out;
    var pr = rows; var png = nh; var pgs: i32 = @intCast(eng.cfg.gdp.v_head_dim); var peps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &px, &pgate, &pw, &po, &pr, &png, &pgs, &peps };
    try eng.hip.launchOn(rk.stream, rk.k.gdp_gated_rms_norm, .{ @intCast(rows * nh), 1, 1 }, .{ eng.cfg.gdp.v_head_dim, 1, 1 }, 0, &args);
    if (rk.dense_q_src == rk.gdp_norm_out) rk.clearDenseQuant();
}

pub fn pickI8M8Sk(nb: i32, ng: i32, rows: i32, use_lds: bool, has_scratch: bool) i32 {
    if (!has_scratch or nb <= 0 or nb > 1024 or ng < 16) return 1;
    const want: i32 = if (use_lds) (if (nb <= 32) 8 else if (nb <= 96) 4 else if (nb <= 192) 2 else 1) else (if (nb <= 128) 8 else if (nb <= 384) 4 else if (nb <= 768) 2 else 1);
    const bn_u: usize = if (use_lds) 16 else 4;
    inline for (.{ 8, 4, 2 }) |sk| {
        if (sk <= want and ng >= sk * 4 and @as(usize, @intCast(nb)) * @as(usize, @intCast(sk)) * @as(usize, @intCast(rows)) * bn_u <= 2 * 1024 * 1024) return sk;
    }
    return 1;
}

fn exactRowsPtr(eng: anytype, rk: anytype) u64 {
    return if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
}
fn skipFlagPtr(eng: anytype, rk: anytype) u64 { return if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0; }
fn quantI8G32(eng: anytype, rk: anytype, x: u64, rows: i32, K: i32, pact: u64) !void {
    if (rk.hasDenseQuant(x, 2, rows, K)) return;
    const ng: i32 = @divTrunc(K, 32);
    var px = x; var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var pr = rows; var pk = K; var pa = pact; var ps = skipFlagPtr(eng, rk);
    const grid: [3]u32 = .{ @intCast(@divTrunc(ng + 31, 32)), @intCast(rows), 1 };
    if ((pa != 0 or ps != 0) and rk.k.w16.quant_bf16_to_i8_g32_exact != null) {
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pa, &ps, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w16.quant_bf16_to_i8_g32_exact, grid, .{ 256, 1, 1 }, 0, &q_args);
    } else {
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.quant_bf16_to_i8_g32, grid, .{ 256, 1, 1 }, 0, &q_args);
    }
    rk.setDenseQuant(x, 2, rows, K);
}

/// Native gfx1201 INT8 WMMA & M=1..8 single-read uint4 NT sudot4 GEMV for int8_w32 dense linears and lm_head.
pub fn gemvI8W32W15(eng: anytype, rk: anytype, w: u64, scales: u64, x: u64, y: u64, rows: i32, N: i32, K: i32, f32_out: bool) !bool {
    if (!eng.policy.w15_i8) return false;
    if (rows <= 0 or K < 32 or (K & 31) != 0 or rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0) return false;
    if (rows >= 256 and rk.exl3_w_scratch != 0 and rk.k.w15.i8w32_dequant_to_fp8 != null) {
        const w_fp8_b: usize = std.mem.alignForward(usize, @as(usize, @intCast(N)) * @as(usize, @intCast(K)), 256);
        if (w_fp8_b + @as(usize, @intCast(N)) * 4 <= rk.exl3_w_scratch_bytes) {
            var pw_i8 = w; var pws_f16 = scales; var pw_fp8 = rk.exl3_w_scratch; var pw_rsc = rk.exl3_w_scratch + w_fp8_b;
            var pn_d = N; var pk_d = K;
            var d_args = [_]?*anyopaque{ &pw_i8, &pws_f16, &pw_fp8, &pw_rsc, &pn_d, &pk_d };
            try eng.hip.launchOn(rk.stream, rk.k.w15.i8w32_dequant_to_fp8, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &d_args);
            return try gemvFp8W15(eng, rk, pw_fp8, pw_rsc, x, y, rows, N, K, f32_out);
        }
    }
    const ng: i32 = @divTrunc(K, 32); var pact: u64 = exactRowsPtr(eng, rk); var pskip: u64 = skipFlagPtr(eng, rk);
    try quantI8G32(eng, rk, x, rows, K, pact);
    var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var pr = rows; var pk = K;
    var pw = w; var pws = scales; var py = y; var pyd: i32 = if (f32_out) 2 else 1; var pn = N;
    if (rows <= 8) {
        if (!try ops_w20.tryLaunchI8W32M8W34(eng, rk, w, scales, pxq, pxsc, y, pact, pskip, pyd, rows, N, K, false)) {
            const use_bn1 = (N <= 16384 and rk.k.w15.i8w32_gemv_m4_bn1_nt != null); const use_lds = (!use_bn1 and rows > 4);
            const bn: i32 = if (use_lds) 16 else if (use_bn1) 1 else 4; const nb: i32 = @divTrunc(N + bn - 1, bn);
            const has_scr = rk.split_partial_f32 != 0 and rk.sk_done_cnt != 0;
            var psk: i32 = if (use_bn1) ops_w20.pickI8M4Bn1Sk(N, ng, rows, has_scr) else pickI8M8Sk(nb, ng, rows, use_lds, has_scr);
            var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt;
            var g_args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pact, &pskip, &pyd, &pr, &pn, &pk, &psk };
            const kfn = if (use_lds) rk.k.w15.i8w32_gemv_m8_lds_nt else if (use_bn1) rk.k.w15.i8w32_gemv_m4_bn1_nt else rk.k.w15.i8w32_gemv_m8_nt;
            try eng.hip.launchOn(rk.stream, kfn, .{ @intCast(nb), @intCast(psk), 1 }, .{ if (use_lds) @as(u32, 128) else 32, 1, 1 }, 0, &g_args);
        }
    } else if (rows <= 32) {
        try ops_w20.launchI8W32M32W24(eng, rk, w, scales, y, pact, f32_out, rows, N, K);
    } else {
        const bn_wmma: i32 = if (rows <= 32) 64 else 128;
        const gy_wmma: u32 = if (rows <= 32) 1 else @intCast(@divTrunc(rows + 127, 128));
        var g_args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pyd, &pr, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.i8w32_wmma_gemm, .{ @intCast(@divTrunc(N + bn_wmma - 1, bn_wmma)), gy_wmma, 1 }, .{ 256, 1, 1 }, 0, &g_args);
    }
    if (y == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

/// Fused 2/3/4-way (MQA qkv, GDP qkvg) int8_w32 M=1..64 GEMV/WMMA (1 quant + 1 launch).
pub fn gemvI8W32MultiW15(eng: anytype, rk: anytype, lins: []const types.LinearWeight, x: u64, ys: []const u64, ns: []const i32, rows: i32, K: i32) !bool {
    const cnt = lins.len;
    if (!eng.policy.w15_i8 or cnt < 2 or cnt > 4 or rows <= 0 or rows > 64 or K < 32 or (K & 31) != 0) return false;
    if (rows > 8 and eng.capture_skip_flag and rk.d_actual_rows != 0) return false;
    if (rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0) return false;
    const n_mask: i32 = if (rows > 8) 31 else 15;
    for (0..cnt) |i| { if (lins[i].i8w32_w == 0 or lins[i].i8w32_scales == 0 or (ns[i] & n_mask) != 0) return false; }
    const ng: i32 = @divTrunc(K, 32);
    var pact: u64 = exactRowsPtr(eng, rk);
    try quantI8G32(eng, rk, x, rows, K, pact);
    if (rows > 8) {
        try ops_w20.launchI8W32Multi4M32W24(eng, rk, lins, ys, ns, pact, rows, K);
    } else if (!try ops_w20.tryLaunchI8W32Multi4M8W34(eng, rk, lins, ys, ns, pact, skipFlagPtr(eng, rk), rows, K)) {
        var pskip: u64 = skipFlagPtr(eng, rk);
        var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var pr = rows; var pk = K;
        var tot_n: i32 = 0; for (0..cnt) |i| tot_n += ns[i];
        const use_bn1 = (tot_n <= 32768 and rk.k.w15.i8w32_multi4_m4_bn1_nt != null);
        const use_lds = (!use_bn1 and rows > 4);
        const bn: i32 = if (use_lds) 16 else if (use_bn1) 1 else 4;
        var w0 = lins[0].i8w32_w; var s0 = lins[0].i8w32_scales; var y0 = ys[0]; var nb0: i32 = @divTrunc(ns[0], bn);
        var w1 = lins[1].i8w32_w; var s1 = lins[1].i8w32_scales; var y1 = ys[1]; var nb1: i32 = @divTrunc(ns[1], bn);
        var w2: u64 = if (cnt >= 3) lins[2].i8w32_w else 0; var s2: u64 = if (cnt >= 3) lins[2].i8w32_scales else 0; var y2: u64 = if (cnt >= 3) ys[2] else 0; var nb2: i32 = if (cnt >= 3) @divTrunc(ns[2], bn) else 0;
        var w3: u64 = if (cnt == 4) lins[3].i8w32_w else 0; var s3: u64 = if (cnt == 4) lins[3].i8w32_scales else 0; var y3: u64 = if (cnt == 4) ys[3] else 0; var nb3: i32 = if (cnt == 4) @divTrunc(ns[3], bn) else 0;
        const total_nb: i32 = nb0 + nb1 + nb2 + nb3;
        const has_scr = rk.split_partial_f32 != 0 and rk.sk_done_cnt != 0;
        var psk: i32 = if (use_bn1) ops_w20.pickI8M4Bn1Sk(total_nb, ng, rows, has_scr) else pickI8M8Sk(total_nb, ng, rows, use_lds, has_scr);
        var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt;
        var m_args = [_]?*anyopaque{ &pxq, &pxsc, &w0, &s0, &y0, &w1, &s1, &y1, &w2, &s2, &y2, &w3, &s3, &y3, &ppart, &pdone, &pact, &pskip, &nb0, &nb1, &nb2, &nb3, &pr, &pk, &psk };
        const kfn = if (use_lds) rk.k.w15.i8w32_multi4_m8_lds_nt else if (use_bn1) rk.k.w15.i8w32_multi4_m4_bn1_nt else rk.k.w15.i8w32_multi4_m8_nt;
        try eng.hip.launchOn(rk.stream, kfn, .{ @intCast(total_nb), @intCast(psk), 1 }, .{ if (use_lds) @as(u32, 128) else 32, 1, 1 }, 0, &m_args);
    }
    for (0..cnt) |i| { if (ys[i] == rk.dense_q_src) rk.clearDenseQuant(); }
    return true;
}

/// Native gfx1201 FP8 (768 TOPS) WMMA GEMM for per-row FP8 dense linears when rows >= 2.
pub fn gemvFp8W15(eng: anytype, rk: anytype, w: u64, scales: u64, x: u64, y: u64, rows: i32, N: i32, K: i32, f32_out: bool) !bool {
    if (rows < 2 or K < 32 or (K & 31) != 0 or rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0) return false;
    var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var pr = rows; var pk = K;
    if (!rk.hasDenseQuant(x, 1, rows, K)) {
        var px = x;
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.quant_bf16_to_fp8_row, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &q_args);
        rk.setDenseQuant(x, 1, rows, K);
    }
    var pw = w; var pws = scales; var py = y; var pyd: i32 = if (f32_out) 2 else 1; var pn = N;
    var g_args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pyd, &pr, &pn, &pk };
    if (rows <= 32) {
        try eng.hip.launchOn(rk.stream, rk.k.w15.fp8_wmma_gemm, .{ @intCast(@divTrunc(N + 63, 64)), 1, 1 }, .{ 256, 1, 1 }, 0, &g_args);
    } else {
        try eng.hip.launchOn(rk.stream, rk.k.w15.fp8_wmma_gemm, .{ @intCast(@divTrunc(N + 255, 256)), @intCast(@divTrunc(rows + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g_args);
    }
    if (y == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

/// Wave 15B/17B Q4-g32 / Q2-g32 NT GEMV (r=1) & multi-row weight-sharing GEMM (r=2..16) for MTP drafter.
pub fn gemvQ2Q4Linear(eng: anytype, rk: anytype, lin: types.LinearWeight, x: u64, y: u64, rows: i32, N: i32, K: i32, f32_out: bool) !bool {
    if (lin.q_bits == 4) {
        if (try ops_w20.gemvQ4G32W20(eng, rk, lin, x, y, rows, N, K, f32_out)) return true;
    }
    if (lin.q_bits == 2) {
        if (try ops_w16.gemvQ2G32W16(eng, rk, lin, x, y, rows, N, K, f32_out)) return true;
    }
    if (lin.q_bits != 2 and lin.q_bits != 4) return false;
    if (lin.q_codes == 0 or lin.q_scales == 0 or (K & 31) != 0) return false;
    var px = x; var pc = lin.q_codes; var ps = lin.q_scales; var py = y;
    var pod: i32 = if (f32_out) 0 else 1; var pr = rows; var pn = N; var pk = K;
    var args = [_]?*anyopaque{ &px, &pc, &ps, &py, &pod, &pr, &pn, &pk };
    if (rows >= 2 and rows <= 16) {
        const fn_mr = if (lin.q_bits == 2) rk.k.w15.w17_q2g32_gemm_mr16 else rk.k.w15.w17_q4g32_gemm_mr16;
        try eng.hip.launchOn(rk.stream, fn_mr, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        return true;
    }
    const fn_h = if (lin.q_bits == 2) rk.k.w15.q2g32_gemv_nt else rk.k.w15.q4g32_gemv_nt;
    try eng.hip.launchOn(rk.stream, fn_h, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &args);
    return true;
}

/// Wave 15A EXL3 small-M (rows=2..32) bucketed FP16 WMMA MoE (reads trellis once per 16 tokens).
pub fn runExl3MoeSmallW15(eng: anytype, rk: anytype, t: *const types.Exl3ExpertTable, rows: i32, topk: i32, hidden_e: i32, latent: i32, num_experts: i32) !void {
    const pairs: i32 = rows * topk;
    const max_act: u32 = @intCast(@min(pairs, @min(num_experts, 256)));
    var pr = rows;
    var ptk = topk;
    {
        var pids = rk.top_ids; var pptrs1 = t.w1_trellis_ptrs; var pcnt = rk.moe_ecounts; var poff = rk.moe_eoffsets;
        var psp = rk.moe_spairs; var pact = rk.moe_active; var pnact = rk.moe_nactive; var ptot = pairs; var pe = num_experts;
        var b_args = [_]?*anyopaque{ &pids, &pptrs1, &pcnt, &poff, &psp, &pact, &pnact, &ptot, &pe };
        try eng.hip.launchOn(rk.stream, if (num_experts <= 512) rk.k.w14.moe_bucket_sort_512 else rk.k.moe_bucket_sort, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &b_args);
    }
    {
        var px = rk.latent_in; var pids = rk.top_ids; var psuh1 = t.w1_suh; var prot = rk.exl3_rot_in; var pk = latent;
        var r_args = [_]?*anyopaque{ &px, &pids, &psuh1, &prot, &pr, &ptk, &pk };
        const n_rot: i32 = pairs * @divTrunc(latent, 128);
        try eng.hip.launchOn(rk.stream, rk.k.exl3_moe_rot_in, .{ @intCast(@divTrunc(n_rot + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &r_args);
    }
    {
        var prot = rk.exl3_rot_in; var pptrs1 = t.w1_trellis_ptrs; var psvh1 = t.w1_svh; var psuh2 = t.w2_suh;
        var pact = rk.moe_active; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets; var pcnt = rk.moe_ecounts; var psp = rk.moe_spairs;
        var pirot = rk.exl3_inter_rot; var pn = hidden_e; var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        var a1 = [_]?*anyopaque{ &prot, &pptrs1, &psvh1, &psuh2, &pact, &pnact, &poff, &pcnt, &psp, &pirot, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w15.exl3_moe_w1_wmma_k6_m32, .{ @intCast(@divTrunc(hidden_e, 128)), max_act, 1 }, .{ 256, 1, 1 }, 0, &a1);
    }
    {
        var psk: i32 = if (rows <= 4) 4 else if (rows <= 8) 2 else 1;
        var pirot = rk.exl3_inter_rot; var ppart = rk.split_partial_f32; var pptrs2 = t.w2_trellis_ptrs; var psvh2 = t.w2_svh;
        var pwts = rk.top_weights; var pact = rk.moe_active; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets;
        var pcnt = rk.moe_ecounts; var psp = rk.moe_spairs; var pn = latent; var pk = hidden_e;
        var a2 = [_]?*anyopaque{ &pirot, &ppart, &pptrs2, &psvh2, &pwts, &pact, &pnact, &poff, &pcnt, &psp, &pn, &pk, &psk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.exl3_moe_w2_wmma_k7_m32, .{ @intCast(@divTrunc(latent, 128)), max_act, @intCast(psk) }, .{ 256, 1, 1 }, 0, &a2);
        try hip_ops.reduceF32ToBf16Masked(eng, rk, rk.split_partial_f32, rk.latent_out, t.w2_trellis_ptrs, rows, topk, psk, latent, num_experts);
    }
}

/// Wave 15A EXL3 prefill fused INT8 WMMA MoE (W1 fuses relu2+w2_suh+fwht128+blk-i8 into phase_arena).
pub fn runExl3MoePrefillFusedW15(eng: anytype, rk: anytype, t: *const types.Exl3ExpertTable, rows: i32, topk: i32, hidden_e: i32, latent: i32, num_experts: i32) !void {
    const pairs: i32 = rows * topk;
    const pairs_u: usize = @intCast(pairs);
    const he_u: usize = @intCast(hidden_e);
    const n_kb: usize = @max(@as(usize, 1), he_u / 128);
    // Disjoint staging inside phase_arena (rk.moe_inter) so W1 reads rk.moe_xq without aliasing W2 input.
    const w2_xq: u64 = rk.moe_inter;
    const w2_xsc: u64 = std.mem.alignForward(u64, w2_xq + pairs_u * he_u, 256);
    const w2_xsum: u64 = std.mem.alignForward(u64, w2_xsc + pairs_u * n_kb * 4, 256);
    const tile_desc_64: u64 = rk.moe_active + 512 * 4;
    const tile_desc_128: u64 = rk.moe_active + 2560 * 4;
    const gy_w1: u32 = @intCast(@min(@divTrunc(pairs, 128) + 256, 1536));
    const gy_w2: u32 = @intCast(@min(@divTrunc(pairs, 64) + 256, 1536));
    {
        var pids = rk.top_ids; var pptrs = t.w1_trellis_ptrs; var pcnt = rk.moe_ecounts; var poff = rk.moe_eoffsets;
        var psp = rk.moe_spairs; var pact = rk.moe_active; var pnact = rk.moe_nactive; var ptot = pairs; var pe = num_experts;
        var args = [_]?*anyopaque{ &pids, &pptrs, &pcnt, &poff, &psp, &pact, &pnact, &ptot, &pe };
        try eng.hip.launchOn(rk.stream, if (num_experts <= 512) rk.k.w14.moe_bucket_sort_512 else rk.k.moe_bucket_sort, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        var ptd = tile_desc_64; var pmax: i32 = 2048;
        var targs = [_]?*anyopaque{ &pact, &pcnt, &pnact, &ptd, &pmax };
        try eng.hip.launchOn(rk.stream, rk.k.w14.moe_build_tiles_64, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &targs);
    }
    {
        var px = rk.latent_in; var pids = rk.top_ids; var psp = rk.moe_spairs; var pnact = rk.moe_nactive; var psuh = t.w1_suh;
        var pxq = rk.moe_xq; var pxsc = rk.moe_xsc; var pxsum = rk.moe_xsum; var pr = rows; var ptk = topk; var pk = latent; var pidx: i32 = 0;
        var args = [_]?*anyopaque{ &px, &pids, &psp, &pnact, &psuh, &pxq, &pxsc, &pxsum, &pr, &ptk, &pk, &pidx };
        try eng.hip.launchOn(rk.stream, rk.k.w14.moe_rot_quant_i8, .{ @intCast(pairs), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pxq = rk.moe_xq; var pxsc = rk.moe_xsc; var pxsum = rk.moe_xsum; var pptrs = t.w1_trellis_ptrs; var psvh = t.w1_svh;
        var psuh2 = t.w2_suh; var ptd = tile_desc_128; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets; var pcnt = rk.moe_ecounts;
        var poq = w2_xq; var posc = w2_xsc; var posum = w2_xsum; var pn = hidden_e; var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        var args = [_]?*anyopaque{ &pxq, &pxsc, &pxsum, &pptrs, &psvh, &psuh2, &ptd, &pnact, &poff, &pcnt, &poq, &posc, &posum, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w15.exl3_moe_w1_i8_fused_k6, .{ @intCast(@divTrunc(hidden_e, 128)), gy_w1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pxq = w2_xq; var pxsc = w2_xsc; var pxsum = w2_xsum; var pptrs = t.w2_trellis_ptrs; var psvh = t.w2_svh;
        var ptd = tile_desc_64; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets; var pcnt = rk.moe_ecounts; var psp = rk.moe_spairs;
        var pwts = rk.top_weights; var ppart = rk.split_partial_f32; var pn = latent; var pk = hidden_e;
        var args = [_]?*anyopaque{ &pxq, &pxsc, &pxsum, &pptrs, &psvh, &ptd, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.exl3_moe_w2_i8_blk_k7, .{ @intCast(@divTrunc(latent, 128)), gy_w2, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    try hip_ops.reduceF32ToBf16Masked(eng, rk, rk.split_partial_f32, rk.latent_out, t.w2_trellis_ptrs, rows, topk, 1, latent, num_experts);
}

/// Wave 15A/16C/18B native gfx1201 MXFP4 MoE: uint4 NT E2M1->FP16 fdot2 (M=1..32) & 768 TOPS fp8_fp8 WMMA (M>32).
pub fn runMxfp4MoeW15(eng: anytype, rk: anytype, m: *const types.MoeWeights, rows: i32, topk: i32, hidden_e: i32, latent: i32, num_experts: i32) !bool {
    if (!eng.policy.w15_mxfp4 or m.w1_codes_ptrs == 0 or m.w2_codes_ptrs == 0 or (hidden_e & 127) != 0 or (latent & 127) != 0) return false;
    if (rows == 1) {
        var px = rk.latent_in; var pc1 = m.w1_codes_ptrs; var ps1 = m.w1_scales_ptrs; var pids = rk.top_ids;
        var po = rk.moe_inter;
        var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
        var ptk = topk; var pn = hidden_e; var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        var a1 = [_]?*anyopaque{ &px, &pc1, &ps1, &pids, &po, &pskip, &ptk, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w15.w16_mxfp4_moe_w1_r1_nt, .{ @intCast(@divTrunc(hidden_e + 15, 16)), @intCast(topk), 1 }, .{ 64, 1, 1 }, 0, &a1);

        var psk: i32 = if (hidden_e >= 2048) 4 else 2;
        const gx_r1: u32 = @intCast(@divTrunc(latent + 15, 16));
        const fuse_r1 = (rk.sk_done_cnt != 0 and gx_r1 <= 1024);
        var pc2 = m.w2_codes_ptrs; var ps2 = m.w2_scales_ptrs; var pwts = rk.top_weights; var ppart = rk.split_partial_f32;
        var pout: u64 = if (fuse_r1) rk.latent_out else 0; var pdone: u64 = if (fuse_r1) rk.sk_done_cnt else 0;
        var pn2 = latent; var pk2 = hidden_e;
        var a2 = [_]?*anyopaque{ &po, &pc2, &ps2, &pids, &pwts, &ppart, &pout, &pdone, &pskip, &ptk, &pn2, &pk2, &psk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.w16_mxfp4_moe_w2_r1_nt, .{ gx_r1, @intCast(topk), @intCast(psk) }, .{ 64, 1, 1 }, 0, &a2);
        if (!fuse_r1) try hip_ops.reduceF32ToBf16Masked(eng, rk, rk.split_partial_f32, rk.latent_out, m.w2_codes_ptrs, 1, topk, psk, latent, num_experts);
        return true;
    }
    const pairs: i32 = rows * topk;
    if (rows <= 64 or !eng.policy.w15_mxfp4_wmma) {
        const max_act: u32 = @intCast(@min(pairs, @min(num_experts, 256)));
        const gy_act: u32 = if (rows >= 16) @min(max_act, 128) else max_act;
        const gx_w1: u32 = @intCast(if (rows >= 16) @min(@divTrunc(hidden_e + 15, 16), 16) else @divTrunc(hidden_e + 15, 16));
        const gx_w2: u32 = @intCast(if (rows >= 16) @min(@divTrunc(latent + 15, 16), 16) else @divTrunc(latent + 15, 16));
        const smem_b: u32 = if (rows >= 16) 12288 else 8192;
        var pact_r: u64 = exactRowsPtr(eng, rk); var pmax_r = rows;
        var pids = rk.top_ids; var pcnt = rk.moe_ecounts; var poff = rk.moe_eoffsets; var psp = rk.moe_spairs;
        var pact = rk.moe_active; var pnact = rk.moe_nactive; var pe = num_experts; var ptk = topk;
        {
            var pptrs = m.w1_codes_ptrs;
            if (num_experts <= 512 and pact_r != 0 and rk.k.w15.moe_bucket_sort_512_exact != null) {
                var args = [_]?*anyopaque{ &pids, &pptrs, &pcnt, &poff, &psp, &pact, &pnact, &pact_r, &pmax_r, &ptk, &pe };
                try eng.hip.launchOn(rk.stream, rk.k.w15.moe_bucket_sort_512_exact, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
            } else {
                var ptot = pairs;
                var args = [_]?*anyopaque{ &pids, &pptrs, &pcnt, &poff, &psp, &pact, &pnact, &ptot, &pe };
                try eng.hip.launchOn(rk.stream, if (num_experts <= 512) rk.k.w14.moe_bucket_sort_512 else rk.k.moe_bucket_sort, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
            }
        }
        {
            var px = rk.latent_in; var pc1 = m.w1_codes_ptrs; var ps1 = m.w1_scales_ptrs;
            var po = rk.moe_inter; var pn = hidden_e; var pk = latent;
            var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
            var a1 = [_]?*anyopaque{ &px, &pc1, &ps1, &pact, &pnact, &poff, &pcnt, &psp, &po, &pact_r, &pmax_r, &ptk, &pn, &pk, &psc, &pinv };
            try eng.hip.launchOn(rk.stream, rk.k.w15.mxfp4_moe_w1_small_nt, .{ gx_w1, gy_act, 1 }, .{ 128, 1, 1 }, smem_b, &a1);
        }
        {
            var psk: i32 = if (rows <= 8 and @rem(hidden_e, 96) == 0 and @as(usize, @intCast(rows)) * @as(usize, @intCast(topk)) * 3 * @as(usize, @intCast(latent)) <= 2 * 1024 * 1024) 3 else if (rows <= 2 and hidden_e >= 2048) 4 else if (rows <= 8 and hidden_e >= 1024 and @as(usize, @intCast(rows)) * @as(usize, @intCast(topk)) * 2 * @as(usize, @intCast(latent)) <= 2 * 1024 * 1024) 2 else 1;
            const fuse_red = (rk.sk_done_cnt != 0 and gx_w2 <= 1024);
            var pi = rk.moe_inter; var pc2 = m.w2_codes_ptrs; var ps2 = m.w2_scales_ptrs;
            var pwts = rk.top_weights; var ppart = rk.split_partial_f32;
            var pout: u64 = if (fuse_red) rk.latent_out else 0; var pdone: u64 = if (fuse_red) rk.sk_done_cnt else 0;
            var pn2 = latent; var pk2 = hidden_e;
            var a2 = [_]?*anyopaque{ &pi, &pc2, &ps2, &pact, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pids, &pout, &pdone, &pact_r, &pmax_r, &ptk, &pe, &pn2, &pk2, &psk };
            const w2_fn = if (rows >= 16 and rk.k.w15.w45f_mxfp4_moe_w2_small_nt != null) rk.k.w15.w45f_mxfp4_moe_w2_small_nt else rk.k.w15.mxfp4_moe_w2_small_nt;
            try eng.hip.launchOn(rk.stream, w2_fn, .{ gx_w2, gy_act, @intCast(psk) }, .{ 128, 1, 1 }, smem_b, &a2);
            if (!fuse_red) try hip_ops.reduceF32ToBf16Masked(eng, rk, rk.split_partial_f32, rk.latent_out, m.w2_codes_ptrs, rows, topk, psk, latent, num_experts);
        }
        return true;
    }
    const pairs_u: usize = @intCast(pairs);
    const he_u: usize = @intCast(hidden_e);
    const w2_fp8: u64 = rk.moe_inter;
    const w2_sc: u64 = std.mem.alignForward(u64, w2_fp8 + pairs_u * he_u, 256);
    const tile_desc_64: u64 = rk.moe_active + 512 * 4;
    const gy_64: u32 = @intCast(@min(@divTrunc(pairs, 64) + 256, 1536));
    {
        var pids = rk.top_ids; var pptrs = m.w1_codes_ptrs; var pcnt = rk.moe_ecounts; var poff = rk.moe_eoffsets;
        var psp = rk.moe_spairs; var pact = rk.moe_active; var pnact = rk.moe_nactive; var ptot = pairs; var pe = num_experts;
        var args = [_]?*anyopaque{ &pids, &pptrs, &pcnt, &poff, &psp, &pact, &pnact, &ptot, &pe };
        try eng.hip.launchOn(rk.stream, if (num_experts <= 512) rk.k.w14.moe_bucket_sort_512 else rk.k.moe_bucket_sort, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        var ptd = tile_desc_64; var pmax: i32 = 2048;
        var targs = [_]?*anyopaque{ &pact, &pcnt, &pnact, &ptd, &pmax };
        try eng.hip.launchOn(rk.stream, rk.k.w14.moe_build_tiles_64, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &targs);
    }
    {
        // Compact token-indexed [rows, latent] per-row FP8 quant (Wave 20D: 0 per-32-group asc in W1 K-loop!).
        var px = rk.latent_in; var pxq = rk.moe_xq; var pxsc = rk.moe_xsc; var pr = rows; var pk = latent;
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.quant_bf16_to_fp8_row, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &q_args);
    }
    {
        var pxq = rk.moe_xq; var pxsc = rk.moe_xsc; var pc1 = m.w1_codes_ptrs; var ps1 = m.w1_scales_ptrs;
        var ptd = tile_desc_64; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets; var pcnt = rk.moe_ecounts; var psp = rk.moe_spairs;
        var poq = w2_fp8; var posc = w2_sc; var pn = hidden_e; var pk = latent; var ptk = topk;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        var a1 = [_]?*anyopaque{ &pxq, &pxsc, &pc1, &ps1, &ptd, &pnact, &poff, &pcnt, &psp, &poq, &posc, &pn, &pk, &ptk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w15.mxfp4_moe_w1_fp8_wmma, .{ @intCast(@divTrunc(hidden_e, 128)), gy_64, 1 }, .{ 128, 1, 1 }, 0, &a1);
    }
    {
        var pxq = w2_fp8; var pxsc = w2_sc; var pc2 = m.w2_codes_ptrs; var ps2 = m.w2_scales_ptrs;
        var ptd = tile_desc_64; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets; var pcnt = rk.moe_ecounts; var psp = rk.moe_spairs;
        var pwts = rk.top_weights; var ppart = rk.split_partial_f32; var pn = latent; var pk = hidden_e;
        var a2 = [_]?*anyopaque{ &pxq, &pxsc, &pc2, &ps2, &ptd, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.mxfp4_moe_w2_fp8_wmma, .{ @intCast(@divTrunc(latent, 128)), gy_64, 1 }, .{ 128, 1, 1 }, 0, &a2);
    }
    try hip_ops.reduceF32ToBf16Masked(eng, rk, rk.split_partial_f32, rk.latent_out, m.w2_codes_ptrs, rows, topk, 1, latent, num_experts);
    return true;
}

/// Allocates MXFP4 expert storage (VRAM + optional zero-copy coherent host tier) and uploads per-expert pointer tables.
pub fn allocMxfp4ExpertStorage(eng: anytype, rk: anytype, moe: *types.MoeWeights, E: usize, hidden_e: usize, latent: usize) !void {
    const local_e = rk.dims.localExpertCount(E);
    const w1c_b = hidden_e * (latent / 2);
    const w1s_b = hidden_e * (latent / 32);
    const w2c_b = latent * (hidden_e / 2);
    const w2s_b = latent * (hidden_e / 32);
    const per_e_bytes = w1c_b + w1s_b + w2c_b + w2s_b;
    const layer_bytes = local_e * per_e_bytes;

    const vram_e: usize = switch (eng.policy.placement) {
        .vram => local_e,
        .expert_tiered => (local_e * 3) / 4,
        .auto => blk: {
            // Wave 16 m_max=4096 MXFP4 scratch trim (~1.5 GiB/rank saved): fits 16-slot 512K + MTP in VRAM.
            const soft_cap: usize = 28_700 * 1024 * 1024;
            if (rk.total_vram_bytes + layer_bytes <= soft_cap) break :blk local_e;
            const avail = soft_cap -| rk.total_vram_bytes;
            break :blk @min(local_e, avail / @max(per_e_bytes, 1));
        },
    };
    const host_e = local_e - vram_e;

    if (vram_e > 0) {
        moe.w1_codes = try rk.trackAlloc(&eng.hip, vram_e * w1c_b);
        moe.w1_scales = try rk.trackAlloc(&eng.hip, vram_e * w1s_b);
        moe.w2_codes = try rk.trackAlloc(&eng.hip, vram_e * w2c_b);
        moe.w2_scales = try rk.trackAlloc(&eng.hip, vram_e * w2s_b);
    }
    var h_w1c_dev: u64 = 0;
    var h_w1s_dev: u64 = 0;
    var h_w2c_dev: u64 = 0;
    var h_w2s_dev: u64 = 0;
    if (host_e > 0) {
        moe.tiered_host_w1_codes = try eng.hip.hostAllocCoherent(host_e * w1c_b);
        moe.tiered_host_w1_scales = try eng.hip.hostAllocCoherent(host_e * w1s_b);
        moe.tiered_host_w2_codes = try eng.hip.hostAllocCoherent(host_e * w2c_b);
        moe.tiered_host_w2_scales = try eng.hip.hostAllocCoherent(host_e * w2s_b);
        h_w1c_dev = try eng.hip.hostDevicePtr(moe.tiered_host_w1_codes.host);
        h_w1s_dev = try eng.hip.hostDevicePtr(moe.tiered_host_w1_scales.host);
        h_w2c_dev = try eng.hip.hostDevicePtr(moe.tiered_host_w2_codes.host);
        h_w2s_dev = try eng.hip.hostDevicePtr(moe.tiered_host_w2_scales.host);
    }

    moe.host_w1_codes_ptrs = try eng.a.alloc(u64, E);
    moe.host_w1_scales_ptrs = try eng.a.alloc(u64, E);
    moe.host_w2_codes_ptrs = try eng.a.alloc(u64, E);
    moe.host_w2_scales_ptrs = try eng.a.alloc(u64, E);
    @memset(moe.host_w1_codes_ptrs, 0);
    @memset(moe.host_w1_scales_ptrs, 0);
    @memset(moe.host_w2_codes_ptrs, 0);
    @memset(moe.host_w2_scales_ptrs, 0);

    const map_host = try eng.a.alloc(i32, E);
    defer eng.a.free(map_host);
    for (0..E) |e| {
        if (rk.dims.localExpertIndex(e)) |le| {
            map_host[e] = @intCast(le);
            if (le < vram_e) {
                moe.host_w1_codes_ptrs[e] = moe.w1_codes + le * w1c_b;
                moe.host_w1_scales_ptrs[e] = moe.w1_scales + le * w1s_b;
                moe.host_w2_codes_ptrs[e] = moe.w2_codes + le * w2c_b;
                moe.host_w2_scales_ptrs[e] = moe.w2_scales + le * w2s_b;
            } else {
                const he = le - vram_e;
                moe.host_w1_codes_ptrs[e] = h_w1c_dev + he * w1c_b;
                moe.host_w1_scales_ptrs[e] = h_w1s_dev + he * w1s_b;
                moe.host_w2_codes_ptrs[e] = h_w2c_dev + he * w2c_b;
                moe.host_w2_scales_ptrs[e] = h_w2s_dev + he * w2s_b;
            }
        } else {
            map_host[e] = -1;
        }
    }
    moe.local_expert_map = try rk.trackAlloc(&eng.hip, E * 4);
    try eng.hip.htod(moe.local_expert_map, std.mem.sliceAsBytes(map_host));
    moe.w1_codes_ptrs = try rk.trackAlloc(&eng.hip, E * 8);
    moe.w1_scales_ptrs = try rk.trackAlloc(&eng.hip, E * 8);
    moe.w2_codes_ptrs = try rk.trackAlloc(&eng.hip, E * 8);
    moe.w2_scales_ptrs = try rk.trackAlloc(&eng.hip, E * 8);
    try eng.hip.htod(moe.w1_codes_ptrs, std.mem.sliceAsBytes(moe.host_w1_codes_ptrs));
    try eng.hip.htod(moe.w1_scales_ptrs, std.mem.sliceAsBytes(moe.host_w1_scales_ptrs));
    try eng.hip.htod(moe.w2_codes_ptrs, std.mem.sliceAsBytes(moe.host_w2_codes_ptrs));
    try eng.hip.htod(moe.w2_scales_ptrs, std.mem.sliceAsBytes(moe.host_w2_scales_ptrs));
}

pub fn uploadMxfp4Expert(eng: anytype, rk: anytype, ex: types.Mxfp4ExpertTarget, raw: []const u8) !void {
    const le = rk.dims.localExpertIndex(ex.expert) orelse return;
    const hidden_e: usize = eng.cfg.moe.expert_hidden_dim;
    const latent: usize = eng.cfg.moe.expert_latent_dim;
    const w1c_b = hidden_e * (latent / 2);
    const w1s_b = hidden_e * (latent / 32);
    const w2c_b = latent * (hidden_e / 2);
    const w2s_b = latent * (hidden_e / 32);
    const local_e = rk.dims.localExpertCount(eng.cfg.moe.num_experts);
    const host_e = if (ex.moe.tiered_host_w1_codes.host.len > 0) ex.moe.tiered_host_w1_codes.host.len / w1c_b else 0;
    const vram_e = local_e - host_e;
    if (le < vram_e) {
        const dst = if (!ex.is_w2 and !ex.is_scale)
            ex.moe.w1_codes + le * w1c_b
        else if (!ex.is_w2 and ex.is_scale)
            ex.moe.w1_scales + le * w1s_b
        else if (ex.is_w2 and !ex.is_scale)
            ex.moe.w2_codes + le * w2c_b
        else
            ex.moe.w2_scales + le * w2s_b;
        try eng.hip.htod(dst, raw);
        return;
    }
    const he = le - vram_e;
    const hbuf = if (!ex.is_w2 and !ex.is_scale)
        ex.moe.tiered_host_w1_codes.host[he * w1c_b .. (he + 1) * w1c_b]
    else if (!ex.is_w2 and ex.is_scale)
        ex.moe.tiered_host_w1_scales.host[he * w1s_b .. (he + 1) * w1s_b]
    else if (ex.is_w2 and !ex.is_scale)
        ex.moe.tiered_host_w2_codes.host[he * w2c_b .. (he + 1) * w2c_b]
    else
        ex.moe.tiered_host_w2_scales.host[he * w2s_b .. (he + 1) * w2s_b];
    if (raw.len != hbuf.len) return error.BadSafetensors;
    @memcpy(hbuf, raw);
}

pub fn freeMxfp4MoeHost(a: std.mem.Allocator, hip: anytype, moe: *const types.MoeWeights) void {
    if (moe.host_w1_codes_ptrs.len > 0) a.free(moe.host_w1_codes_ptrs);
    if (moe.host_w1_scales_ptrs.len > 0) a.free(moe.host_w1_scales_ptrs);
    if (moe.host_w2_codes_ptrs.len > 0) a.free(moe.host_w2_codes_ptrs);
    if (moe.host_w2_scales_ptrs.len > 0) a.free(moe.host_w2_scales_ptrs);
    if (moe.tiered_host_w1_codes.host.len > 0) hip.hostFree(moe.tiered_host_w1_codes.host);
    if (moe.tiered_host_w1_scales.host.len > 0) hip.hostFree(moe.tiered_host_w1_scales.host);
    if (moe.tiered_host_w2_codes.host.len > 0) hip.hostFree(moe.tiered_host_w2_codes.host);
    if (moe.tiered_host_w2_scales.host.len > 0) hip.hostFree(moe.tiered_host_w2_scales.host);
}

test "hip_ops_w15: linearQuantMode routes FP8-row (rows>=2) and INT8-g32 cleanly" {
    const fp8_lin: types.LinearWeight = .{ .w = 0x1000, .scale = 0x2000 };
    const i8_lin: types.LinearWeight = .{ .i8w32_w = 0x3000, .i8w32_scales = 0x4000 };
    const bf16_lin: types.LinearWeight = .{ .bf16_w = 0x5000 };
    const exl3_lin: types.LinearWeight = .{ .exl3_trellis = 0x6000, .exl3_k2 = 12 };
    const q2_lin: types.LinearWeight = .{ .q_codes = 0x7000, .q_scales = 0x8000, .q_bits = 2 };
    try std.testing.expectEqual(@as(i32, 0), linearQuantMode(fp8_lin, 1, 3072));
    try std.testing.expectEqual(@as(i32, 1), linearQuantMode(fp8_lin, 8, 3072));
    try std.testing.expectEqual(@as(i32, 2), linearQuantMode(i8_lin, 1, 3072));
    try std.testing.expectEqual(@as(i32, 2), linearQuantMode(i8_lin, 64, 3072));
    try std.testing.expectEqual(@as(i32, 1), linearQuantMode(i8_lin, 256, 3072));
    try std.testing.expectEqual(@as(i32, 0), linearQuantMode(bf16_lin, 16, 3072));
    try std.testing.expectEqual(@as(i32, 0), linearQuantMode(exl3_lin, 64, 3072));
    try std.testing.expectEqual(@as(i32, 0), linearQuantMode(q2_lin, 8, 3072));
}
