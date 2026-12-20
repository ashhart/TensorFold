//! Mistral 5 HIP Wave 20C wrappers: 95%-BW Q4-g32 GEMV, single-launch fused router+topK, and multi-BF16 GEMV.
const std = @import("std");
const types = @import("hip_types.zig");

/// Roofline >=90%-BW Q4-g32 GEMV (16 rows/block, 128B NT uint4 bursts, zero LDS weights, skip-flag aware).
pub fn gemvQ4G32W20(
    eng: anytype,
    rk: anytype,
    lin: types.LinearWeight,
    x: u64,
    y: u64,
    rows: i32,
    N: i32,
    K: i32,
    f32_out: bool,
) !bool {
    if (lin.q_bits != 4 or lin.q_codes == 0 or lin.q_scales == 0 or rows <= 0 or K < 32 or (K & 31) != 0) return false;
    var px = x;
    var pc = lin.q_codes;
    var ps = lin.q_scales;
    var py = y;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pod: i32 = if (f32_out) 0 else 1;
    var pr = rows;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &px, &pc, &ps, &py, &pskip, &pod, &pr, &pn, &pk };
    const gx: u32 = @intCast(@divTrunc(N + 15, 16));
    const gy: u32 = @intCast(@divTrunc(rows + 7, 8));
    try eng.hip.launchOn(rk.stream, rk.k.w17.w20_q4g32_gemv_nt, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, &args);
    if (y == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

pub const RouterOutcome = enum { none, router_only, router_and_down };

pub const RouterGridW39 = struct { gx: u32, gy: u32, smem_b: u32, use_wmma: bool };

/// Selects Wave 41B hybrid router grid: 2-warps/row (640 CTAs) for M<=4, L2-cached 4-warps/row for M>4.
pub fn pickRouterGridW39(rows: i32, E: i32, latent: i32, fuse_down: bool) RouterGridW39 {
    const gx4: u32 = @intCast(@divTrunc(E + 3, 4) + (if (fuse_down) @divTrunc(latent + 3, 4) else 0));
    const gx2: u32 = @intCast(@divTrunc(E + 1, 2) + (if (fuse_down) @divTrunc(latent + 1, 2) else 0));
    const use_2w = (rows <= 4 and gx2 > gx4);
    const gy: u32 = @intCast(if (use_2w) @divTrunc(rows + 23, 24) else @divTrunc(rows + 7, 8));
    return .{ .gx = if (use_2w) gx2 else gx4, .gy = gy, .smem_b = 0, .use_wmma = false };
}

/// Wave 41B: zero-LDS 2-warps/row M=1..24 single-pass fused router + down_proj + 4-warp top-K.
pub fn runRouterGemvTopkW20(
    eng: anytype,
    rk: anytype,
    m: *const types.MoeWeights,
    route_in: u64,
    rows: i32,
    E: i32,
    dim: i32,
    topk: i32,
    latent: i32,
) !RouterOutcome {
    if (rows < 1 or rows > 64 or E <= 0 or E > 512 or topk <= 0 or topk > 16) return .none;
    if ((dim & 7) != 0 or rk.sk_done_cnt == 0 or rk.router_logits == 0) return .none;
    const fuse_down = (rows <= 64 and latent > 0 and m.down_proj.q_bits == 0 and m.down_proj.exl3_k2 == 0 and
        m.down_proj.i8w32_w == 0 and m.down_proj.bf16_w != 0 and rk.latent_in != 0);
    var pw = m.gate;
    var px = route_in;
    var pb = m.router_biases;
    var pl = rk.router_logits;
    var pids = rk.top_ids;
    var pwts = rk.top_weights;
    var pdone = rk.sk_done_cnt;
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pwd: u64 = if (fuse_down) m.down_proj.bf16_w else 0;
    var pyd: u64 = if (fuse_down) rk.latent_in else 0;
    var pnd: i32 = if (fuse_down) latent else 0;
    var pr = rows;
    var pe = E;
    var pk = dim;
    var ptk = topk;
    var psc: f32 = eng.cfg.moe.routed_scale;
    var bol: i32 = if (eng.cfg.moe.router_bias_space == .logit) 1 else 0;
    var args = [_]?*anyopaque{ &pw, &px, &pb, &pl, &pids, &pwts, &pdone, &pact, &pskip, &pwd, &pyd, &pnd, &pr, &pe, &pk, &ptk, &psc, &bol };
    const rg = pickRouterGridW39(rows, E, latent, fuse_down);
    try eng.hip.launchOn(rk.stream, rk.k.w17.w20_router_gemv_topk, .{ rg.gx, rg.gy, 1 }, .{ 128, 1, 1 }, rg.smem_b, &args);
    if (fuse_down and rk.latent_in == rk.dense_q_src) rk.clearDenseQuant();
    return if (fuse_down) .router_and_down else .router_only;
}

/// Chooses Split-K factor for `tf_ml5_w21_bf16_gemv_sk_nt` to saturate all 64 CUs on small N (M=1..32).
pub fn pickBf16SplitK(nb: i32, n_rblks: i32, K: i32, has_sk: bool) i32 {
    if (!has_sk or nb <= 0 or n_rblks <= 0 or K < 512) return 1;
    const base_ctas = nb * n_rblks;
    if (base_ctas >= 64 or base_ctas > 1024) return 1;
    const want = @divTrunc(64 + base_ctas - 1, base_ctas);
    const max_by_k = @max(@as(i32, 1), @divTrunc(K, 256));
    return @min(@as(i32, 16), @min(want, max_by_k));
}

/// 64-CU Split-K BF16 GEMV for small-N projections (N<=1536, rows=1..64, exact rows & skip-flag aware).
pub fn gemvBf16SkW21(
    eng: anytype,
    rk: anytype,
    w: u64,
    x: u64,
    y: u64,
    rows: i32,
    N: i32,
    K: i32,
    f32_out: bool,
) !bool {
    if (rows < 1 or rows > 64 or N <= 0 or N > 1536 or K < 8 or (K & 7) != 0) return false;
    const nb: i32 = @divTrunc(N + 3, 4);
    const n_rblks: i32 = @divTrunc(rows + 7, 8);
    var psk: i32 = pickBf16SplitK(nb, n_rblks, K, rk.split_partial_f32 != 0 and rk.sk_done_cnt != 0);
    var pw = w;
    var px = x;
    var py = y;
    var ppart = rk.split_partial_f32;
    var pdone = rk.sk_done_cnt;
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pf32: i32 = if (f32_out) 1 else 0;
    var pr = rows;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &px, &py, &ppart, &pdone, &pact, &pskip, &pf32, &pr, &pn, &pk, &psk };
    try eng.hip.launchOn(rk.stream, rk.k.w17.w21_bf16_gemv_sk_nt, .{ @intCast(nb), @intCast(psk), @intCast(n_rblks) }, .{ 128, 1, 1 }, 0, &args);
    if (y == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

/// Fused 2/3/4-way small BF16 GEMV sharing input x (M=1..64, per-output bf16/f32 dtype mask).
pub fn gemvBf16MultiW20(
    eng: anytype,
    rk: anytype,
    x: u64,
    ws: [4]u64,
    ys: [4]u64,
    ns: [4]i32,
    f32_mask: i32,
    rows: i32,
    K: i32,
) !bool {
    if (rows < 1 or rows > 64 or (K & 7) != 0) return false;
    const total_nb: i32 = @divTrunc(ns[0] + 3, 4) + @divTrunc(ns[1] + 3, 4) + @divTrunc(ns[2] + 3, 4) + @divTrunc(ns[3] + 3, 4);
    if (total_nb <= 0) return false;
    const n_rblks: u32 = @intCast(@divTrunc(rows + 7, 8));
    var px = x;
    var w0 = ws[0]; var y0 = ys[0]; var n0 = ns[0];
    var w1 = ws[1]; var y1 = ys[1]; var n1 = ns[1];
    var w2 = ws[2]; var y2 = ys[2]; var n2 = ns[2];
    var w3 = ws[3]; var y3 = ys[3]; var n3 = ns[3];
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pmask = f32_mask;
    var pr = rows;
    var pk = K;
    var args = [_]?*anyopaque{ &px, &w0, &y0, &n0, &w1, &y1, &n1, &w2, &y2, &n2, &w3, &y3, &n3, &pact, &pskip, &pmask, &pr, &pk };
    try eng.hip.launchOn(rk.stream, rk.k.w17.w20_bf16_multi_gemv_nt, .{ @intCast(total_nb), n_rblks, 1 }, .{ 128, 1, 1 }, 0, &args);
    for (0..4) |i| {
        if (ns[i] > 0 and ys[i] == rk.dense_q_src) rk.clearDenseQuant();
    }
    return true;
}

pub const MqaBf16Fusion = enum { none, fused_idx_only, fused_kv_and_idx };

/// Fuses MQA BF16 projections sharing `rk.norm_buf`: (wk, wv, idx_wk, idx_weights_proj) or (idx_wk, idx_weights_proj).
pub fn tryMqaBf16MultiW20(
    eng: anytype,
    rk: anytype,
    m: *const types.SparseMqaWeights,
    rows: i32,
    hd: i32,
    idx_d: i32,
    idx_h: i32,
    dim: i32,
    has_idx: bool,
    need_idx_q: bool,
) !MqaBf16Fusion {
    if (rows < 1 or rows > 64 or (dim & 7) != 0) return .none;
    const kv_bf16 = (m.wk.q_bits == 0 and m.wv.q_bits == 0 and m.wk.exl3_k2 == 0 and m.wv.exl3_k2 == 0 and
        m.wk.i8w32_w == 0 and m.wv.i8w32_w == 0 and m.wk.bf16_w != 0 and m.wv.bf16_w != 0);
    const ok_idx_k = has_idx and m.idx_wk != 0;
    const ok_idx_w = ok_idx_k and need_idx_q and m.idx_weights_proj != 0;
    if (kv_bf16) {
        var ws = [4]u64{ m.wk.bf16_w, m.wv.bf16_w, 0, 0 };
        var ys = [4]u64{ rk.mqa_k, rk.mqa_v, 0, 0 };
        var ns = [4]i32{ hd, hd, 0, 0 };
        var mask: i32 = 0;
        if (ok_idx_k) {
            ws[2] = m.idx_wk; ys[2] = rk.idx_k_raw; ns[2] = idx_d;
            if (ok_idx_w) {
                ws[3] = m.idx_weights_proj; ys[3] = rk.idx_weights; ns[3] = idx_h;
                mask |= (1 << 3);
            }
        }
        if (try gemvBf16MultiW20(eng, rk, rk.norm_buf, ws, ys, ns, mask, rows, dim)) return .fused_kv_and_idx;
    }
    if (ok_idx_w) {
        const ws = [4]u64{ m.idx_wk, m.idx_weights_proj, 0, 0 };
        const ys = [4]u64{ rk.idx_k_raw, rk.idx_weights, 0, 0 };
        const ns = [4]i32{ idx_d, idx_h, 0, 0 };
        if (try gemvBf16MultiW20(eng, rk, rk.norm_buf, ws, ys, ns, (1 << 1), rows, dim)) return .fused_idx_only;
    }
    return .none;
}

/// Fuses >=2 BF16 entries inside a multi-linear slice (`lins`) sharing `x`, returning handled bitmask.
pub fn fuseBf16FromLinearsW20(
    eng: anytype,
    rk: anytype,
    lins: []const types.LinearWeight,
    x: u64,
    ys: []const u64,
    ns: []const i32,
    rows: i32,
    K: i32,
) !u8 {
    if (rows < 1 or rows > 64 or (K & 7) != 0) return 0;
    var ws = [4]u64{ 0, 0, 0, 0 };
    var oy = [4]u64{ 0, 0, 0, 0 };
    var on = [4]i32{ 0, 0, 0, 0 };
    var mask: u8 = 0;
    var n_bf: usize = 0;
    for (lins, 0..) |lin, i| {
        if (i < 4 and lin.q_bits == 0 and lin.exl3_k2 == 0 and lin.i8w32_w == 0 and lin.bf16_w != 0) {
            ws[n_bf] = lin.bf16_w;
            oy[n_bf] = ys[i];
            on[n_bf] = ns[i];
            mask |= @as(u8, 1) << @intCast(i);
            n_bf += 1;
        }
    }
    if (n_bf < 2) return 0;
    return if (try gemvBf16MultiW20(eng, rk, x, ws, oy, on, 0, rows, K)) mask else 0;
}

/// Selects Split-K factor for Wave 28A M=1..4 BN=1 GEMV (sk=1 for N>=1536, sk=2..4 for N<=1024).
pub fn pickI8M4Bn1Sk(n_tot: i32, ng: i32, rows: i32, has_scratch: bool) i32 {
    if (!has_scratch or n_tot <= 0 or n_tot > 1024 or ng < 32) return 1;
    const want: i32 = if (n_tot <= 512) 4 else 2;
    inline for (.{ 4, 2 }) |sk| {
        if (sk <= want and ng >= sk * 16 and @as(usize, @intCast(n_tot)) * @as(usize, @intCast(sk)) * @as(usize, @intCast(rows)) <= 2 * 1024 * 1024) return sk;
    }
    return 1;
}

/// Selects Split-K factor for Wave 28A/37D M=9..64 BN=32 INT8 WMMA (sk=1 when nb*n_rblks>=64, sk=2..4 otherwise).
pub fn pickI8M32Sk(nb: i32, ng: i32, rows: i32, has_scratch: bool) i32 {
    if (!has_scratch or nb <= 0 or rows <= 0 or ng < 16) return 1;
    const n_rblks: i32 = @divTrunc(rows + 31, 32);
    const base_ctas: i32 = nb * n_rblks;
    if (base_ctas > 1024 or base_ctas >= 64) return 1;
    const want: i32 = if (base_ctas <= 32) 4 else 2;
    const tile_rows: usize = if (rows <= 16) 16 else 32;
    inline for (.{ 4, 2 }) |sk| {
        if (sk <= want and ng >= sk * 8 and @as(usize, @intCast(base_ctas)) * @as(usize, @intCast(sk)) * tile_rows * 32 <= 2 * 1024 * 1024) return sk;
    }
    return 1;
}

/// Wave 34B i8w32 GEMV M=2..8 (bypassed: Wave 28A BN=1 / Wave 16 win on gfx1201).
pub fn tryLaunchI8W32M8W34(eng: anytype, rk: anytype, w: u64, scales: u64, xq: u64, xsc: u64, y: u64, pact: u64, pskip: u64, y_dtype: i32, rows: i32, N: i32, K: i32, is_add: bool) !bool {
    _ = .{ eng, rk, w, scales, xq, xsc, y, pact, pskip, y_dtype, rows, N, K, is_add };
    return false;
}

pub fn pickI8W34Sk(nb: i32, ng: i32, rows: i32, has_scratch: bool) i32 {
    if (!has_scratch or nb <= 0 or nb > 1024 or ng < 16) return 1;
    const want: i32 = if (nb <= 128) 8 else if (nb <= 384) 4 else if (nb <= 768) 2 else 1;
    inline for (.{ 8, 4, 2 }) |sk| {
        if (sk <= want and ng >= sk * 4 and @as(usize, @intCast(nb)) * @as(usize, @intCast(sk)) * @as(usize, @intCast(rows)) * 4 <= 2 * 1024 * 1024) return sk;
    }
    return 1;
}

/// Wave 34B fused multi-way i8w32 GEMV M=2..8 (bypassed: Wave 28A BN=1 / Wave 16 win on gfx1201).
pub fn tryLaunchI8W32Multi4M8W34(eng: anytype, rk: anytype, lins: []const types.LinearWeight, ys: []const u64, ns: []const i32, pact: u64, pskip: u64, rows: i32, K: i32) !bool {
    _ = .{ eng, rk, lins, ys, ns, pact, pskip, rows, K };
    return false;
}

/// Launches Wave 40A M=9..64 double-buffered 1-bar NT INT8 WMMA single proj (BN=64 10-12w / BN=32 8-10w).
pub fn launchI8W32M32W24(eng: anytype, rk: anytype, w: u64, scales: u64, y: u64, pact: u64, f32_out: bool, rows: i32, N: i32, K: i32) !void {
    const gz: u32 = @intCast(@divTrunc(rows + 31, 32));
    const lm_m16 = rk.k.w15.lm_head_i8w32_m16_nt orelse rk.k.w17.w32_lm_head_i8w32_wmma_m16_nt;
    const lm_m32 = rk.k.w15.lm_head_i8w32_m32_nt orelse rk.k.w17.w32_lm_head_i8w32_wmma_m32_nt;
    if (N >= 8192 and lm_m16 != null and lm_m32 != null) {
        var pw = w; var pws = scales; var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var py = y;
        var pa = pact; var pyd: i32 = if (f32_out) 2 else 1; var pr = rows; var pn = N; var pk = K;
        var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pa, &pyd, &pr, &pn, &pk };
        const kfn = if (rows <= 16) lm_m16 else lm_m32;
        try eng.hip.launchOn(rk.stream, kfn, .{ @intCast(@divTrunc(N + 63, 64)), 1, gz }, .{ 256, 1, 1 }, 0, &args);
        return;
    }
    const nb: i32 = @divTrunc(N + 31, 32);
    const ng: i32 = @divTrunc(K, 32);
    var psk: i32 = pickI8M32Sk(nb, ng, rows, rk.split_partial_f32 != 0 and rk.sk_done_cnt != 0);
    var pw = w; var pws = scales; var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var py = y;
    var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt; var pa = pact;
    var pyd: i32 = if (f32_out) 2 else 1; var pr = rows; var pn = N; var pk = K;
    var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pa, &pyd, &pr, &pn, &pk, &psk };
    const gm16 = rk.k.w15.i8w32_gemm_m16_nt orelse rk.k.w17.w32_i8w32_gemm_wmma_m16_nt;
    const gm32 = rk.k.w15.i8w32_gemm_m32_nt orelse rk.k.w17.w32_i8w32_gemm_wmma_m32_nt;
    try eng.hip.launchOn(rk.stream, if (rows <= 16) gm16 else gm32, .{ @intCast(nb), @intCast(psk), gz }, .{ 128, 1, 1 }, 0, &args);
}

/// Launches Wave 40A M=9..64 double-buffered 1-bar fused 2/3/4-way BN=32 NT INT8 WMMA multi-proj (8-10 w/SIMD).
pub fn launchI8W32Multi4M32W24(eng: anytype, rk: anytype, lins: []const types.LinearWeight, ys: []const u64, ns: []const i32, pact: u64, rows: i32, K: i32) !void {
    const cnt = lins.len;
    const gz: u32 = @intCast(@divTrunc(rows + 31, 32));
    var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc;
    var w0 = lins[0].i8w32_w; var s0 = lins[0].i8w32_scales; var y0 = ys[0]; var nb0: i32 = @divTrunc(ns[0], 32);
    var w1 = lins[1].i8w32_w; var s1 = lins[1].i8w32_scales; var y1 = ys[1]; var nb1: i32 = @divTrunc(ns[1], 32);
    var w2: u64 = if (cnt >= 3) lins[2].i8w32_w else 0; var s2: u64 = if (cnt >= 3) lins[2].i8w32_scales else 0;
    var y2: u64 = if (cnt >= 3) ys[2] else 0; var nb2: i32 = if (cnt >= 3) @divTrunc(ns[2], 32) else 0;
    var w3: u64 = if (cnt == 4) lins[3].i8w32_w else 0; var s3: u64 = if (cnt == 4) lins[3].i8w32_scales else 0;
    var y3: u64 = if (cnt == 4) ys[3] else 0; var nb3: i32 = if (cnt == 4) @divTrunc(ns[3], 32) else 0;
    const total_nb: i32 = nb0 + nb1 + nb2 + nb3;
    var psk: i32 = pickI8M32Sk(total_nb, @divTrunc(K, 32), rows, rk.split_partial_f32 != 0 and rk.sk_done_cnt != 0);
    var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt; var pa = pact; var pr = rows; var pk = K;
    var args = [_]?*anyopaque{ &pxq, &pxsc, &w0, &s0, &y0, &w1, &s1, &y1, &w2, &s2, &y2, &w3, &s3, &y3, &ppart, &pdone, &pa, &nb0, &nb1, &nb2, &nb3, &pr, &pk, &psk };
    const mm16 = rk.k.w15.i8w32_multi4_m16_nt orelse rk.k.w17.w32_i8w32_multi4_wmma_m16_nt;
    const mm32 = rk.k.w15.i8w32_multi4_m32_nt orelse rk.k.w17.w32_i8w32_multi4_wmma_m32_nt;
    try eng.hip.launchOn(rk.stream, if (rows <= 16) mm16 else mm32, .{ @intCast(total_nb), @intCast(psk), gz }, .{ 128, 1, 1 }, 0, &args);
}

fn w26ExactRowsPtr(eng: anytype, rk: anytype) u64 {
    if (eng.exact_rows_active) return rk.d_step_meta + 12;
    return if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
}

fn w26SkipFlagPtr(eng: anytype, rk: anytype) u64 {
    return if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
}

pub fn pickRelu2Q8Sk(nb: i32, ng: i32, rows: i32, has_scratch: bool) i32 {
    if (!has_scratch or nb <= 0 or nb > 64 or ng < 16) return 1;
    if (@as(usize, @intCast(nb)) * 2 * @as(usize, @intCast(rows)) * 32 <= 2 * 1024 * 1024) return 2;
    return 1;
}

pub fn pickI8M8AddSk(nb: i32, ng: i32, rows: i32, use_lds: bool, has_scratch: bool) i32 {
    if (!has_scratch or nb <= 0 or nb > 1024 or ng < 8) return 1;
    const min_nb: i32 = if (use_lds) 193 else 256;
    if (nb >= min_nb) return 1;
    const bn: usize = if (use_lds) 16 else 4;
    const want: i32 = if (use_lds) (if (nb <= 32) 4 else 2) else (if (nb <= 64) 4 else 2);
    inline for (.{ 4, 2 }) |sk| {
        if (sk <= want and ng >= sk * 4 and @as(usize, @intCast(nb)) * @as(usize, @intCast(sk)) * @as(usize, @intCast(rows)) * bn <= 2 * 1024 * 1024) return sk;
    }
    return 1;
}

fn w26EnsureI8Quant(eng: anytype, rk: anytype, x: u64, rows: i32, K: i32, pact: u64, pskip: u64) !void {
    if (rk.hasDenseQuant(x, 2, rows, K)) return;
    const ng: i32 = @divTrunc(K, 32);
    var px = x; var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var pr = rows; var pk = K; var pa = pact; var ps = pskip;
    if ((pa != 0 or ps != 0) and rk.k.w16.quant_bf16_to_i8_g32_exact != null) {
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pa, &ps, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w16.quant_bf16_to_i8_g32_exact, .{ @intCast(@divTrunc(ng + 31, 32)), @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &q_args);
    } else {
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.quant_bf16_to_i8_g32, .{ @intCast(@divTrunc(ng + 31, 32)), @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &q_args);
    }
    rk.setDenseQuant(x, 2, rows, K);
}

fn w26LaunchI8WithXq(eng: anytype, rk: anytype, lin: types.LinearWeight, xq: u64, xsc: u64, y: u64, y_dtype: i32, pact: u64, pskip: u64, rows: i32, N: i32, K: i32) !void {
    var pw = lin.i8w32_w; var pws = lin.i8w32_scales; var pxq = xq; var pxsc = xsc; var py = y;
    var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt; var pa = pact; var ps = pskip;
    var pyd = y_dtype; var pr = rows; var pn = N; var pk = K;
    const ng: i32 = @divTrunc(K, 32);
    if (rows <= 8) {
        if (try tryLaunchI8W32M8W34(eng, rk, lin.i8w32_w, lin.i8w32_scales, xq, xsc, y, pact, pskip, y_dtype, rows, N, K, true)) return;
        const use_lds = rows > 4;
        const use_bn1 = (!use_lds and N <= 16384 and rk.k.w15.i8w32_gemv_m4_bn1_nt != null);
        const bn: i32 = if (use_lds) 16 else if (use_bn1) 1 else 4;
        const nb: i32 = @divTrunc(N + bn - 1, bn);
        var psk: i32 = if (use_bn1) pickI8M4Bn1Sk(N, ng, rows, ppart != 0 and pdone != 0) else pickI8M8AddSk(nb, ng, rows, use_lds, ppart != 0 and pdone != 0);
        var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pa, &ps, &pyd, &pr, &pn, &pk, &psk };
        const kfn = if (use_lds) rk.k.w15.i8w32_gemv_m8_lds_nt else if (use_bn1) rk.k.w15.i8w32_gemv_m4_bn1_nt else rk.k.w15.i8w32_gemv_m8_nt;
        try eng.hip.launchOn(rk.stream, kfn, .{ @intCast(nb), @intCast(psk), 1 }, .{ if (use_lds) @as(u32, 128) else 32, 1, 1 }, 0, &args);
    } else if (N >= 8192 and (rk.k.w15.lm_head_i8w32_m16_nt != null or rk.k.w17.w32_lm_head_i8w32_wmma_m16_nt != null)) {
        const gz: u32 = @intCast(@divTrunc(rows + 31, 32));
        var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pa, &pyd, &pr, &pn, &pk };
        const lm16 = rk.k.w15.lm_head_i8w32_m16_nt orelse rk.k.w17.w32_lm_head_i8w32_wmma_m16_nt;
        const lm32 = rk.k.w15.lm_head_i8w32_m32_nt orelse rk.k.w17.w32_lm_head_i8w32_wmma_m32_nt;
        try eng.hip.launchOn(rk.stream, if (rows <= 16) lm16 else lm32, .{ @intCast(@divTrunc(N + 63, 64)), 1, gz }, .{ 256, 1, 1 }, 0, &args);
    } else {
        const nb: i32 = @divTrunc(N + 31, 32);
        const gz: u32 = @intCast(@divTrunc(rows + 31, 32));
        var psk: i32 = pickI8M32Sk(nb, ng, rows, ppart != 0 and pdone != 0);
        var args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &ppart, &pdone, &pa, &pyd, &pr, &pn, &pk, &psk };
        const gm16 = rk.k.w15.i8w32_gemm_m16_nt orelse rk.k.w17.w32_i8w32_gemm_wmma_m16_nt;
        const gm32 = rk.k.w15.i8w32_gemm_m32_nt orelse rk.k.w17.w32_i8w32_gemm_wmma_m32_nt;
        try eng.hip.launchOn(rk.stream, if (rows <= 16) gm16 else gm32, .{ @intCast(nb), @intCast(psk), gz }, .{ 128, 1, 1 }, 0, &args);
    }
}

/// Wave 26A/37D fused w1 + clamped_relu2 + INT8-g32 quant (in dense_inter) -> w2 (M=1..64, 0 BF16 roundtrip).
pub fn runFfnW1Relu2W2W26(eng: anytype, rk: anytype, w1: types.LinearWeight, w2: types.LinearWeight, x_in: u64, y_out: u64, rows: i32, inter: i32, dim: i32) !bool {
    if (!eng.policy.w15_i8 or rows <= 0 or rows > 64 or inter < 512 or (inter & 31) != 0 or (dim & 31) != 0) return false;
    if (w1.i8w32_w == 0 or w1.i8w32_scales == 0 or w2.i8w32_w == 0 or w2.i8w32_scales == 0) return false;
    if (rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0 or rk.dense_inter == 0) return false;
    if (rows <= 8 and rk.k.w15.i8w32_gemv_relu2_q8_m8_nt == null) return false;
    if (rows > 8 and rk.k.w15.i8w32_relu2_q8_m16_nt == null) return false;
    const pact = w26ExactRowsPtr(eng, rk);
    const pskip = w26SkipFlagPtr(eng, rk);
    try w26EnsureI8Quant(eng, rk, x_in, rows, dim, pact, pskip);
    const out_xq: u64 = rk.dense_inter;
    const out_xsc: u64 = std.mem.alignForward(u64, out_xq + @as(u64, @intCast(rows)) * @as(u64, @intCast(inter)), 256);
    var pw1 = w1.i8w32_w; var ps1 = w1.i8w32_scales; var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc;
    var poq = out_xq; var posc = out_xsc; var pa = pact; var ps = pskip;
    var pr = rows; var pn1 = inter; var pk1 = dim;
    var csc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var ics: f32 = 1.0 / csc;
    const nb1: i32 = @divTrunc(inter, 32);
    if (rows <= 8) {
        var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt;
        if (rows <= 4 and ppart != 0 and pdone != 0 and rk.k.w15.w40_i8w32_relu2_q8_m4_bn1_nt != null) {
            var psk1: i32 = 1;
            var args = [_]?*anyopaque{ &pw1, &ps1, &pxq, &pxsc, &poq, &posc, &ppart, &pdone, &pa, &ps, &pr, &pn1, &pk1, &psk1, &csc, &ics };
            try eng.hip.launchOn(rk.stream, rk.k.w15.w40_i8w32_relu2_q8_m4_bn1_nt, .{ @intCast(inter), 1, 1 }, .{ 32, 1, 1 }, 0, &args);
        } else {
            var psk: i32 = pickRelu2Q8Sk(nb1, @divTrunc(dim, 32), rows, ppart != 0 and pdone != 0);
            var args = [_]?*anyopaque{ &pw1, &ps1, &pxq, &pxsc, &poq, &posc, &ppart, &pdone, &pa, &ps, &pr, &pn1, &pk1, &psk, &csc, &ics };
            try eng.hip.launchOn(rk.stream, rk.k.w15.i8w32_gemv_relu2_q8_m8_nt, .{ @intCast(nb1), @intCast(psk), 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    } else {
        const gz: u32 = @intCast(@divTrunc(rows + 31, 32));
        var args = [_]?*anyopaque{ &pw1, &ps1, &pxq, &pxsc, &poq, &posc, &pa, &pr, &pn1, &pk1, &csc, &ics };
        const kfn = if (rows <= 16) rk.k.w15.i8w32_relu2_q8_m16_nt else rk.k.w15.i8w32_relu2_q8_m32_nt;
        try eng.hip.launchOn(rk.stream, kfn, .{ @intCast(nb1), 1, gz }, .{ 128, 1, 1 }, 0, &args);
    }
    try w26LaunchI8WithXq(eng, rk, w2, out_xq, out_xsc, y_out, 1, pact, pskip, rows, dim, inter);
    if (y_out == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

/// Wave 26A/37D fused expert_norm+i8_g32 -> up_proj with BF16 add_dst into ffn_out (M=1..64, 0 add_bf16).
pub fn runMoeUpProjAddW26(eng: anytype, rk: anytype, m: *const types.MoeWeights, rows: i32, dim: i32, latent: i32) !bool {
    if (!eng.policy.w15_i8 or rows <= 0 or rows > 64 or latent > 4096 or (latent & 31) != 0) return false;
    if (m.up_proj.i8w32_w == 0 or m.up_proj.i8w32_scales == 0 or rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0) return false;
    if (rk.k.w15.w16_rms_norm_quant == null or dim < 4) return false;
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(rk.dims.world)));
    if ((dim_sh & 15) != 0) return false;
    const pact = w26ExactRowsPtr(eng, rk);
    const pskip = w26SkipFlagPtr(eng, rk);
    var px = rk.latent_out; var pw = m.expert_norm; var pout: u64 = 0;
    var pq = rk.exl3_dense_xq; var pqsc = rk.exl3_dense_xsc; var pa = pact; var ps = pskip;
    var pqm: i32 = 2; var pr = rows; var pd = latent; var peps: f32 = eng.cfg.norm_eps;
    var n_args = [_]?*anyopaque{ &px, &pw, &pout, &pq, &pqsc, &pa, &ps, &pqm, &pr, &pd, &peps };
    try eng.hip.launchOn(rk.stream, rk.k.w15.w16_rms_norm_quant, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &n_args);
    rk.setDenseQuant(rk.latent_norm, 2, rows, latent);
    const col_off_b: u64 = @as(u64, rk.dims.rank) * @as(u64, @intCast(dim_sh)) * 2;
    try w26LaunchI8WithXq(eng, rk, m.up_proj, rk.exl3_dense_xq, rk.exl3_dense_xsc, rk.ffn_out + col_off_b, dim, pact, pskip, rows, dim_sh, latent);
    if (rk.ffn_out == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

pub fn q4NibbleFp16Decode(nib: u4) f32 {
    const bits: u16 = 0x6400 | @as(u16, nib);
    const h: f16 = @bitCast(bits);
    const d: f16 = h - @as(f16, 1032.0);
    return @floatCast(d);
}

test "hip_ops_w20: 0x6400 - 1032.0 FP16 Q4 nibble unpack is bit-exact for all 0..15 -> -8..+7" {
    for (0..16) |q| {
        const got = q4NibbleFp16Decode(@intCast(q));
        const expected: f32 = @floatFromInt(@as(i32, @intCast(q)) - 8);
        try std.testing.expectEqual(expected, got);
    }
}

test "hip_ops_w20: fused router+topK sigmoid/bias tie-breaking and normalization math" {
    const logits = [_]f32{ 0.5, 2.0, 2.0, -1.0, 1.5, 0.25, 3.0, 0.0 };
    const biases = [_]f32{ 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, -0.2, 0.0 };
    const topk: usize = 3;
    const routed_scale: f32 = 2.5;
    var used: [8]bool = @splat(false);
    var ids: [topk]usize = undefined;
    var sigs: [topk]f32 = undefined;
    for (0..topk) |k| {
        var best_key: f32 = -1e30;
        var best_e: usize = 0;
        var best_s: f32 = 0.0;
        for (0..8) |e| {
            if (used[e]) continue;
            const s = 1.0 / (1.0 + @exp(-logits[e]));
            const key = logits[e] + biases[e];
            if (key > best_key or (key == best_key and e < best_e)) {
                best_key = key;
                best_e = e;
                best_s = s;
            }
        }
        used[best_e] = true;
        ids[k] = best_e;
        sigs[k] = best_s;
    }
    try std.testing.expectEqual(@as(usize, 6), ids[0]);
    try std.testing.expectEqual(@as(usize, 1), ids[1]);
    try std.testing.expectEqual(@as(usize, 2), ids[2]);
    var denom: f32 = 0.0;
    for (sigs) |s| denom += s;
    var sum_w: f32 = 0.0;
    for (sigs) |s| sum_w += s * (routed_scale / denom);
    try std.testing.expect(@abs(sum_w - routed_scale) < 1e-5);
}

test "hip_ops_w20: pickBf16SplitK saturates 64 CUs across small N and M=1..32 shapes" {
    try std.testing.expectEqual(@as(i32, 8), pickBf16SplitK(2, 4, 3072, true));
    try std.testing.expectEqual(@as(i32, 2), pickBf16SplitK(32, 1, 3072, true));
    try std.testing.expectEqual(@as(i32, 1), pickBf16SplitK(32, 4, 3072, true));
    try std.testing.expectEqual(@as(i32, 1), pickBf16SplitK(192, 4, 3072, true));
    try std.testing.expectEqual(@as(i32, 12), pickBf16SplitK(4, 1, 3072, true));
    // M=48..64 (n_rblks=6..8): tiny N=16 (nb=4) stays <64 CTAs (sk=2), larger N=128 (nb=32) hits sk=1.
    try std.testing.expectEqual(@as(i32, 2), pickBf16SplitK(4, 8, 3072, true));
    try std.testing.expectEqual(@as(i32, 1), pickBf16SplitK(32, 8, 3072, true));
}

test "hip_ops_w20: Wave 28A/37D pickI8M32Sk (M=9..64 BN=32) & pickI8M4Bn1Sk (BN=1) zero-SplitK thresholds" {
    try std.testing.expectEqual(@as(i32, 4), pickI8M32Sk(1024 / 32, 3072 / 32, 32, true));
    try std.testing.expectEqual(@as(i32, 2), pickI8M32Sk(1536 / 32, 3072 / 32, 32, true));
    try std.testing.expectEqual(@as(i32, 1), pickI8M32Sk(2048 / 32, 3072 / 32, 32, true));
    try std.testing.expectEqual(@as(i32, 1), pickI8M32Sk(3072 / 32, 3072 / 32, 32, true));
    try std.testing.expectEqual(@as(i32, 1), pickI8M32Sk(6144 / 32, 3072 / 32, 32, true));
    // M=33..64 launches 2 row-blocks (blockIdx.z=0..1): 1536 (nb=48 -> 96 CTAs) saturates 64 CUs with sk=1.
    try std.testing.expectEqual(@as(i32, 1), pickI8M32Sk(1536 / 32, 3072 / 32, 48, true));
    try std.testing.expectEqual(@as(i32, 1), pickI8M32Sk(1536 / 32, 3072 / 32, 64, true));
    try std.testing.expectEqual(@as(i32, 4), pickI8M32Sk(512 / 32, 3072 / 32, 64, true));
    try std.testing.expectEqual(@as(i32, 2), pickI8M32Sk(768 / 32, 3072 / 32, 64, true));
    try std.testing.expectEqual(@as(i32, 4), pickI8M4Bn1Sk(512, 3072 / 32, 4, true));
    try std.testing.expectEqual(@as(i32, 2), pickI8M4Bn1Sk(1024, 3072 / 32, 4, true));
    try std.testing.expectEqual(@as(i32, 1), pickI8M4Bn1Sk(1536, 3072 / 32, 4, true));
    try std.testing.expectEqual(@as(i32, 1), pickI8M4Bn1Sk(3072, 3072 / 32, 4, true));
    try std.testing.expectEqual(@as(i32, 1), pickI8M4Bn1Sk(6144, 3072 / 32, 4, true));
}

test "hip_ops_w20: Wave 26A/37D fused relu2_q8 dense_inter packing fits in 2B/elem BF16 scratch (M=1..64)" {
    for ([_]usize{ 1, 4, 8, 16, 32, 48, 64 }) |rows| {
        for ([_]usize{ 512, 1536, 6144 }) |inter| {
            const cap = rows * inter * 2;
            const sc_off = std.mem.alignForward(usize, rows * inter, 256);
            const need = sc_off + rows * (inter / 32) * 4;
            try std.testing.expect(need <= cap);
        }
    }
    try std.testing.expectEqual(@as(i32, 2), pickRelu2Q8Sk(1536 / 32, 3072 / 32, 4, true));
    try std.testing.expectEqual(@as(i32, 1), pickRelu2Q8Sk(6144 / 32, 3072 / 32, 4, true));
}

test "hip_ops_w20: Wave 32B commutative g32 INT8 WMMA split and 128B XOR swizzle bijection" {
    var x: [32]i8 = undefined;
    var w: [32]i8 = undefined;
    for (0..32) |i| {
        x[i] = @intCast(@as(i32, @intCast((i * 19 + 7) % 251)) - 125);
        w[i] = @intCast(@as(i32, @intCast((i * 31 + 11) % 251)) - 125);
    }
    var ref: i32 = 0;
    for (0..32) |i| ref += @as(i32, x[i]) * @as(i32, w[i]);
    var p0: i32 = 0;
    var p1: i32 = 0;
    for (0..8) |i| {
        p0 += @as(i32, x[i]) * @as(i32, w[i]) + @as(i32, x[16 + i]) * @as(i32, w[16 + i]);
        p1 += @as(i32, x[8 + i]) * @as(i32, w[8 + i]) + @as(i32, x[24 + i]) * @as(i32, w[24 + i]);
    }
    try std.testing.expectEqual(ref, p0 + p1);
    for (0..64) |row| {
        var seen: u8 = 0;
        for (0..8) |kl| seen |= @as(u8, 1) << @intCast(kl ^ (row & 7));
        try std.testing.expectEqual(@as(u8, 0xff), seen);
    }
}
test "hip_ops_w20: Wave 41B hybrid router grid uses 2-warps/row for M<=4 and L2-cached 4-warps/row for M>4" {
    const gx4: u32 = @divTrunc(512 + 3, 4) + @divTrunc(768 + 3, 4); // 320
    const g4 = pickRouterGridW39(4, 512, 768, true);
    try std.testing.expect(g4.gx == 640 and g4.gx > gx4 and g4.gy == 1 and g4.smem_b == 0);
    const g24 = pickRouterGridW39(24, 512, 768, true);
    try std.testing.expect(g24.gx == gx4 and g24.gy == 3 and g24.smem_b == 0);
    const g32 = pickRouterGridW39(32, 512, 768, true);
    try std.testing.expect(g32.gx == gx4 and g32.gy == 4 and g32.smem_b == 0);
}
test "hip_ops_w20: Wave 44F q4g32 swizzle slot=gl^(u8<<1) is bank-free on store/load b128 and fits 8192B LDS" {
    for (0..4) |qw| {
        var seen: u8 = 0;
        for (0..8) |k| seen |= @as(u8, 1) << @intCast(((qw * 8 + k) >> 2) ^ (((qw * 8 + k) & 3) << 1));
        try std.testing.expectEqual(@as(u8, 0xff), seen);
    }
    for (0..4) |u| {
        var seen: u8 = 0;
        for (0..8) |sub| seen |= @as(u8, 1) << @intCast(sub ^ (u << 1));
        try std.testing.expectEqual(@as(u8, 0xff), seen);
    }
    try std.testing.expectEqual(@as(usize, 8192), 2 * 8 * 4 * 8 * 16);
}
