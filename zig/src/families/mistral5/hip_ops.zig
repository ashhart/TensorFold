//! Mistral 5 HIP kernel launch wrappers (EXL3 MUL1/MUL24 dot2 + gfx1201 exl3_int8 WMMA, Int8W32, BF16, FP8, norms).
const types = @import("hip_types.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w18 = @import("hip_ops_w18.zig");
const ops_w20 = @import("hip_ops_w20.zig");

pub fn gemvLinear(eng: anytype, rk: anytype, lin: types.LinearWeight, x: u64, y: u64, N: i32, K: i32, f32_out: bool) !void {
    return gemvLinearRows(eng, rk, lin, x, y, 1, N, K, f32_out);
}

pub fn gemvLinearRows(eng: anytype, rk: anytype, lin: types.LinearWeight, x: u64, y: u64, rows: i32, N: i32, K: i32, f32_out: bool) !void {
    if (lin.q_bits != 0 and (rows <= 16 or (lin.i8w32_w == 0 and lin.w == 0 and lin.bf16_w == 0 and lin.exl3_k2 == 0))) {
        if (try ops_w15.gemvQ2Q4Linear(eng, rk, lin, x, y, rows, N, K, f32_out)) return;
    }
    if (lin.exl3_k2 != 0) {
        return gemvExl3Dense(eng, rk, lin, x, y, rows, N, K, if (f32_out) 2 else 1);
    }
    if (lin.i8w32_w != 0) {
        return gemvI8W32Rows(eng, rk, lin.i8w32_w, lin.i8w32_scales, x, y, rows, N, K, f32_out);
    }
    if (lin.bf16_w != 0) {
        return gemvBf16Rows(eng, rk, lin.bf16_w, x, y, rows, N, K, f32_out);
    }
    if (try ops_w15.gemvFp8W15(eng, rk, lin.w, lin.scale, x, y, rows, N, K, f32_out)) return;
    var pw = lin.w;
    var psc = lin.scale;
    var px = x;
    var py = y;
    var pr = rows;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &pr, &pn, &pk };
    const fn_h = if (f32_out) rk.k.fp8_gemv_f32out else rk.k.fp8_gemv;
    try eng.hip.launchOn(rk.stream, fn_h, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &args);
    if (y == rk.dense_q_src) rk.clearDenseQuant();
}

/// Fused 3-way (MQA qkv) or 4-way (GDP qkvg) EXL3 MUL24 k2=12 projection for rows 1..32 (falls back cleanly).
pub fn gemvLinearMulti(eng: anytype, rk: anytype, lins: []const types.LinearWeight, x: u64, ys: []const u64, ns: []const i32, rows: i32, K: i32) !void {
    const cnt = lins.len;
    var ok = (cnt == 3 or cnt == 4) and rows >= 1 and rows <= 32 and K >= 128 and (K & 127) == 0 and rk.exl3_multi_xh[0] != 0;
    if (ok) {
        for (0..cnt) |i| {
            if (!lins[i].exl3_mul24 or lins[i].exl3_k2 != 12 or (ns[i] & 127) != 0) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        if (try ops_w15.gemvI8W32MultiW15(eng, rk, lins, x, ys, ns, rows, K)) return;
        const bf_done = try ops_w20.fuseBf16FromLinearsW20(eng, rk, lins, x, ys, ns, rows, K);
        for (0..cnt) |i| {
            if ((bf_done & (@as(u8, 1) << @intCast(i))) == 0) try gemvLinearRows(eng, rk, lins[i], x, ys[i], rows, ns[i], K, false);
        }
        return;
    }
    var px = x;
    var s0 = lins[0].exl3_suh; var s1 = lins[1].exl3_suh; var s2 = lins[2].exl3_suh; var s3: u64 = if (cnt == 4) lins[3].exl3_suh else 0;
    var h0 = rk.exl3_multi_xh[0]; var h1 = rk.exl3_multi_xh[1]; var h2 = rk.exl3_multi_xh[2]; var h3: u64 = if (cnt == 4) rk.exl3_multi_xh[3] else 0;
    var pr = rows; var pk = K; var pcnt: i32 = @intCast(cnt);
    var r_args = [_]?*anyopaque{ &px, &s0, &s1, &s2, &s3, &h0, &h1, &h2, &h3, &pr, &pk, &pcnt };
    const fn_rot = if (rows > 16) rk.k.w15.exl3_rot_in_multi4_r32 else rk.k.exl3_rot_in_multi4;
    try eng.hip.launchOn(rk.stream, fn_rot, .{ @intCast(@divTrunc(@divTrunc(K, 128) + 3, 4)), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &r_args);
    var t0 = lins[0].exl3_trellis; var v0 = lins[0].exl3_svh; var y0 = ys[0]; var nb0: i32 = @divTrunc(ns[0], 128);
    var t1 = lins[1].exl3_trellis; var v1 = lins[1].exl3_svh; var y1 = ys[1]; var nb1: i32 = @divTrunc(ns[1], 128);
    var t2 = lins[2].exl3_trellis; var v2 = lins[2].exl3_svh; var y2 = ys[2]; var nb2: i32 = @divTrunc(ns[2], 128);
    var t3: u64 = if (cnt == 4) lins[3].exl3_trellis else 0;
    var v3: u64 = if (cnt == 4) lins[3].exl3_svh else 0;
    var y3: u64 = if (cnt == 4) ys[3] else 0;
    var nb3: i32 = if (cnt == 4) @divTrunc(ns[3], 128) else 0;
    const total_nb: i32 = nb0 + nb1 + nb2 + nb3;
    if (eng.policy.w15_exl3 and rows >= 17 and rows <= 32 and total_nb <= 1024 and @divTrunc(K, 16) >= 32) {
        var ppart = rk.split_partial_f32;
        var pdone = rk.sk_done_cnt;
        var psk: i32 = if (total_nb <= 24) 2 else 1;
        var m_args = [_]?*anyopaque{ &h0, &t0, &v0, &y0, &h1, &t1, &v1, &y1, &h2, &t2, &v2, &y2, &h3, &t3, &v3, &y3, &ppart, &pdone, &nb0, &nb1, &nb2, &nb3, &pr, &pk, &psk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.exl3_multi4_wmma_r32_k12_sk, .{ @intCast(total_nb), @intCast(psk), 1 }, .{ 256, 1, 1 }, 0, &m_args);
        return;
    }
    if (rows >= 5 and rows <= 16 and total_nb <= 1024 and @divTrunc(K, 16) >= 32) {
        var ppart = rk.split_partial_f32;
        var pdone = rk.sk_done_cnt;
        var psk: i32 = if (total_nb <= 24) 4 else if (total_nb <= 48) 2 else 1;
        var m_args = [_]?*anyopaque{ &h0, &t0, &v0, &y0, &h1, &t1, &v1, &y1, &h2, &t2, &v2, &y2, &h3, &t3, &v3, &y3, &ppart, &pdone, &nb0, &nb1, &nb2, &nb3, &pr, &pk, &psk };
        try eng.hip.launchOn(rk.stream, rk.k.w14.dense_multi4_r16_fp16_wmma_k12_sk, .{ @intCast(total_nb), @intCast(psk), 1 }, .{ 256, 1, 1 }, 0, &m_args);
        return;
    }
    if (rows == 1 and total_nb <= 1024 and @divTrunc(K, 16) >= 32) {
        var ppart = rk.split_partial_f32;
        var pdone = rk.sk_done_cnt;
        var psk: i32 = if (total_nb <= 24) 4 else if (total_nb <= 72) 2 else 1;
        var m_args = [_]?*anyopaque{ &h0, &t0, &v0, &y0, &h1, &t1, &v1, &y1, &h2, &t2, &v2, &y2, &h3, &t3, &v3, &y3, &ppart, &pdone, &nb0, &nb1, &nb2, &nb3, &pr, &pk, &psk };
        try eng.hip.launchOn(rk.stream, rk.k.w14.dense_multi4_r1_k12_sk, .{ @intCast(total_nb), @intCast(psk), 1 }, .{ 128, 1, 1 }, 0, &m_args);
        return;
    }
    var m_args = [_]?*anyopaque{ &h0, &t0, &v0, &y0, &h1, &t1, &v1, &y1, &h2, &t2, &v2, &y2, &h3, &t3, &v3, &y3, &nb0, &nb1, &nb2, &nb3, &pr, &pk };
    const fn_m = if (rows == 1) rk.k.exl3_mul24_dense_multi4_r1_k12 else rk.k.exl3_mul24_dense_multi4_r8_k12;
    try eng.hip.launchOn(rk.stream, fn_m, .{ @intCast(total_nb), 1, 1 }, .{ 128, 1, 1 }, 0, &m_args);
}

pub fn gemvExl3Dense(eng: anytype, rk: anytype, lin: types.LinearWeight, x: u64, y: u64, rows: i32, N: i32, K: i32, y_dtype: i32) !void {
    if (try ops_w18.gemvExl3DenseFp8W18(eng, rk, lin, x, y, rows, N, K, y_dtype)) return;
    const k2: i32 = lin.exl3_k2;
    const tw: i64 = 4 * @as(i64, k2);
    const n_tiles: i64 = if (lin.exl3_n_tiles > 0) lin.exl3_n_tiles else @divTrunc(@as(i64, N), 16);
    var stride_k: i64 = n_tiles * tw;
    var stride_nb: i64 = 8 * tw;
    const int8_thresh: i32 = if (lin.exl3_mul24 and k2 == 12) 33 else 17;
    if (eng.policy.exl3_int8 and rows >= int8_thresh) {
        rk.clearDenseQuant();
        var px = x; var psuh = lin.exl3_suh; var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var pxsum = rk.exl3_dense_xsum;
        var pr = rows; var pk = K;
        var r_args = [_]?*anyopaque{ &px, &psuh, &pxq, &pxsc, &pxsum, &pr, &pk };
        if (rows <= 128) {
            try eng.hip.launchOn(rk.stream, rk.k.exl3_rot_quant_i8, .{ @intCast(rows), 1, 1 }, .{ 32, 1, 1 }, 0, &r_args);
        } else {
            try eng.hip.launchOn(rk.stream, rk.k.exl3_rot_quant_i8, .{ @intCast(@divTrunc(rows + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &r_args);
        }
        var pt = lin.exl3_trellis; var psvh = lin.exl3_svh; var py = y; var pyd = y_dtype; var pn = N;
        if (lin.exl3_mul24 and k2 == 12) {
            if (rows >= 256 and rk.exl3_w_scratch != 0 and @as(usize, @intCast(N)) * @as(usize, @intCast(K)) <= rk.exl3_w_scratch_bytes) {
                var pw = rk.exl3_w_scratch;
                var d_args = [_]?*anyopaque{ &pt, &stride_k, &stride_nb, &pw, &pn, &pk };
                try eng.hip.launchOn(rk.stream, rk.k.exl3_mul24_dequant_k12_i8, .{ @intCast(@divTrunc(N, 128)), @intCast(@divTrunc(K, 16)), 1 }, .{ 256, 1, 1 }, 0, &d_args);
                var g_args = [_]?*anyopaque{ &pxq, &pxsc, &pxsum, &pw, &psvh, &py, &pyd, &pr, &pn, &pk };
                try eng.hip.launchOn(rk.stream, rk.k.w14.i8_wmma_gemm_k12_epi, .{ @intCast(@divTrunc(N, 128)), @intCast(@divTrunc(rows + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g_args);
                return;
            }
            var w_args = [_]?*anyopaque{ &pxq, &pxsc, &pxsum, &pt, &stride_k, &stride_nb, &psvh, &py, &pyd, &pr, &pn, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.w9_dense_i8_wmma_k12, .{ @intCast(@divTrunc(N, 128)), @intCast(@divTrunc(rows + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &w_args);
            return;
        }
        var pk2 = k2;
        var w_args = [_]?*anyopaque{ &pxq, &pxsc, &pxsum, &pt, &stride_k, &stride_nb, &psvh, &py, &pyd, &pr, &pn, &pk, &pk2 };
        const fn_h = if (lin.exl3_mul24) rk.k.exl3_mul24_dense_i8_wmma else rk.k.exl3_dense_i8_wmma;
        try eng.hip.launchOn(rk.stream, fn_h, .{ @intCast(@divTrunc(N, 128)), 1, 1 }, .{ 256, 1, 1 }, 0, &w_args);
        return;
    }
    if (eng.policy.w15_exl3 and rows == 1 and lin.exl3_mul24 and k2 == 12 and K >= 128 and (K & 127) == 0) {
        const nb = @divTrunc(N, 128);
        if (nb <= 1024) {
            const sk = pickDenseSk(1, nb, K);
            var px = x; var psuh = lin.exl3_suh; var pxh0: u64 = 0; var pt = lin.exl3_trellis; var psvh = lin.exl3_svh;
            var py = y; var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt;
            var pyd = y_dtype; var pn = N; var pk = K; var psk = sk;
            var l_args = [_]?*anyopaque{ &px, &psuh, &pxh0, &pt, &stride_k, &stride_nb, &psvh, &py, &ppart, &pdone, &pyd, &pn, &pk, &psk };
            try eng.hip.launchOn(rk.stream, rk.k.w15.exl3_dense_r1_k12_sk, .{ @intCast(nb), @intCast(sk), 1 }, .{ 128, 1, 1 }, 0, &l_args);
            return;
        }
    }
    var px = x; var psuh = lin.exl3_suh; var pxh = rk.exl3_dense_xh; var pr = rows; var pk = K;
    var r_args = [_]?*anyopaque{ &px, &psuh, &pxh, &pr, &pk };
    try eng.hip.launchOn(rk.stream, rk.k.exl3_rot_in, .{ @intCast(@divTrunc(K + 511, 512)), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &r_args);
    if (rows <= 32 and lin.exl3_mul24 and k2 == 12 and K >= 128) {
        var pt = lin.exl3_trellis; var psvh = lin.exl3_svh; var py = y; var pyd = y_dtype; var pn = N;
        const nb = @divTrunc(N, 128);
        if (nb <= 1024) {
            const sk = pickDenseSk(rows, nb, K);
            var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt; var psk = sk;
            var l_args = [_]?*anyopaque{ &pxh, &pt, &stride_k, &stride_nb, &psvh, &py, &ppart, &pdone, &pyd, &pr, &pn, &pk, &psk };
            if (eng.policy.w15_exl3 and rows >= 17) {
                try eng.hip.launchOn(rk.stream, rk.k.w15.exl3_dense_wmma_r32_k12_sk, .{ @intCast(nb), @intCast(sk), 1 }, .{ 256, 1, 1 }, 0, &l_args);
                return;
            } else if (rows >= 5 and rows <= 16) {
                try eng.hip.launchOn(rk.stream, rk.k.w14.dense_r16_fp16_wmma_k12_sk, .{ @intCast(nb), @intCast(sk), 1 }, .{ 256, 1, 1 }, 0, &l_args);
                return;
            } else if (rows <= 4) {
                const fn_sk = if (rows == 1) rk.k.exl3_mul24_dense_r1_k12_sk else rk.k.exl3_mul24_dense_r4_k12_sk;
                try eng.hip.launchOn(rk.stream, fn_sk, .{ @intCast(nb), @intCast(sk), 1 }, .{ 128, 1, 1 }, 0, &l_args);
                return;
            }
        }
        var l_args = [_]?*anyopaque{ &pxh, &pt, &stride_k, &stride_nb, &psvh, &py, &pyd, &pr, &pn, &pk };
        const rh: u32 = @intCast(@min(rows, 8));
        try eng.hip.launchOn(rk.stream, rk.k.exl3_mul24_dense_fast_k12, .{ @intCast(nb), 1, 1 }, .{ 256, 1, 1 }, 8 * rh * 128 * 4, &l_args);
        return;
    }
    if (rows <= 4 and lin.exl3_mul24) {
        const split_k = pickDenseSplitK(1, N, K);
        const total_floats: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(split_k)) * @as(usize, @intCast(N));
        if (total_floats <= 1024 * 1024) {
            var pt = lin.exl3_trellis;
            var psvh = lin.exl3_svh;
            var ppart = rk.split_partial_f32;
            var pn = N;
            var psk = split_k;
            const total_items: i32 = @divTrunc(N, 128) * split_k;
            if (k2 == 12) {
                var l_args = [_]?*anyopaque{ &pxh, &pt, &stride_k, &stride_nb, &psvh, &ppart, &pr, &pn, &pk, &psk };
                const fn_k12 = if (rows == 1) rk.k.exl3_mul24_dense_dot2_k12 else rk.k.exl3_mul24_dense_dot2_mr4_k12;
                try eng.hip.launchOn(rk.stream, fn_k12, .{ @intCast(@divTrunc(total_items + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &l_args);
            } else {
                var pk2 = k2;
                var l_args = [_]?*anyopaque{ &pxh, &pt, &stride_k, &stride_nb, &psvh, &ppart, &pr, &pn, &pk, &pk2, &psk };
                try eng.hip.launchOn(rk.stream, rk.k.exl3_mul24_dense_dot2_mr, .{ @intCast(@divTrunc(total_items + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &l_args);
            }
            if (y_dtype == 2) {
                try reduceF32ToF32(eng, rk, rk.split_partial_f32, y, rows, split_k, N);
            } else {
                try reduceF32ToBf16(eng, rk, rk.split_partial_f32, y, rows, split_k, N);
            }
            return;
        }
    }
    if (rows <= 3) {
        const split_k = pickDenseSplitK(rows, N, K);
        if (split_k > 1) {
            var pt = lin.exl3_trellis;
            var psvh = lin.exl3_svh;
            var ppart = rk.split_partial_f32;
            var pn = N;
            var pk2 = k2;
            var psk = split_k;
            var l_args = [_]?*anyopaque{ &pxh, &pt, &stride_k, &stride_nb, &psvh, &ppart, &pr, &pn, &pk, &pk2, &psk };
            const fn_h = if (lin.exl3_mul24) rk.k.exl3_mul24_dense_dot2_split else rk.k.exl3_dense_dot2_split;
            const total_items: i32 = @divTrunc(N, 128) * rows * split_k;
            try eng.hip.launchOn(rk.stream, fn_h, .{ @intCast(@divTrunc(total_items + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &l_args);
            if (y_dtype == 2) {
                try reduceF32ToF32(eng, rk, rk.split_partial_f32, y, rows, split_k, N);
            } else {
                try reduceF32ToBf16(eng, rk, rk.split_partial_f32, y, rows, split_k, N);
            }
            return;
        }
    }
    var pt = lin.exl3_trellis;
    var psvh = lin.exl3_svh;
    var py = y;
    var pyd = y_dtype;
    var pn = N;
    var pk2 = k2;
    var l_args = [_]?*anyopaque{ &pxh, &pt, &stride_k, &stride_nb, &psvh, &py, &pyd, &pr, &pn, &pk, &pk2 };
    const fn_h = if (lin.exl3_mul24) rk.k.exl3_mul24_dense_dot2 else rk.k.exl3_dense_dot2;
    const total_items: i32 = @divTrunc(N, 128) * rows;
    try eng.hip.launchOn(rk.stream, fn_h, .{ @intCast(@divTrunc(total_items + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &l_args);
}

fn pickDenseSk(rows: i32, nb: i32, K: i32) i32 {
    const nkt = @divTrunc(K, 16);
    const want: i32 = if (nb <= 4) 8 else if (nb <= 16) 4 else if (nb <= 32) 2 else 1;
    inline for (.{ 8, 4, 2 }) |sk| {
        if (sk <= want and nkt >= sk * 4 and @as(usize, @intCast(nb * sk * rows)) * 128 <= 2 * 1024 * 1024) return sk;
    }
    return 1;
}

fn pickDenseSplitK(rows: i32, N: i32, K: i32) i32 {
    if (rows <= 0 or N < 128 or K < 128) return 1;
    const nb = @divTrunc(N, 128);
    if (rows * nb >= 64) return 1;
    const nkt = @divTrunc(K, 16);
    const max_floats: usize = 1024 * 1024;
    const base_floats: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(N));
    inline for (.{ 8, 4, 2 }) |sk| {
        if (nkt >= sk * 4 and rows * nb * sk <= 256 and base_floats * sk <= max_floats) return sk;
    }
    return 1;
}

pub fn reduceF32ToBf16(eng: anytype, rk: anytype, partials: u64, out: u64, rows: i32, n_partials: i32, dim: i32) !void {
    var pp = partials; var po = out; var pr = rows; var pnp = n_partials; var pd = dim;
    var args = [_]?*anyopaque{ &pp, &po, &pr, &pnp, &pd };
    if ((dim & 3) == 0) {
        const tot4: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(@divTrunc(dim, 4)));
        try eng.hip.launchOn(rk.stream, rk.k.w9_reduce_f32_to_bf16, .{ @intCast((tot4 + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        return;
    }
    const total: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(dim));
    try eng.hip.launchOn(rk.stream, rk.k.reduce_f32_to_bf16, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn reduceF32ToBf16Masked(eng: anytype, rk: anytype, partials: u64, out: u64, trellis_ptrs: u64, rows: i32, topk: i32, split_k: i32, dim: i32, num_experts: i32) !void {
    if ((dim & 3) == 0) {
        var pp = partials; var po = out; var pids = rk.top_ids; var pptrs = trellis_ptrs;
        var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
        var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
        var pr = rows; var ptk = topk; var psk = split_k; var pd = dim; var pe = num_experts;
        var args = [_]?*anyopaque{ &pp, &po, &pids, &pptrs, &pact, &pskip, &pr, &ptk, &psk, &pd, &pe };
        const tot4: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(@divTrunc(dim, 4)));
        try eng.hip.launchOn(rk.stream, rk.k.w12_reduce_f32_to_bf16_masked, .{ @intCast((tot4 + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        return;
    }
    try reduceF32ToBf16(eng, rk, partials, out, rows, topk * split_k, dim);
}

pub fn reduceF32ToF32(eng: anytype, rk: anytype, partials: u64, out: u64, rows: i32, n_partials: i32, dim: i32) !void {
    var pp = partials; var po = out; var pr = rows; var pnp = n_partials; var pd = dim;
    var args = [_]?*anyopaque{ &pp, &po, &pr, &pnp, &pd };
    if ((dim & 3) == 0) {
        const tot4: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(@divTrunc(dim, 4)));
        try eng.hip.launchOn(rk.stream, rk.k.w9_reduce_f32_to_f32, .{ @intCast((tot4 + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        return;
    }
    const total: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(dim));
    try eng.hip.launchOn(rk.stream, rk.k.reduce_f32_to_f32, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn runExl3MoeW1(eng: anytype, rk: anytype, t: *const types.Exl3ExpertTable, rows: i32, topk: i32, hidden_e: i32, latent: i32) !void {
    var px = rk.exl3_rot_in;
    var pptrs = t.w1_trellis_ptrs;
    var psvh = t.w1_svh;
    var pids = rk.top_ids;
    var po = rk.moe_inter;
    var pr = rows;
    var ptk = topk;
    var pn = hidden_e;
    var pk = latent;
    var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
    var pinv: f32 = 1.0 / psc;
    const n_w1: i32 = @divTrunc(hidden_e + 127, 128) * rows * topk;
    if (t.w1_mul24 and t.w1_uniform_k2 == 6) {
        var args = [_]?*anyopaque{ &px, &pptrs, &psvh, &pids, &po, &pr, &ptk, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.exl3_mul24_moe_w1_fast_k6, .{ @intCast(@divTrunc(n_w1 + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        return;
    }
    var pk2 = t.w1_k2;
    var args = [_]?*anyopaque{ &px, &pptrs, &pk2, &psvh, &pids, &po, &pr, &ptk, &pn, &pk, &psc, &pinv };
    const fn_w1 = if (t.w1_mul24) rk.k.exl3_mul24_moe_w1_relu2 else rk.k.exl3_moe_w1_relu2;
    try eng.hip.launchOn(rk.stream, fn_w1, .{ @intCast(@divTrunc(n_w1 + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
}

pub fn runExl3MoeW2Split(eng: anytype, rk: anytype, t: *const types.Exl3ExpertTable, rows: i32, topk: i32, latent: i32, hidden_e: i32, split_k: i32) !void {
    if (t.w2_mul24) {
        {
            var px = rk.moe_inter;
            var pids = rk.top_ids;
            var psuh = t.w2_suh;
            var prot = rk.exl3_inter_rot;
            var pr = rows;
            var ptk = topk;
            var pk = hidden_e;
            var r_args = [_]?*anyopaque{ &px, &pids, &psuh, &prot, &pr, &ptk, &pk };
            const n_rot: i32 = rows * topk * @divTrunc(hidden_e, 128);
            try eng.hip.launchOn(rk.stream, rk.k.exl3_moe_rot_slots, .{ @intCast(@divTrunc(n_rot + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &r_args);
        }
        var prot = rk.exl3_inter_rot;
        var ppart = rk.split_partial_f32;
        var pptrs = t.w2_trellis_ptrs;
        var psvh = t.w2_svh;
        var pids = rk.top_ids;
        var pwts = rk.top_weights;
        var pr = rows;
        var ptk = topk;
        var pn = latent;
        var pk = hidden_e;
        var psk = split_k;
        const total_items: i32 = rows * topk * @divTrunc(latent, 128) * split_k;
        if (t.w2_uniform_k2 == 7) {
            var args = [_]?*anyopaque{ &prot, &ppart, &pptrs, &psvh, &pids, &pwts, &pr, &ptk, &pn, &pk, &psk };
            try eng.hip.launchOn(rk.stream, rk.k.exl3_mul24_moe_w2_fast_k7, .{ @intCast(@divTrunc(total_items + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        } else {
            var pk2 = t.w2_k2;
            var args = [_]?*anyopaque{ &prot, &ppart, &pptrs, &pk2, &psvh, &pids, &pwts, &pr, &ptk, &pn, &pk, &psk };
            try eng.hip.launchOn(rk.stream, rk.k.exl3_mul24_moe_w2_prerot_split, .{ @intCast(@divTrunc(total_items + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        }
        try reduceF32ToBf16(eng, rk, rk.split_partial_f32, rk.latent_out, rows, topk * split_k, latent);
        return;
    }
    var px = rk.moe_inter;
    var ppart = rk.split_partial_f32;
    var pptrs = t.w2_trellis_ptrs;
    var pk2 = t.w2_k2;
    var psuh = t.w2_suh;
    var psvh = t.w2_svh;
    var pids = rk.top_ids;
    var pwts = rk.top_weights;
    var pr = rows;
    var ptk = topk;
    var pn = latent;
    var pk = hidden_e;
    var psk = split_k;
    var args = [_]?*anyopaque{ &px, &ppart, &pptrs, &pk2, &psuh, &psvh, &pids, &pwts, &pr, &ptk, &pn, &pk, &psk };
    const total_items: i32 = rows * topk * @divTrunc(latent, 128) * split_k;
    try eng.hip.launchOn(rk.stream, rk.k.exl3_moe_w2_split, .{ @intCast(@divTrunc(total_items + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    try reduceF32ToBf16(eng, rk, rk.split_partial_f32, rk.latent_out, rows, topk * split_k, latent);
}

/// Expert-bucketed flat-tiled INT8 WMMA MoE prefill (M=128 W1 K2=6, M=64 W2 K2=7).
pub fn runExl3MoePrefillWmma(eng: anytype, rk: anytype, t: *const types.Exl3ExpertTable, rows: i32, topk: i32, hidden_e: i32, latent: i32, num_experts: i32) !void {
    const pairs: i32 = rows * topk;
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
        var ptd = tile_desc_128; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets; var pcnt = rk.moe_ecounts; var psp = rk.moe_spairs;
        var po = rk.moe_inter; var pn = hidden_e; var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        var args = [_]?*anyopaque{ &pxq, &pxsc, &pxsum, &pptrs, &psvh, &ptd, &pnact, &poff, &pcnt, &psp, &po, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w14.moe_w1_i8_wmma_k6, .{ @intCast(@divTrunc(hidden_e, 128)), gy_w1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var px = rk.moe_inter; var pids = rk.top_ids; var psp = rk.moe_spairs; var pnact = rk.moe_nactive; var psuh = t.w2_suh;
        var pxq = rk.moe_xq; var pxsc = rk.moe_xsc; var pxsum = rk.moe_xsum; var pr = rows; var ptk = topk; var pk = hidden_e; var pidx: i32 = 1;
        var args = [_]?*anyopaque{ &px, &pids, &psp, &pnact, &psuh, &pxq, &pxsc, &pxsum, &pr, &ptk, &pk, &pidx };
        try eng.hip.launchOn(rk.stream, rk.k.w14.moe_rot_quant_i8, .{ @intCast(pairs), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pxq = rk.moe_xq; var pxsc = rk.moe_xsc; var pxsum = rk.moe_xsum; var pptrs = t.w2_trellis_ptrs; var psvh = t.w2_svh;
        var ptd = tile_desc_64; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets; var pcnt = rk.moe_ecounts; var psp = rk.moe_spairs;
        var pwts = rk.top_weights; var ppart = rk.split_partial_f32; var pn = latent; var pk = hidden_e;
        var args = [_]?*anyopaque{ &pxq, &pxsc, &pxsum, &pptrs, &psvh, &ptd, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w14.moe_w2_i8_wmma_k7, .{ @intCast(@divTrunc(latent, 128)), gy_w2, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    try reduceF32ToBf16Masked(eng, rk, rk.split_partial_f32, rk.latent_out, t.w2_trellis_ptrs, rows, topk, 1, latent, num_experts);
}

pub fn gemvI8W32Rows(eng: anytype, rk: anytype, w: u64, scales: u64, x: u64, y: u64, rows: i32, N: i32, K: i32, f32_out: bool) !void {
    if (try ops_w15.gemvI8W32W15(eng, rk, w, scales, x, y, rows, N, K, f32_out)) return;
    var pw = w; var psc = scales; var px = x; var py = y; var pr = rows; var pn = N; var pk = K;
    var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &pr, &pn, &pk };
    if (f32_out and rows >= 1 and rows <= 16 and (K & 31) == 0) {
        try eng.hip.launchOn(rk.stream, rk.k.w11_i8w32_gemv_mr_nt, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        return;
    }
    try eng.hip.launchOn(rk.stream, if (f32_out) rk.k.i8w32_gemv_f32out else rk.k.i8w32_gemv, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &args);
}

pub fn gemvBf16(eng: anytype, rk: anytype, w: u64, x: u64, y: u64, N: i32, K: i32, f32_out: bool) !void {
    return gemvBf16Rows(eng, rk, w, x, y, 1, N, K, f32_out);
}

pub fn gemvBf16Rows(eng: anytype, rk: anytype, w: u64, x: u64, y: u64, rows: i32, N: i32, K: i32, f32_out: bool) !void {
    if (rows >= 1 and rows <= 64 and N <= 1536 and (K & 7) == 0) {
        if (try ops_w20.gemvBf16SkW21(eng, rk, w, x, y, rows, N, K, f32_out)) return;
    }
    if (rows >= 17 and (K & 15) == 0) {
        var pw = w; var px = x; var py = y; var pyd: i32 = if (f32_out) 2 else 1; var pr = rows; var pn = N; var pk = K;
        var args = [_]?*anyopaque{ &pw, &px, &py, &pyd, &pr, &pn, &pk };
        if (rows >= 128 and N >= 512 and rk.k.w17.w31_bf16_gemm_wmma_128x128 != null) { try eng.hip.launchOn(rk.stream, rk.k.w17.w31_bf16_gemm_wmma_128x128, .{ @intCast(@divTrunc(N + 127, 128)), @intCast(@divTrunc(rows + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &args); }
        else if (rk.k.w17.w31_bf16_gemm_wmma_64x64 != null) { try eng.hip.launchOn(rk.stream, rk.k.w17.w31_bf16_gemm_wmma_64x64, .{ @intCast(@divTrunc(N + 63, 64)), @intCast(@divTrunc(rows + 63, 64)), 1 }, .{ 256, 1, 1 }, 0, &args); }
        else try eng.hip.launchOn(rk.stream, rk.k.w14.bf16_gemm_wmma_anyn, .{ @intCast(@divTrunc(N + 63, 64)), @intCast(@divTrunc(rows + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &args);
        return;
    }
    if (rows >= 5 and rows <= 16 and (K & 15) == 0 and K >= 128) {
        var pw = w; var px = x; var py = y; var pyd: i32 = if (f32_out) 2 else 1; var pr = rows; var pn = N; var pk = K;
        var args = [_]?*anyopaque{ &pw, &px, &py, &pyd, &pr, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w14.bf16_gemm_wmma_r16, .{ @intCast(@divTrunc(N + 15, 16)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        return;
    }
    var pw = w; var px = x; var py = y; var pr = rows; var pn = N; var pk = K;
    var args = [_]?*anyopaque{ &pw, &px, &py, &pr, &pn, &pk };
    if (rows >= 1 and rows <= 16 and (K & 7) == 0) {
        const fn_mr = if (f32_out) rk.k.w9_bf16_gemv_nt_f32out else rk.k.w9_bf16_gemv_nt;
        try eng.hip.launchOn(rk.stream, fn_mr, .{ @intCast(@divTrunc(N + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
        return;
    }
    const fn_h = if (f32_out) rk.k.bf16_gemv_f32out else rk.k.bf16_gemv;
    try eng.hip.launchOn(rk.stream, fn_h, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &args);
}

pub fn wideReadNorm(eng: anytype, rk: anytype, read_logit: u64, norm_w: u64, out: u64) !void {
    return wideReadNormRows(eng, rk, rk.streams, read_logit, norm_w, out, 1);
}

pub fn wideReadNormRows(eng: anytype, rk: anytype, streams: u64, read_logit: u64, norm_w: u64, out: u64, rows: i32) !void {
    if (out == rk.dense_q_src) rk.clearDenseQuant();
    var pst = streams; var prl = read_logit; var pnw = norm_w; var pout = out; var pr = rows;
    var nres: i32 = @intCast(eng.cfg.wide_residual.num_residuals); var dim: i32 = @intCast(eng.cfg.dim); var eps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &pst, &prl, &pnw, &pout, &pr, &nres, &dim, &eps };
    try eng.hip.launchOn(rk.stream, rk.k.wide_read_rms_norm_fast, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn argmaxBlocksForRows(rows: i32) i32 {
    if (rows <= 1) return 64;
    if (rows <= 2) return 32;
    if (rows <= 4) return 16;
    if (rows <= 8) return 8;
    if (rows <= 16) return 4;
    if (rows <= 32) return 2;
    return 1;
}

pub fn launchArgmaxFast(eng: anytype, rk: anytype, rows: i32, vocab_size: i32, idx_offset: i32) !void {
    if (rk.k.w17.w29_argmax_f32_fused != null and rk.sk_done_cnt != 0 and rows >= 1 and rows <= 64) {
        var pl = rk.logits_f32_buf; var pv1 = rk.argmax_pvals; var pi1 = rk.argmax_pids;
        var pvo = rk.argmax_val_buf; var pio = rk.argmax_buf; var pdone = rk.sk_done_cnt;
        var pr = rows; var pv = vocab_size; var poff = idx_offset; var pnb = argmaxBlocksForRows(rows);
        var af = [_]?*anyopaque{ &pl, &pv1, &pi1, &pvo, &pio, &pdone, &pr, &pv, &poff, &pnb };
        try eng.hip.launchOn(rk.stream, rk.k.w17.w29_argmax_f32_fused, .{ @intCast(pnb), @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &af);
        return;
    }
    var pl = rk.logits_f32_buf; var pv1 = rk.argmax_pvals; var pi1 = rk.argmax_pids; var pr = rows; var pv = vocab_size; var poff = idx_offset;
    var a1 = [_]?*anyopaque{ &pl, &pv1, &pi1, &pr, &pv, &poff };
    try eng.hip.launchOn(rk.stream, rk.k.argmax_f32_stage1, .{ 64, @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &a1);
    var pvo = rk.argmax_val_buf; var pio = rk.argmax_buf; var pnb: i32 = 64;
    var a2 = [_]?*anyopaque{ &pv1, &pi1, &pvo, &pio, &pr, &pnb };
    try eng.hip.launchOn(rk.stream, rk.k.argmax_f32_stage2, .{ 1, @intCast(rows), 1 }, .{ 64, 1, 1 }, 0, &a2);
}

pub fn launchTopkFast(eng: anytype, rk: anytype, rows: i32, vocab_size: i32, idx_offset: i32, k: i32) !void {
    var pl = rk.logits_f32_buf; var pv1 = rk.topk_pvals; var pi1 = rk.topk_pids; var pr = rows; var pv = vocab_size; var poff = idx_offset; var pnb: i32 = 64; var pk = k;
    var a1 = [_]?*anyopaque{ &pl, &pv1, &pi1, &pr, &pv, &poff, &pnb, &pk };
    try eng.hip.launchOn(rk.stream, rk.k.w10_topk64_stage1, .{ @intCast(pnb), @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &a1);
    var pvo = rk.topk_vals_buf; var pio = rk.topk_ids_buf;
    var a2 = [_]?*anyopaque{ &pv1, &pi1, &pvo, &pio, &pr, &pnb, &pk };
    try eng.hip.launchOn(rk.stream, rk.k.w10_topk64_stage2, .{ 1, @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &a2);
}

pub fn wideWrite(eng: anytype, rk: anytype, update: u64, conn: types.WideConnWeights) !void {
    return wideWriteRows(eng, rk, update, conn, 1);
}

pub fn wideWriteRows(eng: anytype, rk: anytype, update: u64, conn: types.WideConnWeights, rows: i32) !void {
    var pst = rk.streams; var pup = update; var pwl = conn.write_logit; var prl = conn.retention_logit; var pr = rows;
    var nres: i32 = @intCast(eng.cfg.wide_residual.num_residuals); var dim: i32 = @intCast(eng.cfg.dim); var mf: f32 = eng.cfg.wide_residual.max_forget;
    var args = [_]?*anyopaque{ &pst, &pup, &pwl, &prl, &pr, &nres, &dim, &mf };
    const total: usize = @as(usize, @intCast(rows)) * eng.cfg.dim;
    try eng.hip.launchOn(rk.stream, rk.k.wide_write, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn rmsNorm(eng: anytype, rk: anytype, x: u64, w: u64, out: u64, dim: i32) !void {
    return rmsNormRows(eng, rk, x, w, out, 1, dim);
}

pub fn rmsNormRows(eng: anytype, rk: anytype, x: u64, w: u64, out: u64, rows: i32, dim: i32) !void {
    if (out == rk.dense_q_src) rk.clearDenseQuant();
    var px = x; var pw = w; var po = out; var pr = rows; var pd = dim; var peps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &px, &pw, &po, &pr, &pd, &peps };
    try eng.hip.launchOn(rk.stream, rk.k.rms_norm, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
}

pub fn layerNorm(eng: anytype, rk: anytype, x: u64, w: u64, b: u64, out: u64, dim: i32, eps: f32) !void {
    return layerNormRows(eng, rk, x, w, b, out, 1, dim, eps);
}

pub fn layerNormRows(eng: anytype, rk: anytype, x: u64, w: u64, b: u64, out: u64, rows: i32, dim: i32, eps: f32) !void {
    if (out == rk.dense_q_src) rk.clearDenseQuant();
    var px = x; var pw = w; var pb = b; var po = out; var pr = rows; var pd = dim; var peps = eps;
    const blk: u32 = if (dim <= 128) 128 else 256;
    var args = [_]?*anyopaque{ &px, &pw, &pb, &po, &pr, &pd, &peps };
    try eng.hip.launchOn(rk.stream, rk.k.layer_norm, .{ @intCast(rows), 1, 1 }, .{ blk, 1, 1 }, 2 * blk * 4, &args);
}

pub fn conv1dSilu(eng: anytype, rk: anytype, x: u64, state: u64, w: u64, out: u64, C: i32) !void {
    var px = x;
    var ps = state;
    var pw = w;
    var po = out;
    var pc = C;
    var args = [_]?*anyopaque{ &px, &ps, &pw, &po, &pc };
    try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu, .{ @intCast(@divTrunc(C + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn conv1dSiluRows(eng: anytype, rk: anytype, x: u64, state: u64, w: u64, out: u64, rows: i32, C: i32) !void {
    var px = x;
    var ps = state;
    var pw = w;
    var po = out;
    var pr = rows;
    var pc = C;
    if (rows >= 32) {
        var a2d = [_]?*anyopaque{ &px, &ps, &pw, &po, &pr, &pc };
        try eng.hip.launchOn(rk.stream, rk.k.w9_gdp_conv1d_silu_rows_par, .{ @intCast(@divTrunc(C + 255, 256)), @intCast(@divTrunc(rows + 15, 16)), 1 }, .{ 256, 1, 1 }, 0, &a2d);
        var at = [_]?*anyopaque{ &px, &ps, &pr, &pc };
        try eng.hip.launchOn(rk.stream, rk.k.w9_gdp_conv1d_state_update, .{ @intCast(@divTrunc(C + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &at);
        return;
    }
    var args = [_]?*anyopaque{ &px, &ps, &pw, &po, &pr, &pc };
    try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu_rows, .{ @intCast(@divTrunc(C + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn conv1dSiluRowsSnap(eng: anytype, rk: anytype, x: u64, state: u64, snap: u64, w: u64, out: u64, rows: i32, C: i32) !void {
    var px = x; var ps = state; var psn = snap; var pw = w; var po = out; var pr = rows; var pc = C;
    var args = [_]?*anyopaque{ &px, &ps, &psn, &pw, &po, &pr, &pc };
    try eng.hip.launchOn(rk.stream, rk.k.gdp_conv1d_silu_rows_snap, .{ @intCast(@divTrunc(C + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn clampedRelu2(eng: anytype, rk: anytype, x: u64, out: u64, n: i64) !void {
    if (out == rk.dense_q_src) rk.clearDenseQuant();
    var px = x;
    var po = out;
    var pn = n;
    var sc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
    var inv: f32 = 1.0 / sc;
    var args = [_]?*anyopaque{ &px, &po, &pn, &sc, &inv };
    try eng.hip.launchOn(rk.stream, rk.k.clamped_relu2, .{ @intCast(@divTrunc(n + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}
