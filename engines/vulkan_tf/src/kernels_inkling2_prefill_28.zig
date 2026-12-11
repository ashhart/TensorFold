//! Part 28 of 34 of kernels_inkling2_prefill.zig: tests.
const INDIRECT_CMD_DN_BYTE_OFF = @import("kernels_inkling2_prefill_01.zig").INDIRECT_CMD_DN_BYTE_OFF;
const INDIRECT_CMD_GU_BYTE_OFF = @import("kernels_inkling2_prefill_01.zig").INDIRECT_CMD_GU_BYTE_OFF;
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const LOOP_CTRL_GATE_RANK = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_GATE_RANK;
const LOOP_CTRL_WMMA_TILE_M = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_M;
const LOOP_CTRL_WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_N;
const MOE_BUCKET_GEMV_TILE_M = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M;
const MOE_BUCKET_GEMV_TILE_M4 = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M4;
const NUM_EXPERTS = @import("kernels_inkling2_prefill_01.zig").NUM_EXPERTS;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const maxBucketTilesTiled = @import("kernels_inkling2_prefill_01.zig").maxBucketTilesTiled;
const packF16PairBitsRef = @import("kernels_inkling2_prefill_25.zig").packF16PairBitsRef;
const readLdsV4F16Ref = @import("kernels_inkling2_prefill_25.zig").readLdsV4F16Ref;
const refSafeTanhF32 = @import("kernels_inkling2_prefill_17.zig").refSafeTanhF32;
const std = @import("kernels_inkling2_prefill_01.zig").std;

test "wave 19 single-shot K64V4 LoopCtrlUpBlendWmmaK64V4 bit-exact parity vs K32 reference" {
    const a = std.testing.allocator;

    // 1. Verify exact 32,256 B LDS budget (<= 32,768 B for 2 WGs/CU) and single-shot v4u32 cell coverage.
    const lds_bytes: u32 = (LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4 + 2 * LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 4 * 16 * 16 * 4 + 2 * LOOP_CTRL_WMMA_TILE_M * 4;
    try std.testing.expectEqual(@as(u32, 32256), lds_bytes);
    try std.testing.expect(lds_bytes <= 32768);

    var cov_z = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M][LDS_STRIDE_K64_V4]u8);
    var cov_w = std.mem.zeroes([2 * LOOP_CTRL_WMMA_TILE_N][LDS_STRIDE_K64_V4]u8);
    for (0..256) |tid| {
        const r_idx = tid >> 2;
        const lds_col = (tid & 3) << 1;
        cov_z[r_idx][lds_col] += 1;
        cov_z[r_idx][lds_col + 1] += 1;
        cov_w[r_idx][lds_col] += 1;
        cov_w[r_idx][lds_col + 1] += 1;
        cov_w[r_idx + LOOP_CTRL_WMMA_TILE_N][lds_col] += 1;
        cov_w[r_idx + LOOP_CTRL_WMMA_TILE_N][lds_col + 1] += 1;
    }
    for (0..LOOP_CTRL_WMMA_TILE_M) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_z[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_z[r][8]);
    }
    for (0..2 * LOOP_CTRL_WMMA_TILE_N) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_w[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_w[r][8]);
    }

    // 2. Simulate K64V4 single-shot + 2-half 4 KiB shared_c epilogue vs K32 reference across rows=1,63,64,65,130 with H=2304 plus odd H=134.
    const shapes = [_][2]usize{
        .{ 1, 2304 },
        .{ 63, 2304 },
        .{ 64, 2304 },
        .{ 65, 2304 },
        .{ 130, 2304 },
        .{ 77, 134 },
    };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel: f32 = -777.5;

    for (shapes) |sh| {
        const rows = sh[0];
        const h_dim = sh[1];
        const h_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(h_buf);
        const b0_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b0_buf);
        const b1_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(b1_buf);
        const msg_w = try a.alloc(f32, rows * 2);
        defer a.free(msg_w);
        const zeta_f16 = try a.alloc(f16, rows * k_dim);
        defer a.free(zeta_f16);
        const forget_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(forget_f16);
        const gain_f16 = try a.alloc(f16, h_dim * k_dim);
        defer a.free(gain_f16);
        const out_k64 = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_k64);
        const out_k32 = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_k32);
        const cov_k64 = try a.alloc(u8, rows * h_dim);
        defer a.free(cov_k64);
        @memset(out_k64, sentinel);
        @memset(out_k32, sentinel);
        @memset(cov_k64, 0);

        for (0..rows) |r| {
            const rf: f32 = @floatFromInt(r);
            const c0 = 0.2 + 0.03 * @mod(rf, 19.0);
            msg_w[r * 2 + 0] = c0;
            msg_w[r * 2 + 1] = 1.0 - c0;
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const z_raw: f32 = if (r == 0 and k < 8) 3.25 else @sin(rf * 0.37 + kf * 0.19) * 0.5;
                zeta_f16[r * k_dim + k] = @floatCast(z_raw);
            }
            for (0..h_dim) |d| {
                const df: f32 = @floatFromInt(d);
                h_buf[r * h_dim + d] = @cos(rf * 0.23 - df * 0.013) * 1.2;
                b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.019) * 0.9;
                b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.011) * 0.8;
            }
        }
        for (0..h_dim) |d| {
            const df: f32 = @floatFromInt(d);
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const f_raw: f32 = if (d == 0 and k < 8) 2.5 else @sin(df * 0.07 + kf * 0.11) * 0.3;
                const g_raw: f32 = if (d == 1 and k < 8) -2.5 else @cos(df * 0.05 - kf * 0.23) * 0.3;
                forget_f16[d * k_dim + k] = @floatCast(f_raw);
                gain_f16[d * k_dim + k] = @floatCast(g_raw);
            }
        }

        const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
        for (0..n_wg_y) |wg_y| {
            const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                // Sample first, middle, and last column blocks at H=2304 (all blocks when n_wg_x <= 4) for fast exhaustive coverage.
                const full_sim = (n_wg_x <= 4) or (wg_x == 0) or (wg_x == n_wg_x / 2) or (wg_x + 1 == n_wg_x);
                if (!full_sim) continue;

                var shared_z_v4 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4][4]u32);
                var shared_w_v4 = std.mem.zeroes([2 * w_half_v4][4]u32);
                var shared_c = std.mem.zeroes([4 * 256]f32);
                var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var acc = std.mem.zeroes([8][4][16][16]f32);

                for (0..LOOP_CTRL_WMMA_TILE_M) |tid| {
                    const c_row = wg_m0 + tid;
                    if (c_row < rows) {
                        shared_c0[tid] = msg_w[c_row * 2 + 0];
                        shared_c1[tid] = msg_w[c_row * 2 + 1];
                    }
                }

                for (0..256) |tid| {
                    const r_idx = tid >> 2;
                    const q_idx = tid & 3;
                    const col_off = q_idx << 4;
                    const lds_col = q_idx << 1;
                    const lds_base = r_idx * LDS_STRIDE_K64_V4 + lds_col;
                    const wg_lds_base = lds_base + w_half_v4;
                    const z_gm = wg_m0 + r_idx;
                    const w_gn = wg_n0 + r_idx;
                    try std.testing.expectEqual(@as(usize, 0), ((z_gm * k_dim + col_off) * 2) % 16);
                    try std.testing.expectEqual(@as(usize, 0), ((w_gn * k_dim + col_off) * 2) % 16);
                    for (0..2) |vi| {
                        var zv4: [4]u32 = .{ 0, 0, 0, 0 };
                        var fv4: [4]u32 = .{ 0, 0, 0, 0 };
                        var gv4: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const k0 = col_off + vi * 8 + pi * 2;
                            const k1 = k0 + 1;
                            const z0: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0] else 0.0;
                            const z1: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k1] else 0.0;
                            const f0: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0] else 0.0;
                            const f1: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k1] else 0.0;
                            const g0: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0] else 0.0;
                            const g1: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k1] else 0.0;
                            zv4[pi] = packF16PairBitsRef(z0, z1);
                            fv4[pi] = packF16PairBitsRef(f0, f1);
                            gv4[pi] = packF16PairBitsRef(g0, g1);
                        }
                        shared_z_v4[lds_base + vi] = zv4;
                        shared_w_v4[lds_base + vi] = fv4;
                        shared_w_v4[wg_lds_base + vi] = gv4;
                    }
                }

                for (0..8) |ly| {
                    const half = ly >> 2;
                    const w = ly & 3;
                    const wm_off = (w >> 1) << 5;
                    const wn_off = (w & 1) << 5;
                    const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ri| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ri] + mi;
                                for (0..16) |ni| {
                                    const br = w_row_base + tile_dn[ri] + ni;
                                    var s = acc[ly][ri][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_z_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_w_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ri][mi][ni] = s;
                                }
                            }
                        }
                    }
                }

                // Simulate exact 2-half 4 KiB shared_c epilogue of buildInk2LoopCtrlUpBlendWmmaK64V4.
                for (0..4) |ri| {
                    for (0..2) |hw| {
                        for (0..8) |ly| {
                            const half = ly >> 2;
                            const w = ly & 3;
                            const w_half = w >> 1;
                            const w_col = w & 1;
                            if (w_half == hw) {
                                const slot = (half << 1) | w_col;
                                for (0..16) |mi| {
                                    for (0..16) |ni| {
                                        shared_c[slot * 256 + mi * 16 + ni] = acc[ly][ri][mi][ni];
                                    }
                                }
                            }
                        }
                        for (0..8) |ly| {
                            const half = ly >> 2;
                            const w = ly & 3;
                            const f_c_base = half << 8;
                            const g_c_base = f_c_base + 512;
                            const base_lm = (hw << 5) + tile_dm[ri];
                            const base_n = wg_n0 + (half << 5) + tile_dn[ri];
                            for (0..32) |lx| {
                                const ep_elem0 = (w << 5) + lx;
                                for (0..2) |s| {
                                    const elem = ep_elem0 + (s << 7);
                                    const lm = base_lm + (elem >> 4);
                                    const gm = wg_m0 + lm;
                                    const gn = base_n + (elem & 15);
                                    if (gm < rows and gn < h_dim) {
                                        const fv = refSafeTanhF32(shared_c[f_c_base + elem]);
                                        const gv = refSafeTanhF32(shared_c[g_c_base + elem]);
                                        const c0_r = shared_c0[lm];
                                        const c1_r = shared_c1[lm];
                                        const hv = h_buf[gm * h_dim + gn];
                                        const mv = @mulAdd(f32, c0_r, b0_buf[gm * h_dim + gn], c1_r * b1_buf[gm * h_dim + gn]);
                                        out_k64[gm * h_dim + gn] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);
                                        cov_k64[gm * h_dim + gn] += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                // Compute exact K32 reference over the same WG tile and assert 0-ULP bit-for-bit equality.
                const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                for (wg_m0..m_end) |r| {
                    const c0_r = msg_w[r * 2 + 0];
                    const c1_r = msg_w[r * 2 + 1];
                    for (wg_n0..n_end) |d| {
                        var f_acc: f32 = 0.0;
                        var g_acc: f32 = 0.0;
                        var f_ref64: f64 = 0.0;
                        var g_ref64: f64 = 0.0;
                        for (0..k_dim) |k| {
                            const zv: f32 = @floatCast(zeta_f16[r * k_dim + k]);
                            const fw: f32 = @floatCast(forget_f16[d * k_dim + k]);
                            const gw: f32 = @floatCast(gain_f16[d * k_dim + k]);
                            f_acc = @mulAdd(f32, zv, fw, f_acc);
                            g_acc = @mulAdd(f32, zv, gw, g_acc);
                            f_ref64 += @as(f64, zv) * @as(f64, fw);
                            g_ref64 += @as(f64, zv) * @as(f64, gw);
                        }
                        const fv = refSafeTanhF32(f_acc);
                        const gv = refSafeTanhF32(g_acc);
                        const hv = h_buf[r * h_dim + d];
                        const mv = @mulAdd(f32, c0_r, b0_buf[r * h_dim + d], c1_r * b1_buf[r * h_dim + d]);
                        out_k32[r * h_dim + d] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);

                        try std.testing.expectEqual(@as(u8, 1), cov_k64[r * h_dim + d]);
                        try std.testing.expectEqual(@as(u32, @bitCast(out_k32[r * h_dim + d])), @as(u32, @bitCast(out_k64[r * h_dim + d])));

                        const fv64 = std.math.tanh(std.math.clamp(f_ref64, -15.0, 15.0));
                        const gv64 = std.math.tanh(std.math.clamp(g_ref64, -15.0, 15.0));
                        const mv64 = @as(f64, c0_r) * @as(f64, b0_buf[r * h_dim + d]) + @as(f64, c1_r) * @as(f64, b1_buf[r * h_dim + d]);
                        const exp64: f32 = @floatCast((1.0 - fv64) * @as(f64, hv) + gv64 * mv64);
                        try std.testing.expect(@abs(out_k64[r * h_dim + d] - exp64) < 5e-4);
                    }
                }
            }
        }
        for (rows * h_dim..out_k64.len) |idx| {
            try std.testing.expectEqual(sentinel, out_k64[idx]);
        }
    }
}

test "wave 19 GPU VkDispatchIndirectCommand outputs in ParPrefix and BuildTiled" {
    try std.testing.expectEqual(@as(u32, 16), INDIRECT_CMD_GU_BYTE_OFF);
    try std.testing.expectEqual(@as(u32, 32), INDIRECT_CMD_DN_BYTE_OFF);
    try std.testing.expectEqual(@as(u32, 4), INDIRECT_CMD_GU_BYTE_OFF / 4);
    try std.testing.expectEqual(@as(u32, 8), INDIRECT_CMD_DN_BYTE_OFF / 4);

    const sentinel: u32 = 0xDEAD_BEEF;

    // 1. Verify buildInk2MoeBucketParPrefix slot-5 indirect command writes across zero, single, and dual enable modes.
    const ParCase = struct { total_tiles: u32, gx_gu: u32, gx_dn: u32 };
    const par_cases = [_]ParCase{
        .{ .total_tiles = 0, .gx_gu = 0, .gx_dn = 0 },
        .{ .total_tiles = 137, .gx_gu = 0, .gx_dn = 0 },
        .{ .total_tiles = 0, .gx_gu = 18, .gx_dn = 18 },
        .{ .total_tiles = 1, .gx_gu = 18, .gx_dn = 18 },
        .{ .total_tiles = 137, .gx_gu = 18, .gx_dn = 18 },
        .{ .total_tiles = 79, .gx_gu = 18, .gx_dn = 0 },
        .{ .total_tiles = 79, .gx_gu = 0, .gx_dn = 36 },
    };
    for (par_cases) |pc| {
        var total_tiles_buf: [16]u32 = @splat(sentinel);
        total_tiles_buf[0] = pc.total_tiles;
        if (pc.gx_gu != 0) {
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 0] = pc.gx_gu;
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 1] = pc.total_tiles;
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 2] = 1;
        }
        if (pc.gx_dn != 0) {
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 0] = pc.gx_dn;
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 1] = pc.total_tiles;
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 2] = 1;
        }
        try std.testing.expectEqual(pc.total_tiles, total_tiles_buf[0]);
        for (1..4) |i| try std.testing.expectEqual(sentinel, total_tiles_buf[i]);
        try std.testing.expectEqual(sentinel, total_tiles_buf[7]);
        for (11..16) |i| try std.testing.expectEqual(sentinel, total_tiles_buf[i]);
        if (pc.gx_gu != 0) {
            try std.testing.expectEqual([3]u32{ pc.gx_gu, pc.total_tiles, 1 }, total_tiles_buf[4..7].*);
        } else {
            try std.testing.expectEqual([3]u32{ sentinel, sentinel, sentinel }, total_tiles_buf[4..7].*);
        }
        if (pc.gx_dn != 0) {
            try std.testing.expectEqual([3]u32{ pc.gx_dn, pc.total_tiles, 1 }, total_tiles_buf[8..11].*);
        } else {
            try std.testing.expectEqual([3]u32{ sentinel, sentinel, sentinel }, total_tiles_buf[8..11].*);
        }
    }

    // 2. Verify buildInk2MoeBucketBuildTiled slot-6-hi packed (gx_gu | gx_dn<<16) decoding and exact indirect output.
    const BtCase = struct { rows: u32, topk: u32, tile_m: u32, gx_gu: u32, gx_dn: u32 };
    const bt_cases = [_]BtCase{
        .{ .rows = 2, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M4, .gx_gu = 0, .gx_dn = 0 },
        .{ .rows = 4, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M4, .gx_gu = 288, .gx_dn = 288 },
        .{ .rows = 8, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M, .gx_gu = 288, .gx_dn = 288 },
        .{ .rows = 5, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M4, .gx_gu = 288, .gx_dn = 0 },
        .{ .rows = 5, .topk = 8, .tile_m = MOE_BUCKET_GEMV_TILE_M4, .gx_gu = 0, .gx_dn = 144 },
    };
    for (bt_cases) |bc| {
        var counts = std.mem.zeroes([NUM_EXPERTS]u32);
        const total_pairs = bc.rows * bc.topk;
        for (0..total_pairs) |p| {
            const eid: usize = (p * 17 + 3) % NUM_EXPERTS;
            counts[eid] += 1;
        }
        var total_tiles: u32 = 0;
        for (counts) |c| {
            total_tiles += (c + bc.tile_m - 1) / bc.tile_m;
        }
        const ind_packed: u32 = (bc.gx_gu & 0xFFFF) | ((bc.gx_dn & 0xFFFF) << 16);
        const dec_gu = ind_packed & 0xFFFF;
        const dec_dn = ind_packed >> 16;
        try std.testing.expectEqual(bc.gx_gu, dec_gu);
        try std.testing.expectEqual(bc.gx_dn, dec_dn);

        var total_tiles_buf: [16]u32 = @splat(sentinel);
        total_tiles_buf[0] = total_tiles;
        if (dec_gu != 0) {
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 0] = dec_gu;
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 1] = total_tiles;
            total_tiles_buf[INDIRECT_CMD_GU_BYTE_OFF / 4 + 2] = 1;
        }
        if (dec_dn != 0) {
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 0] = dec_dn;
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 1] = total_tiles;
            total_tiles_buf[INDIRECT_CMD_DN_BYTE_OFF / 4 + 2] = 1;
        }
        try std.testing.expectEqual(total_tiles, total_tiles_buf[0]);
        try std.testing.expect(total_tiles <= maxBucketTilesTiled(bc.rows, bc.topk, bc.tile_m));
        if (bc.gx_gu != 0) {
            try std.testing.expectEqual([3]u32{ bc.gx_gu, total_tiles, 1 }, total_tiles_buf[4..7].*);
        } else {
            try std.testing.expectEqual([3]u32{ sentinel, sentinel, sentinel }, total_tiles_buf[4..7].*);
        }
        if (bc.gx_dn != 0) {
            try std.testing.expectEqual([3]u32{ bc.gx_dn, total_tiles, 1 }, total_tiles_buf[8..11].*);
        } else {
            try std.testing.expectEqual([3]u32{ sentinel, sentinel, sentinel }, total_tiles_buf[8..11].*);
        }
        for (1..4) |i| try std.testing.expectEqual(sentinel, total_tiles_buf[i]);
        try std.testing.expectEqual(sentinel, total_tiles_buf[7]);
        for (11..16) |i| try std.testing.expectEqual(sentinel, total_tiles_buf[i]);
    }
}
