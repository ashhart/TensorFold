//! Part 26 of 34 of kernels_inkling2_prefill.zig: tests.
const LDS_STRIDE_K64 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64;
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const dequantQk4WordToV4Ref = @import("kernels_inkling2_prefill_25.zig").dequantQk4WordToV4Ref;
const packF16PairBitsRef = @import("kernels_inkling2_prefill_25.zig").packF16PairBitsRef;
const readLdsV4F16Ref = @import("kernels_inkling2_prefill_25.zig").readLdsV4F16Ref;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const simulateMoe64x128DownQk4F16K64Tile = @import("kernels_inkling2_prefill_23.zig").simulateMoe64x128DownQk4F16K64Tile;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const unpackF16PairRef = @import("kernels_inkling2_prefill_17.zig").unpackF16PairRef;

test "wave 18 K64V4 v4u32 LDS packing dequant tail and Split-K parity" {
    const a = std.testing.allocator;

    // 1. Verify K64V4 stride constants and byte budgets match f16-LDS K64 exactly.
    try std.testing.expectEqual(@as(u32, 9), LDS_STRIDE_K64_V4);
    try std.testing.expectEqual(LDS_STRIDE_K64, LDS_STRIDE_K64_V4 * 8);
    try std.testing.expectEqual(@as(u32, 31744), (WMMA_TILE_M128 * LDS_STRIDE_K64_V4 + WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 4096);
    try std.testing.expectEqual(@as(u32, 31744), (WMMA_TILE_M64 * LDS_STRIDE_K64_V4 + WMMA_TILE_N128 * LDS_STRIDE_K64_V4) * 16 + 4096);
    try std.testing.expectEqual(@as(u32, 31744), (WMMA_TILE_M64 * LDS_STRIDE_K64_V4 + 2 * WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 4096);
    try std.testing.expectEqual(@as(u32, 22528), (WMMA_TILE_M64 * LDS_STRIDE_K64_V4 + WMMA_TILE_N * LDS_STRIDE_K64_V4) * 16 + 4096);

    // 2. Verify bit-exact v4u32 QK4 dequant packing across all 16 nibble values and signed scale/bias pairs.
    const test_hdrs = [_][2]f16{
        .{ 0.0625, -0.5 },
        .{ -0.125, 0.75 },
        .{ 0.0, 0.0 },
        .{ 0.03125, -0.25 },
    };
    const test_words = [_]u32{ 0x7654_3210, 0xFEDC_BA98, 0x0F1E_2D3C, 0xA5A5_5A5A };
    for (test_hdrs) |hb| {
        const hdr = packF16PairBitsRef(hb[0], hb[1]);
        for (test_words) |word| {
            const v4 = dequantQk4WordToV4Ref(word, hdr);
            for (0..8) |ni| {
                const q: f16 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                const exp_h: f16 = @mulAdd(f16, q, hb[0], hb[1]);
                const got_h = readLdsV4F16Ref(&.{v4}, 1, 0, 0, ni);
                try std.testing.expectEqual(@as(u16, @bitCast(exp_h)), @as(u16, @bitCast(got_h)));
            }
        }
    }

    // 3. Verify exact 1x v4u32 cell coverage for all 4 K64V4 thread mappings (no overlaps or gaps).
    var cov_128 = std.mem.zeroes([WMMA_TILE_M128][LDS_STRIDE_K64_V4]u8);
    var cov_64 = std.mem.zeroes([WMMA_TILE_N][LDS_STRIDE_K64_V4]u8);
    for (0..256) |tid| {
        const r0 = tid >> 2;
        const col_v4 = (tid & 3) << 1;
        cov_128[r0][col_v4] += 1;
        cov_128[r0][col_v4 + 1] += 1;
        cov_128[r0 + 64][col_v4] += 1;
        cov_128[r0 + 64][col_v4 + 1] += 1;
        cov_64[r0][col_v4] += 1;
        cov_64[r0][col_v4 + 1] += 1;
    }
    for (0..WMMA_TILE_M128) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_128[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_128[r][8]);
    }
    for (0..WMMA_TILE_N) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_64[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_64[r][8]);
    }

    var cov_down_b = std.mem.zeroes([WMMA_TILE_N128][LDS_STRIDE_K64_V4]u8);
    for (0..256) |tid| {
        const b_ln = tid >> 1;
        const b_col_v4 = (tid & 1) << 2;
        for (0..4) |j| cov_down_b[b_ln][b_col_v4 + j] += 1;
    }
    for (0..WMMA_TILE_N128) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_down_b[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_down_b[r][8]);
    }

    var cov_nt = std.mem.zeroes([WMMA_TILE_M64][LDS_STRIDE_K64_V4]u8);
    for (0..128) |tid| {
        const r0 = tid >> 2;
        const col_v4 = (tid & 3) << 1;
        cov_nt[r0][col_v4] += 1;
        cov_nt[r0][col_v4 + 1] += 1;
        cov_nt[r0 + 32][col_v4] += 1;
        cov_nt[r0 + 32][col_v4 + 1] += 1;
    }
    for (0..WMMA_TILE_M64) |r| {
        for (0..8) |c| try std.testing.expectEqual(@as(u8, 1), cov_nt[r][c]);
        try std.testing.expectEqual(@as(u8, 0), cov_nt[r][8]);
    }

    // 4. End-to-end K64V4 Split-K F16 NT simulation covering aligned K, odd non-multiple-of-64 K tails, and empty slices.
    const SkCase = struct { m: usize, n: usize, k: usize, split_k: usize };
    const sk_cases = [_]SkCase{
        .{ .m = 33, .n = 35, .k = 1, .split_k = 4 },
        .{ .m = 33, .n = 35, .k = 7, .split_k = 1 },
        .{ .m = 33, .n = 35, .k = 15, .split_k = 2 },
        .{ .m = 33, .n = 35, .k = 63, .split_k = 4 },
        .{ .m = 65, .n = 67, .k = 65, .split_k = 4 },
        .{ .m = 65, .n = 67, .k = 70, .split_k = 4 },
        .{ .m = 65, .n = 67, .k = 128, .split_k = 4 },
        .{ .m = 65, .n = 67, .k = 200, .split_k = 8 },
    };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    for (sk_cases) |sc| {
        const a_buf = try a.alloc(f16, sc.m * sc.k);
        defer a.free(a_buf);
        const b_buf = try a.alloc(f16, sc.n * sc.k);
        defer a.free(b_buf);
        for (0..sc.m) |mi| {
            for (0..sc.k) |ki| {
                a_buf[mi * sc.k + ki] = @floatCast(@sin(@as(f32, @floatFromInt(mi)) * 0.23 + @as(f32, @floatFromInt(ki)) * 0.09) * 0.25);
            }
        }
        for (0..sc.n) |ni| {
            for (0..sc.k) |ki| {
                b_buf[ni * sc.k + ki] = @floatCast(@cos(@as(f32, @floatFromInt(ni)) * 0.17 - @as(f32, @floatFromInt(ki)) * 0.07) * 0.25);
            }
        }

        const out_f32 = try a.alloc(f32, sc.m * sc.n);
        defer a.free(out_f32);
        @memset(out_f32, 0.0);

        const total_kt = (sc.k + (WMMA_K_TILE64 - 1)) >> 6;
        const kt_per = (total_kt + (sc.split_k - 1)) / sc.split_k;
        const k_chunk = kt_per << 6;
        const k_aligned8 = (sc.k & 7) == 0;
        const n_wg_x = ceilDiv(@intCast(sc.n), WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(sc.m), WMMA_TILE_M64);

        for (0..sc.split_k) |ks_id| {
            const k_start = @min(ks_id * k_chunk, sc.k);
            const k_end = @min(k_start + k_chunk, sc.k);
            for (0..n_wg_y) |wg_y| {
                const wg_m0 = wg_y * WMMA_TILE_M64;
                for (0..n_wg_x) |wg_x| {
                    const wg_n0 = wg_x * WMMA_TILE_N;
                    var shared_a_v4 = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64_V4][4]u32);
                    var shared_b_v4 = std.mem.zeroes([WMMA_TILE_N * LDS_STRIDE_K64_V4][4]u32);
                    var acc = std.mem.zeroes([4][4][16][16]f32);

                    if (k_start < k_end) {
                        var kt = k_start;
                        while (kt < k_end) : (kt += WMMA_K_TILE64) {
                            const full_k = k_aligned8 and (kt + WMMA_K_TILE64 <= k_end);
                            for (0..128) |tid| {
                                const r0 = tid >> 2;
                                const q = tid & 3;
                                const col0 = q << 4;
                                const col_v4 = q << 1;
                                for (0..2) |rs| {
                                    const lr = r0 + rs * 32;
                                    const gm = wg_m0 + lr;
                                    const gn = wg_n0 + lr;
                                    const lds_v4_base = lr * LDS_STRIDE_K64_V4 + col_v4;
                                    for (0..2) |vi| {
                                        var av4: [4]u32 = .{ 0, 0, 0, 0 };
                                        var bv4: [4]u32 = .{ 0, 0, 0, 0 };
                                        for (0..4) |pi| {
                                            const off0 = vi * 8 + pi * 2;
                                            const off1 = off0 + 1;
                                            const gk0 = kt + col0 + off0;
                                            const gk1 = kt + col0 + off1;
                                            const af0: f16 = if (gm < sc.m and (full_k or gk0 < k_end)) a_buf[gm * sc.k + gk0] else 0.0;
                                            const af1: f16 = if (gm < sc.m and (full_k or gk1 < k_end)) a_buf[gm * sc.k + gk1] else 0.0;
                                            const bf0: f16 = if (gn < sc.n and (full_k or gk0 < k_end)) b_buf[gn * sc.k + gk0] else 0.0;
                                            const bf1: f16 = if (gn < sc.n and (full_k or gk1 < k_end)) b_buf[gn * sc.k + gk1] else 0.0;
                                            av4[pi] = packF16PairBitsRef(af0, af1);
                                            bv4[pi] = packF16PairBitsRef(bf0, bf1);
                                        }
                                        shared_a_v4[lds_v4_base + vi] = av4;
                                        shared_b_v4[lds_v4_base + vi] = bv4;
                                    }
                                }
                            }

                            for (0..4) |ly| {
                                const wm_off = (ly >> 1) << 5;
                                const wn_off = (ly & 1) << 5;
                                var ks_v4: usize = 0;
                                while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                                    for (0..4) |ti| {
                                        for (0..16) |mi| {
                                            const ar = wm_off + tile_dm[ti] + mi;
                                            for (0..16) |ni| {
                                                const br = wn_off + tile_dn[ti] + ni;
                                                var s = acc[ly][ti][mi][ni];
                                                for (0..16) |ki| {
                                                    const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                                    const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                                    s = @mulAdd(f32, av, bv, s);
                                                }
                                                acc[ly][ti][mi][ni] = s;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for (0..4) |ly| {
                        const wm_off = (ly >> 1) << 5;
                        const wn_off = (ly & 1) << 5;
                        for (0..4) |ti| {
                            for (0..16) |mi| {
                                const gm = wg_m0 + wm_off + tile_dm[ti] + mi;
                                if (gm >= sc.m) continue;
                                for (0..16) |ni| {
                                    const gn = wg_n0 + wn_off + tile_dn[ti] + ni;
                                    if (gn >= sc.n) continue;
                                    out_f32[gm * sc.n + gn] += acc[ly][ti][mi][ni];
                                }
                            }
                        }
                    }
                }
            }
        }

        var max_err: f32 = 0.0;
        for (0..sc.m) |mi| {
            for (0..sc.n) |ni| {
                var ref: f64 = 0.0;
                for (0..sc.k) |ki| {
                    ref += @as(f64, @floatCast(a_buf[mi * sc.k + ki])) * @as(f64, @floatCast(b_buf[ni * sc.k + ki]));
                }
                const err = @abs(out_f32[mi * sc.n + ni] - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
    }

    // 5. End-to-end K64V4 QK4_128 64x128 Down layout parity on non-multiple-of-64 K (K=70 and K=192): bit-identical to f16-LDS K64 and < 5e-4 vs FP64.
    const qk_ks = [_]usize{ 70, 192 };
    for (qk_ks) |k_dim| {
        const m_dim: usize = 21;
        const n_dim: usize = 135;
        const n_tiles_k = (k_dim + QK4_128_TILE_ELEMS - 1) >> 7;
        const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
        const w_bytes = try a.alloc(u8, n_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..n_dim) |n| {
            for (0..n_tiles_k) |ti| {
                const base = n * row_stride + ti * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const seed = (n * 11 + ti * 7 + sub * 5) % 16;
                    const sc_f: f32 = @as(f32, @floatFromInt((seed % 5) + 1)) * 0.001953125;
                    const bi_f: f32 = -7.5 * sc_f + @as(f32, @floatFromInt(@as(i32, @intCast(seed % 5)) - 2)) * 0.0009765625;
                    const sc_h: f16 = @floatCast(sc_f);
                    const bi_h: f16 = @floatCast(bi_f);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((n * 5 + ti * 3 + bi * 7) & 15);
                    const hi: u8 = @intCast((n * 7 + ti * 5 + bi * 11 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }
        const a_buf = try a.alloc(f16, m_dim * k_dim);
        defer a.free(a_buf);
        for (0..m_dim) |m| {
            for (0..k_dim) |k| {
                a_buf[m * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(m)) * 0.31 + @as(f32, @floatFromInt(k)) * 0.05) * 0.25);
            }
        }
        const out_f16 = try a.alloc(f16, m_dim * n_dim);
        defer a.free(out_f16);
        const out_f32 = try a.alloc(f32, m_dim * n_dim);
        defer a.free(out_f32);
        const ref_k64_f16 = try a.alloc(f16, m_dim * n_dim);
        defer a.free(ref_k64_f16);
        const ref_k64_f32 = try a.alloc(f32, m_dim * n_dim);
        defer a.free(ref_k64_f32);
        const ref_k64_cov = try a.alloc(u8, m_dim * n_dim);
        defer a.free(ref_k64_cov);
        @memset(out_f16, 0.0);
        @memset(out_f32, 0.0);
        @memset(ref_k64_f16, 0.0);
        @memset(ref_k64_f32, 0.0);
        @memset(ref_k64_cov, 0);
        try simulateMoe64x128DownQk4F16K64Tile(a_buf, w_bytes, ref_k64_f16, ref_k64_f32, ref_k64_cov, 0, 0, m_dim, k_dim, n_dim, false);

        const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N128);
        for (0..n_wg_x) |wg_x| {
            const wg_n0 = wg_x * WMMA_TILE_N128;
            var shared_a_v4 = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64_V4][4]u32);
            var shared_b_v4 = std.mem.zeroes([WMMA_TILE_N128 * LDS_STRIDE_K64_V4][4]u32);
            var acc = std.mem.zeroes([8][4][16][16]f32);

            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                for (0..256) |tid| {
                    const a_r0 = tid >> 2;
                    const a_q = tid & 3;
                    const a_col = a_q << 4;
                    const a_lds_v4 = a_r0 * LDS_STRIDE_K64_V4 + (a_q << 1);
                    for (0..2) |vi| {
                        var av4: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const gk0 = kt + a_col + vi * 8 + pi * 2;
                            const gk1 = gk0 + 1;
                            const af0: f16 = if (a_r0 < m_dim and gk0 < k_dim) a_buf[a_r0 * k_dim + gk0] else 0.0;
                            const af1: f16 = if (a_r0 < m_dim and gk1 < k_dim) a_buf[a_r0 * k_dim + gk1] else 0.0;
                            av4[pi] = packF16PairBitsRef(af0, af1);
                        }
                        shared_a_v4[a_lds_v4 + vi] = av4;
                    }

                    const b_ln = tid >> 1;
                    const b_part = tid & 1;
                    const b_col = b_part << 5;
                    const b_gn = wg_n0 + b_ln;
                    const b_lds_v4 = b_ln * LDS_STRIDE_K64_V4 + (b_part << 2);
                    var hdr: u32 = 0;
                    var pay_w: [4]u32 = .{ 0, 0, 0, 0 };
                    if (b_gn < n_dim and kt + b_col < k_dim) {
                        const t_col = kt >> 7;
                        const sub = (kt >> 6) & 1;
                        const tbase = b_gn * row_stride + t_col * QK4_128_TILE_BYTES;
                        hdr = readU32Le(w_bytes, tbase + sub * 4);
                        const poff = QK4_128_HEADER_BYTES + (sub << 5) + (b_part << 4);
                        for (0..4) |wi| pay_w[wi] = readU32Le(w_bytes, tbase + poff + wi * 4);
                    }
                    for (0..4) |wi| {
                        shared_b_v4[b_lds_v4 + wi] = dequantQk4WordToV4Ref(pay_w[wi], hdr);
                    }
                }

                for (0..8) |ly| {
                    const wm_off = (ly >> 2) << 5;
                    const wn_off = (ly & 3) << 5;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ti| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ti] + mi;
                                for (0..16) |ni| {
                                    const br = wn_off + tile_dn[ti] + ni;
                                    var s = acc[ly][ti][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a_v4, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b_v4, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ti][mi][ni] = s;
                                }
                            }
                        }
                    }
                }
            }

            for (0..8) |ly| {
                const wm_off = (ly >> 2) << 5;
                const wn_off = (ly & 3) << 5;
                for (0..4) |ti| {
                    for (0..16) |mi| {
                        const m = wm_off + tile_dm[ti] + mi;
                        if (m >= m_dim) continue;
                        for (0..16) |ni| {
                            const n = wg_n0 + wn_off + tile_dn[ti] + ni;
                            if (n >= n_dim) continue;
                            out_f32[m * n_dim + n] = acc[ly][ti][mi][ni];
                            out_f16[m * n_dim + n] = @floatCast(acc[ly][ti][mi][ni]);
                        }
                    }
                }
            }
        }

        var max_err: f32 = 0.0;
        for (0..m_dim) |m| {
            for (0..n_dim) |n| {
                try std.testing.expectEqual(@as(u32, @bitCast(ref_k64_f32[m * n_dim + n])), @as(u32, @bitCast(out_f32[m * n_dim + n])));
                try std.testing.expectEqual(@as(u16, @bitCast(ref_k64_f16[m * n_dim + n])), @as(u16, @bitCast(out_f16[m * n_dim + n])));
                var ref: f64 = 0.0;
                for (0..k_dim) |k| {
                    const ti = k >> 7;
                    const sub = (k >> 6) & 1;
                    const byte_idx = (k & 127) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const base = n * row_stride + ti * QK4_128_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    const av: f64 = @floatCast(a_buf[m * k_dim + k]);
                    ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const err = @abs(@as(f32, @floatCast(out_f16[m * n_dim + n])) - @as(f32, @floatCast(ref)));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
    }
}
