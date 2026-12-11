//! Part 31 of 34 of kernels_inkling2_prefill.zig: tests.
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M128;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const WMMA_TILE_N128 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N128;
const aliasedLdsGateUpParity = @import("kernels_inkling2_prefill_32.zig").aliasedLdsGateUpParity;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const dequantQk4WordBitTrickToV4Ref = @import("kernels_inkling2_prefill_27.zig").dequantQk4WordBitTrickToV4Ref;
const packF16PairBitsRef = @import("kernels_inkling2_prefill_25.zig").packF16PairBitsRef;
const readLdsV4F16Ref = @import("kernels_inkling2_prefill_25.zig").readLdsV4F16Ref;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const std = @import("kernels_inkling2_prefill_01.zig").std;

test "wave 21 aliased-LDS vectorized epilogue 0-ULP parity for all 3 QK4 K64V4 kernels including odd dims" {
    const a = std.testing.allocator;
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };

    // 1. Dense 128x64 QK4_256 K64V4 aliased shared_a[ly * 64 .. +63] + storeV4F32 / scalar fallback (0-ULP vs K64).
    const dense_shapes = [_][3]usize{
        .{ 130, 64, 256 },
        .{ 129, 67, 320 },
        .{ 65, 130, 260 },
    };
    const sentinel_f32: f32 = -991.25;
    for (dense_shapes) |sh| {
        const m_dim = sh[0];
        const n_dim = sh[1];
        const k_dim = sh[2];
        const n_tiles_k = ceilDiv(@intCast(k_dim), QK4_256_TILE_ELEMS);
        const row_stride = @as(usize, n_tiles_k) * QK4_256_TILE_BYTES;

        const a_f16 = try a.alloc(f16, m_dim * k_dim);
        defer a.free(a_f16);
        for (0..m_dim) |m| {
            for (0..k_dim) |k| {
                a_f16[m * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(m)) * 0.13 + @as(f32, @floatFromInt(k)) * 0.029) * 0.35);
            }
        }
        const w_bytes = try a.alloc(u8, n_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..n_dim) |n| {
            for (0..n_tiles_k) |t| {
                const base = n * row_stride + t * QK4_256_TILE_BYTES;
                for (0..4) |sub| {
                    const sc_h: f16 = @floatCast(0.012 + @as(f32, @floatFromInt((n + t + sub) & 7)) * 0.002);
                    const bi_h: f16 = @floatCast(-0.09 + @as(f32, @floatFromInt((n * 3 + sub) & 7)) * 0.013);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..128) |bi| {
                    const lo: u8 = @intCast((n * 5 + t * 7 + bi * 3) & 15);
                    const hi: u8 = @intCast((n * 11 + t * 3 + bi * 5 + 1) & 15);
                    w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const out_v4 = try a.alloc(f32, m_dim * n_dim + 16);
        defer a.free(out_v4);
        const out_ref = try a.alloc(f32, m_dim * n_dim + 16);
        defer a.free(out_ref);
        const cov = try a.alloc(u8, m_dim * n_dim);
        defer a.free(cov);
        @memset(out_v4, sentinel_f32);
        @memset(out_ref, sentinel_f32);
        @memset(cov, 0);

        const n_aligned4 = (n_dim & 3) == 0;
        const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N);
        const n_wg_y = ceilDiv(@intCast(m_dim), WMMA_TILE_M128);
        for (0..n_wg_y) |wg_y| {
            const wg_m0 = wg_y * WMMA_TILE_M128;
            for (0..n_wg_x) |wg_x| {
                const wg_n0 = wg_x * WMMA_TILE_N;
                var shared_a = std.mem.zeroes([WMMA_TILE_M128 * LDS_STRIDE_K64_V4][4]u32);
                var shared_b = std.mem.zeroes([WMMA_TILE_N * LDS_STRIDE_K64_V4][4]u32);
                var acc = std.mem.zeroes([8][4][16][16]f32);

                var kt: usize = 0;
                while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                    const t_col = kt >> 8;
                    const sub_in = (kt >> 6) & 3;
                    for (0..256) |tid| {
                        const r0 = tid >> 2;
                        const q = tid & 3;
                        const col0 = q << 4;
                        const lds_base0 = r0 * LDS_STRIDE_K64_V4 + (q << 1);
                        for (0..2) |half_m| {
                            const gm = wg_m0 + r0 + half_m * 64;
                            const dst = lds_base0 + half_m * 64 * LDS_STRIDE_K64_V4;
                            for (0..2) |vi| {
                                var pv: [4]u32 = .{ 0, 0, 0, 0 };
                                for (0..4) |pi| {
                                    const k0 = kt + col0 + vi * 8 + pi * 2;
                                    const f0: f16 = if (gm < m_dim and k0 < k_dim) a_f16[gm * k_dim + k0] else 0.0;
                                    const f1: f16 = if (gm < m_dim and k0 + 1 < k_dim) a_f16[gm * k_dim + k0 + 1] else 0.0;
                                    pv[pi] = packF16PairBitsRef(f0, f1);
                                }
                                shared_a[dst + vi] = pv;
                            }
                        }
                        const gn = wg_n0 + r0;
                        if (gn < n_dim and kt + col0 < k_dim) {
                            const tbase = gn * row_stride + t_col * QK4_256_TILE_BYTES;
                            const hdr = readU32Le(w_bytes, tbase + sub_in * 4);
                            const pay_off = QK4_256_HEADER_BYTES + (q << 3) + (sub_in << 5);
                            const w0 = readU32Le(w_bytes, tbase + pay_off);
                            const w1 = readU32Le(w_bytes, tbase + pay_off + 4);
                            shared_b[lds_base0] = dequantQk4WordBitTrickToV4Ref(w0, hdr);
                            shared_b[lds_base0 + 1] = dequantQk4WordBitTrickToV4Ref(w1, hdr);
                        } else {
                            shared_b[lds_base0] = .{ 0, 0, 0, 0 };
                            shared_b[lds_base0 + 1] = .{ 0, 0, 0, 0 };
                        }
                    }

                    for (0..8) |ly| {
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
                                            const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                            const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                            s = @mulAdd(f32, av, bv, s);
                                        }
                                        acc[ly][ti][mi][ni] = s;
                                    }
                                }
                            }
                        }
                    }
                }

                // Reference non-aliased K64 epilogue write.
                for (0..8) |ly| {
                    const wm_off = (ly >> 1) << 5;
                    const wn_off = (ly & 1) << 5;
                    for (0..4) |ti| {
                        for (0..16) |mi| {
                            const gm = wg_m0 + wm_off + tile_dm[ti] + mi;
                            for (0..16) |ni| {
                                const gn = wg_n0 + wn_off + tile_dn[ti] + ni;
                                if (gm < m_dim and gn < n_dim) {
                                    out_ref[gm * n_dim + gn] = acc[ly][ti][mi][ni];
                                }
                            }
                        }
                    }
                }

                // Exact Wave 21 aliased shared_a[ly * 64 .. +63] (stride=4) + 32-lane 2-quad storeV4F32/scalar epilogue.
                for (0..4) |ti| {
                    for (0..8) |ly| {
                        const base_v4 = ly << 6;
                        for (0..16) |mi| {
                            for (0..4) |c4| {
                                var qv: [4]u32 = undefined;
                                for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ti][mi][c4 * 4 + ci]);
                                shared_a[base_v4 + mi * 4 + c4] = qv;
                            }
                        }
                    }
                    for (0..8) |ly| {
                        const wm_off = (ly >> 1) << 5;
                        const wn_off = (ly & 1) << 5;
                        const base_v4 = ly << 6;
                        const base_gm = wg_m0 + wm_off + tile_dm[ti];
                        const base_n = wg_n0 + wn_off + tile_dn[ti];
                        for (0..32) |lx| {
                            const row_a = lx >> 2;
                            const col_c = (lx & 3) << 2;
                            const gn = base_n + col_c;
                            const can_v4 = n_aligned4 and (gn + 4 <= n_dim);
                            for (0..2) |half_r| {
                                const gm = base_gm + (if (half_r == 0) row_a else row_a + 8);
                                if (gm < m_dim and gn < n_dim) {
                                    const qv = shared_a[base_v4 + lx + half_r * 32];
                                    if (can_v4) {
                                        try std.testing.expectEqual(@as(usize, 0), ((gm * n_dim + gn) * 4) % 16);
                                        for (0..4) |ci| {
                                            out_v4[gm * n_dim + gn + ci] = @bitCast(qv[ci]);
                                            cov[gm * n_dim + gn + ci] += 1;
                                        }
                                    } else {
                                        for (0..4) |ci| {
                                            if (gn + ci < n_dim) {
                                                out_v4[gm * n_dim + gn + ci] = @bitCast(qv[ci]);
                                                cov[gm * n_dim + gn + ci] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (0..m_dim * n_dim) |idx| {
            try std.testing.expectEqual(@as(u8, 1), cov[idx]);
            try std.testing.expectEqual(@as(u32, @bitCast(out_ref[idx])), @as(u32, @bitCast(out_v4[idx])));
        }
        for (m_dim * n_dim..out_v4.len) |idx| {
            try std.testing.expectEqual(sentinel_f32, out_v4[idx]);
        }
    }

    // 2. MoE 64x128 Down QK4_128 F16 K64V4 aliased shared_b[ly * 64 .. +63] + packF16Pair/storeV2U32 / scalar fallback (0-ULP vs K64).
    const down_shapes = [_][4]usize{
        .{ 3, 49, 128, 128 },
        .{ 5, 64, 131, 256 },
        .{ 1, 17, 130, 192 },
    };
    const sentinel_u16: u16 = 0x7C05;
    for (down_shapes) |sh| {
        const m_start = sh[0];
        const m_count = sh[1];
        const n_dim = sh[2];
        const k_dim = sh[3];
        const total_m = m_start + m_count + 2;
        const n_tiles_k = ceilDiv(@intCast(k_dim), QK4_128_TILE_ELEMS);
        const row_stride = @as(usize, n_tiles_k) * QK4_128_TILE_BYTES;

        const act_f16 = try a.alloc(f16, total_m * k_dim);
        defer a.free(act_f16);
        for (0..total_m) |m| {
            for (0..k_dim) |k| {
                act_f16[m * k_dim + k] = @floatCast(@cos(@as(f32, @floatFromInt(m)) * 0.19 - @as(f32, @floatFromInt(k)) * 0.023) * 0.3);
            }
        }
        const w_bytes = try a.alloc(u8, n_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..n_dim) |n| {
            for (0..n_tiles_k) |t| {
                const base = n * row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.014 + @as(f32, @floatFromInt((n + t + sub) & 7)) * 0.0025);
                    const bi_h: f16 = @floatCast(-0.10 + @as(f32, @floatFromInt((n * 5 + sub) & 7)) * 0.014);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((n * 7 + t * 5 + bi * 3) & 15);
                    const hi: u8 = @intCast((n * 3 + t * 11 + bi * 7 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const out_v4 = try a.alloc(u8, total_m * n_dim * 2 + 16);
        defer a.free(out_v4);
        const out_ref = try a.alloc(u8, total_m * n_dim * 2 + 16);
        defer a.free(out_ref);
        const cov = try a.alloc(u8, total_m * n_dim);
        defer a.free(cov);
        var si: usize = 0;
        while (si < out_v4.len) : (si += 2) {
            std.mem.writeInt(u16, out_v4[si..][0..2], sentinel_u16, .little);
            std.mem.writeInt(u16, out_ref[si..][0..2], sentinel_u16, .little);
        }
        @memset(cov, 0);

        const n_aligned4 = (n_dim & 3) == 0;
        const n_wg_x = ceilDiv(@intCast(n_dim), WMMA_TILE_N128);
        for (0..n_wg_x) |wg_x| {
            const wg_n0 = wg_x * WMMA_TILE_N128;
            var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64_V4][4]u32);
            var shared_b = std.mem.zeroes([WMMA_TILE_N128 * LDS_STRIDE_K64_V4][4]u32);
            var acc = std.mem.zeroes([8][4][16][16]f32);

            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                const t_col = kt >> 7;
                const sub_in = (kt >> 6) & 1;
                for (0..256) |tid| {
                    const a_r0 = tid >> 2;
                    const a_q = tid & 3;
                    const a_col = a_q << 4;
                    const a_lds_base = a_r0 * LDS_STRIDE_K64_V4 + (a_q << 1);
                    for (0..2) |vi| {
                        var pv: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const k0 = kt + a_col + vi * 8 + pi * 2;
                            const f0: f16 = if (a_r0 < m_count and k0 < k_dim) act_f16[(m_start + a_r0) * k_dim + k0] else 0.0;
                            const f1: f16 = if (a_r0 < m_count and k0 + 1 < k_dim) act_f16[(m_start + a_r0) * k_dim + k0 + 1] else 0.0;
                            pv[pi] = packF16PairBitsRef(f0, f1);
                        }
                        shared_a[a_lds_base + vi] = pv;
                    }
                    const b_ln = tid >> 1;
                    const b_part = tid & 1;
                    const b_col = b_part << 5;
                    const b_lds_base = b_ln * LDS_STRIDE_K64_V4 + (b_part << 2);
                    const b_gn = wg_n0 + b_ln;
                    if (b_gn < n_dim and kt + b_col < k_dim) {
                        const tbase = b_gn * row_stride + t_col * QK4_128_TILE_BYTES;
                        const hdr = readU32Le(w_bytes, tbase + sub_in * 4);
                        const pay_off = QK4_128_HEADER_BYTES + (b_part << 4) + (sub_in << 5);
                        for (0..4) |wi| {
                            const ww = readU32Le(w_bytes, tbase + pay_off + wi * 4);
                            shared_b[b_lds_base + wi] = dequantQk4WordBitTrickToV4Ref(ww, hdr);
                        }
                    } else {
                        for (0..4) |wi| shared_b[b_lds_base + wi] = .{ 0, 0, 0, 0 };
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
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ti][mi][ni] = s;
                                }
                            }
                        }
                    }
                }
            }

            // Reference non-aliased K64 FP16 epilogue write.
            for (0..8) |ly| {
                const wm_off = (ly >> 2) << 5;
                const wn_off = (ly & 3) << 5;
                for (0..4) |ti| {
                    for (0..16) |mi| {
                        const lm = wm_off + tile_dm[ti] + mi;
                        for (0..16) |ni| {
                            const gn = wg_n0 + wn_off + tile_dn[ti] + ni;
                            if (lm < m_count and gn < n_dim) {
                                const off = ((m_start + lm) * n_dim + gn) * 2;
                                std.mem.writeInt(u16, out_ref[off..][0..2], @bitCast(@as(f16, @floatCast(acc[ly][ti][mi][ni]))), .little);
                            }
                        }
                    }
                }
            }

            // Exact Wave 21 aliased shared_b[ly * 64 .. +63] (stride=4) + 32-lane 2-quad packF16Pair/storeV2U32/scalar epilogue.
            for (0..4) |ti| {
                for (0..8) |ly| {
                    const base_v4 = ly << 6;
                    for (0..16) |mi| {
                        for (0..4) |c4| {
                            var qv: [4]u32 = undefined;
                            for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ti][mi][c4 * 4 + ci]);
                            shared_b[base_v4 + mi * 4 + c4] = qv;
                        }
                    }
                }
                for (0..8) |ly| {
                    const wm_off = (ly >> 2) << 5;
                    const wn_off = (ly & 3) << 5;
                    const base_v4 = ly << 6;
                    const base_lm = wm_off + tile_dm[ti];
                    const base_n = wg_n0 + wn_off + tile_dn[ti];
                    for (0..32) |lx| {
                        const row_a = lx >> 2;
                        const col_c = (lx & 3) << 2;
                        const gn = base_n + col_c;
                        const can_v2 = n_aligned4 and (gn + 4 <= n_dim);
                        for (0..2) |half_r| {
                            const lm = base_lm + (if (half_r == 0) row_a else row_a + 8);
                            if (lm < m_count and gn < n_dim) {
                                const qv = shared_b[base_v4 + lx + half_r * 32];
                                const gm = m_start + lm;
                                const byte_off = (gm * n_dim + gn) * 2;
                                if (can_v2) {
                                    try std.testing.expectEqual(@as(usize, 0), byte_off % 8);
                                    const p0 = packF16PairBitsRef(@floatCast(@as(f32, @bitCast(qv[0]))), @floatCast(@as(f32, @bitCast(qv[1]))));
                                    const p1 = packF16PairBitsRef(@floatCast(@as(f32, @bitCast(qv[2]))), @floatCast(@as(f32, @bitCast(qv[3]))));
                                    std.mem.writeInt(u32, out_v4[byte_off..][0..4], p0, .little);
                                    std.mem.writeInt(u32, out_v4[byte_off + 4 ..][0..4], p1, .little);
                                    for (0..4) |ci| cov[gm * n_dim + gn + ci] += 1;
                                } else {
                                    for (0..4) |ci| {
                                        if (gn + ci < n_dim) {
                                            const h: f16 = @floatCast(@as(f32, @bitCast(qv[ci])));
                                            std.mem.writeInt(u16, out_v4[byte_off + ci * 2 ..][0..2], @bitCast(h), .little);
                                            cov[gm * n_dim + gn + ci] += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (0..m_count) |lm| {
            for (0..n_dim) |n| {
                const idx = (m_start + lm) * n_dim + n;
                try std.testing.expectEqual(@as(u8, 1), cov[idx]);
                const got_bits = std.mem.readInt(u16, out_v4[idx * 2 ..][0..2], .little);
                const ref_bits = std.mem.readInt(u16, out_ref[idx * 2 ..][0..2], .little);
                try std.testing.expectEqual(ref_bits, got_bits);
            }
        }
        for (0..m_start * n_dim) |idx| {
            try std.testing.expectEqual(sentinel_u16, std.mem.readInt(u16, out_v4[idx * 2 ..][0..2], .little));
        }
        var tail_off = (m_start + m_count) * n_dim * 2;
        while (tail_off < out_v4.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_u16, std.mem.readInt(u16, out_v4[tail_off..][0..2], .little));
        }
    }

    // 3. MoE 64x64 Gate+Up+SiTU F16 K64V4 aliased shared_b[0..511] + 256-thread 1-to-1 storeV2U32 / scalar fallback (0-ULP vs K64).
    try aliasedLdsGateUpParity(.{ .a = a, .tile_dm = tile_dm, .tile_dn = tile_dn, .sentinel_u16 = sentinel_u16 });
}
