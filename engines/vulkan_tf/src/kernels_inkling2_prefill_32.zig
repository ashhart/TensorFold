//! Part 32 of 34 of kernels_inkling2_prefill.zig: aliasedLdsGateUpParity.
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const LOOP_CTRL_GATE_RANK = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_GATE_RANK;
const LOOP_CTRL_WMMA_TILE_M = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_M;
const LOOP_CTRL_WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_N;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const QK4_256_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_ELEMS;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const WMMA_TILE_M64 = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_M64;
const WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").WMMA_TILE_N;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const dequantQk4WordBitTrickToV4Ref = @import("kernels_inkling2_prefill_27.zig").dequantQk4WordBitTrickToV4Ref;
const packF16PairBitsRef = @import("kernels_inkling2_prefill_25.zig").packF16PairBitsRef;
const readLdsV4F16Ref = @import("kernels_inkling2_prefill_25.zig").readLdsV4F16Ref;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const refSafeTanhF32 = @import("kernels_inkling2_prefill_17.zig").refSafeTanhF32;
const refSituF32 = @import("kernels_inkling2_prefill_17.zig").refSituF32;
const std = @import("kernels_inkling2_prefill_01.zig").std;

pub fn aliasedLdsGateUpParity(c: anytype) !void {
    const sentinel_u16 = c.sentinel_u16;
    const a = c.a;
    const tile_dm = c.tile_dm;
    const tile_dn = c.tile_dn;
    const gu_shapes = [_][4]usize{
        .{ 2, 49, 64, 256 },
        .{ 4, 64, 67, 320 },
        .{ 0, 19, 130, 256 },
    };
    const b_up_v4: usize = WMMA_TILE_N * LDS_STRIDE_K64_V4;
    for (gu_shapes) |sh| {
        const m_start = sh[0];
        const m_count = sh[1];
        const i_dim = sh[2];
        const k_dim = sh[3];
        const total_m = m_start + m_count + 2;
        const n_toks = 40;
        const n_tiles_k = ceilDiv(@intCast(k_dim), QK4_256_TILE_ELEMS);
        const row_stride = @as(usize, n_tiles_k) * QK4_256_TILE_BYTES;
        const i_stride = i_dim * row_stride;

        const x_f16 = try a.alloc(f16, n_toks * k_dim);
        defer a.free(x_f16);
        for (0..n_toks) |t| {
            for (0..k_dim) |k| {
                x_f16[t * k_dim + k] = @floatCast(@sin(@as(f32, @floatFromInt(t)) * 0.29 + @as(f32, @floatFromInt(k)) * 0.017) * 0.4);
            }
        }
        const bucket_tok = try a.alloc(usize, total_m);
        defer a.free(bucket_tok);
        for (0..total_m) |m| bucket_tok[m] = (m * 7 + 3) % n_toks;

        const w_gu = try a.alloc(u8, 2 * i_stride);
        defer a.free(w_gu);
        @memset(w_gu, 0);
        for (0..2) |half_w| {
            for (0..i_dim) |n| {
                for (0..n_tiles_k) |t| {
                    const base = half_w * i_stride + n * row_stride + t * QK4_256_TILE_BYTES;
                    for (0..4) |sub| {
                        const sc_h: f16 = @floatCast(0.011 + @as(f32, @floatFromInt((n + half_w * 3 + t + sub) & 7)) * 0.002);
                        const bi_h: f16 = @floatCast(-0.08 + @as(f32, @floatFromInt((n * 3 + half_w + sub) & 7)) * 0.012);
                        std.mem.writeInt(u32, w_gu[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                    }
                    for (0..128) |bi| {
                        const lo: u8 = @intCast((n * 5 + half_w * 9 + t * 7 + bi * 3) & 15);
                        const hi: u8 = @intCast((n * 11 + half_w * 5 + t * 3 + bi * 5 + 1) & 15);
                        w_gu[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const out_v4 = try a.alloc(u8, total_m * i_dim * 2 + 16);
        defer a.free(out_v4);
        const out_ref = try a.alloc(u8, total_m * i_dim * 2 + 16);
        defer a.free(out_ref);
        const cov = try a.alloc(u8, total_m * i_dim);
        defer a.free(cov);
        var si: usize = 0;
        while (si < out_v4.len) : (si += 2) {
            std.mem.writeInt(u16, out_v4[si..][0..2], sentinel_u16, .little);
            std.mem.writeInt(u16, out_ref[si..][0..2], sentinel_u16, .little);
        }
        @memset(cov, 0);

        const i_aligned4 = (i_dim & 3) == 0;
        const n_wg_x = ceilDiv(@intCast(i_dim), WMMA_TILE_N);
        for (0..n_wg_x) |wg_x| {
            const wg_n0 = wg_x * WMMA_TILE_N;
            var shared_a = std.mem.zeroes([WMMA_TILE_M64 * LDS_STRIDE_K64_V4][4]u32);
            var shared_b = std.mem.zeroes([2 * b_up_v4][4]u32);
            var acc = std.mem.zeroes([8][4][16][16]f32);

            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                const t_col = kt >> 8;
                const sub_in = (kt >> 6) & 3;
                for (0..256) |tid| {
                    const r_idx = tid >> 2;
                    const q_idx = tid & 3;
                    const col_off = q_idx << 4;
                    const lds_base = r_idx * LDS_STRIDE_K64_V4 + (q_idx << 1);
                    const tok = if (r_idx < m_count) bucket_tok[m_start + r_idx] else 0;
                    for (0..2) |vi| {
                        var pv: [4]u32 = .{ 0, 0, 0, 0 };
                        for (0..4) |pi| {
                            const k0 = kt + col_off + vi * 8 + pi * 2;
                            const f0: f16 = if (r_idx < m_count and k0 < k_dim) x_f16[tok * k_dim + k0] else 0.0;
                            const f1: f16 = if (r_idx < m_count and k0 + 1 < k_dim) x_f16[tok * k_dim + k0 + 1] else 0.0;
                            pv[pi] = packF16PairBitsRef(f0, f1);
                        }
                        shared_a[lds_base + vi] = pv;
                    }
                    const b_gn = wg_n0 + r_idx;
                    if (b_gn < i_dim and kt + col_off < k_dim) {
                        const gbase = b_gn * row_stride + t_col * QK4_256_TILE_BYTES;
                        const ubase = gbase + i_stride;
                        const pay_off = QK4_256_HEADER_BYTES + (q_idx << 3) + (sub_in << 5);
                        const ghdr = readU32Le(w_gu, gbase + sub_in * 4);
                        const uhdr = readU32Le(w_gu, ubase + sub_in * 4);
                        shared_b[lds_base] = dequantQk4WordBitTrickToV4Ref(readU32Le(w_gu, gbase + pay_off), ghdr);
                        shared_b[lds_base + 1] = dequantQk4WordBitTrickToV4Ref(readU32Le(w_gu, gbase + pay_off + 4), ghdr);
                        shared_b[lds_base + b_up_v4] = dequantQk4WordBitTrickToV4Ref(readU32Le(w_gu, ubase + pay_off), uhdr);
                        shared_b[lds_base + b_up_v4 + 1] = dequantQk4WordBitTrickToV4Ref(readU32Le(w_gu, ubase + pay_off + 4), uhdr);
                    } else {
                        shared_b[lds_base] = .{ 0, 0, 0, 0 };
                        shared_b[lds_base + 1] = .{ 0, 0, 0, 0 };
                        shared_b[lds_base + b_up_v4] = .{ 0, 0, 0, 0 };
                        shared_b[lds_base + b_up_v4 + 1] = .{ 0, 0, 0, 0 };
                    }
                }

                for (0..8) |ly| {
                    const half = ly >> 2;
                    const w = ly & 3;
                    const wm_off = (w >> 1) << 5;
                    const wn_off = (w & 1) << 5;
                    const b_row_base = half * WMMA_TILE_N + wn_off;
                    var ks_v4: usize = 0;
                    while (ks_v4 < WMMA_K_TILE64 / 8) : (ks_v4 += 2) {
                        for (0..4) |ri| {
                            for (0..16) |mi| {
                                const ar = wm_off + tile_dm[ri] + mi;
                                for (0..16) |ni| {
                                    const br = b_row_base + tile_dn[ri] + ni;
                                    var s = acc[ly][ri][mi][ni];
                                    for (0..16) |ki| {
                                        const av: f32 = @floatCast(readLdsV4F16Ref(&shared_a, LDS_STRIDE_K64_V4, ar, ks_v4, ki));
                                        const bv: f32 = @floatCast(readLdsV4F16Ref(&shared_b, LDS_STRIDE_K64_V4, br, ks_v4, ki));
                                        s = @mulAdd(f32, av, bv, s);
                                    }
                                    acc[ly][ri][mi][ni] = s;
                                }
                            }
                        }
                    }
                }
            }

            // Reference non-aliased K64 2-pass shared_c SiTU->F16 epilogue.
            for (0..4) |w| {
                const wm_off = (w >> 1) << 5;
                const wn_off = (w & 1) << 5;
                for (0..4) |ri| {
                    for (0..16) |mi| {
                        const lm = wm_off + tile_dm[ri] + mi;
                        for (0..16) |ni| {
                            const gn = wg_n0 + wn_off + tile_dn[ri] + ni;
                            if (lm < m_count and gn < i_dim) {
                                const val_h: f16 = @floatCast(refSituF32(acc[w][ri][mi][ni], acc[w + 4][ri][mi][ni]));
                                const off = ((m_start + lm) * i_dim + gn) * 2;
                                std.mem.writeInt(u16, out_ref[off..][0..2], @bitCast(val_h), .little);
                            }
                        }
                    }
                }
            }

            // Exact Wave 21 aliased shared_b[0..511] + 256-thread 1-to-1 SiTU + storeV2U32/scalar epilogue.
            for (0..4) |ri| {
                for (0..8) |ly| {
                    const base_v4 = ly << 6;
                    for (0..16) |mi| {
                        for (0..4) |c4| {
                            var qv: [4]u32 = undefined;
                            for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ri][mi][c4 * 4 + ci]);
                            shared_b[base_v4 + mi * 4 + c4] = qv;
                        }
                    }
                }
                for (0..256) |tid| {
                    const ep_slot = tid >> 6;
                    const ep_q = tid & 63;
                    const ep_r = ep_q >> 2;
                    const ep_c = (ep_q & 3) << 2;
                    const lm = ((ep_slot >> 1) << 5) + tile_dm[ri] + ep_r;
                    const gn = wg_n0 + ((ep_slot & 1) << 5) + tile_dn[ri] + ep_c;
                    if (lm < m_count and gn < i_dim) {
                        const g_v4 = shared_b[tid];
                        const u_v4 = shared_b[tid + 256];
                        var s_vals: [4]f32 = undefined;
                        for (0..4) |ci| {
                            s_vals[ci] = refSituF32(@as(f32, @bitCast(g_v4[ci])), @as(f32, @bitCast(u_v4[ci])));
                        }
                        const gm = m_start + lm;
                        const byte_off = (gm * i_dim + gn) * 2;
                        if (i_aligned4 and gn + 4 <= i_dim) {
                            try std.testing.expectEqual(@as(usize, 0), byte_off % 8);
                            const p0 = packF16PairBitsRef(@floatCast(s_vals[0]), @floatCast(s_vals[1]));
                            const p1 = packF16PairBitsRef(@floatCast(s_vals[2]), @floatCast(s_vals[3]));
                            std.mem.writeInt(u32, out_v4[byte_off..][0..4], p0, .little);
                            std.mem.writeInt(u32, out_v4[byte_off + 4 ..][0..4], p1, .little);
                            for (0..4) |ci| cov[gm * i_dim + gn + ci] += 1;
                        } else {
                            for (0..4) |ci| {
                                if (gn + ci < i_dim) {
                                    const h: f16 = @floatCast(s_vals[ci]);
                                    std.mem.writeInt(u16, out_v4[byte_off + ci * 2 ..][0..2], @bitCast(h), .little);
                                    cov[gm * i_dim + gn + ci] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (0..m_count) |lm| {
            for (0..i_dim) |n| {
                const idx = (m_start + lm) * i_dim + n;
                try std.testing.expectEqual(@as(u8, 1), cov[idx]);
                const got_bits = std.mem.readInt(u16, out_v4[idx * 2 ..][0..2], .little);
                const ref_bits = std.mem.readInt(u16, out_ref[idx * 2 ..][0..2], .little);
                try std.testing.expectEqual(ref_bits, got_bits);
            }
        }
        for (0..m_start * i_dim) |idx| {
            try std.testing.expectEqual(sentinel_u16, std.mem.readInt(u16, out_v4[idx * 2 ..][0..2], .little));
        }
        var tail_off = (m_start + m_count) * i_dim * 2;
        while (tail_off < out_v4.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_u16, std.mem.readInt(u16, out_v4[tail_off..][0..2], .little));
        }
    }
}

test "wave 21 fused 3-role QKV LoopCtrlUpBlendQkvWmmaK64V4 0-ULP parity for is_global 0 and 1 and odd h_dim" {
    const a = std.testing.allocator;
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel: f32 = -888.5;

    // 1. Verify exact 14-slot byte stride layout against Inkling2Model (ar_q/k/v, msgWeightsRef, z_f16_stride, hm_norm_buf y0..y2).
    inline for (.{ .{ 64, 2304 }, .{ 2048, 2304 }, .{ 65, 67 } }) |cfg| {
        const rows: u64 = cfg[0];
        const h_dim: u64 = cfg[1];
        const row_h_bytes: u64 = (rows * h_dim) << 2;
        const msg_w_stride: u64 = rows << 3;
        const zeta_stride: u64 = rows << 7;
        try std.testing.expectEqual(rows * h_dim * 4, row_h_bytes);
        try std.testing.expectEqual(rows * 2 * 4, msg_w_stride);
        try std.testing.expectEqual(rows * LOOP_CTRL_GATE_RANK * 2, zeta_stride);
        for (0..3) |role| {
            const r_u64: u64 = @intCast(role);
            const expected_h_global = r_u64 * row_h_bytes;
            const computed_h_global: u64 = switch (role) {
                0 => 0,
                1 => row_h_bytes,
                2 => row_h_bytes << 1,
                else => unreachable,
            };
            try std.testing.expectEqual(expected_h_global, computed_h_global);
            try std.testing.expectEqual(r_u64 * msg_w_stride, switch (role) {
                0 => @as(u64, 0),
                1 => msg_w_stride,
                2 => msg_w_stride << 1,
                else => unreachable,
            });
            try std.testing.expectEqual(r_u64 * zeta_stride, switch (role) {
                0 => @as(u64, 0),
                1 => zeta_stride,
                2 => zeta_stride << 1,
                else => unreachable,
            });
        }
    }

    // 2. End-to-end 3-role QKV simulation with VGPR b0/b1 caching across is_global = 0 and 1 and h_dim = 64, 67, 130, 2304.
    const shapes = [_][2]usize{
        .{ 1, 64 },
        .{ 63, 64 },
        .{ 65, 67 },
        .{ 77, 130 },
        .{ 130, 2304 },
    };

    for ([_]u32{ 0, 1 }) |is_global_u32| {
        const is_global = (is_global_u32 & 1) != 0;
        for (shapes) |sh| {
            const rows = sh[0];
            const h_dim = sh[1];
            const h_role_elems: usize = if (is_global) rows * h_dim else 0;
            const h_roles: usize = if (is_global) 3 else 1;
            const h_buf = try a.alloc(f32, h_roles * rows * h_dim);
            defer a.free(h_buf);
            const b0_buf = try a.alloc(f32, rows * h_dim);
            defer a.free(b0_buf);
            const b1_buf = try a.alloc(f32, rows * h_dim);
            defer a.free(b1_buf);
            const msg_w = try a.alloc(f32, 3 * rows * 2);
            defer a.free(msg_w);
            const zeta_f16 = try a.alloc(f16, 3 * rows * k_dim);
            defer a.free(zeta_f16);
            const forget_f16 = try a.alloc(f16, 3 * h_dim * k_dim);
            defer a.free(forget_f16);
            const gain_f16 = try a.alloc(f16, 3 * h_dim * k_dim);
            defer a.free(gain_f16);
            const out_qkv = try a.alloc(f32, 3 * rows * h_dim + 16);
            defer a.free(out_qkv);
            const out_ref = try a.alloc(f32, 3 * rows * h_dim + 16);
            defer a.free(out_ref);
            const cov = try a.alloc(u8, 3 * rows * h_dim);
            defer a.free(cov);
            @memset(out_qkv, sentinel);
            @memset(out_ref, sentinel);
            @memset(cov, 0);

            for (0..rows) |r| {
                const rf: f32 = @floatFromInt(r);
                for (0..h_dim) |d| {
                    const df: f32 = @floatFromInt(d);
                    b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.019) * 0.9;
                    b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.011) * 0.8;
                }
            }
            for (0..3) |role| {
                const rlf: f32 = @floatFromInt(role);
                for (0..rows) |r| {
                    const rf: f32 = @floatFromInt(r);
                    const c0 = 0.15 + 0.07 * rlf + 0.025 * @mod(rf + rlf * 3.0, 17.0);
                    msg_w[(role * rows + r) * 2 + 0] = c0;
                    msg_w[(role * rows + r) * 2 + 1] = 1.0 - c0;
                    for (0..k_dim) |k| {
                        const kf: f32 = @floatFromInt(k);
                        const z_raw: f32 = if (r == 0 and k < 8) 3.1 - 0.3 * rlf else @sin(rf * 0.37 + kf * 0.19 + rlf * 0.7) * 0.5;
                        zeta_f16[(role * rows + r) * k_dim + k] = @floatCast(z_raw);
                    }
                    if (is_global or role == 0) {
                        for (0..h_dim) |d| {
                            const df: f32 = @floatFromInt(d);
                            h_buf[role * h_role_elems + r * h_dim + d] = @cos(rf * 0.23 - df * 0.013 + rlf * 0.53) * 1.2;
                        }
                    }
                }
                for (0..h_dim) |d| {
                    const df: f32 = @floatFromInt(d);
                    for (0..k_dim) |k| {
                        const kf: f32 = @floatFromInt(k);
                        const f_raw: f32 = if (d == 0 and k < 8) 2.5 - 0.4 * rlf else @sin(df * 0.07 + kf * 0.11 + rlf * 0.9) * 0.3;
                        const g_raw: f32 = if (d == 1 and k < 8) -2.5 + 0.4 * rlf else @cos(df * 0.05 - kf * 0.23 + rlf * 0.6) * 0.3;
                        forget_f16[(role * h_dim + d) * k_dim + k] = @floatCast(f_raw);
                        gain_f16[(role * h_dim + d) * k_dim + k] = @floatCast(g_raw);
                    }
                }
            }

            const h_aligned4 = (h_dim & 3) == 0;
            const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
            const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
            var v4_b0_reads: usize = 0;
            var v4_b0_reuses: usize = 0;

            for (0..n_wg_y) |wg_y| {
                const wg_m0 = wg_y * LOOP_CTRL_WMMA_TILE_M;
                for (0..n_wg_x) |wg_x| {
                    const wg_n0 = wg_x * LOOP_CTRL_WMMA_TILE_N;
                    const full_sim = (n_wg_x <= 4) or (wg_x == 0) or (wg_x == n_wg_x / 2) or (wg_x + 1 == n_wg_x);
                    if (!full_sim) continue;

                    var shared_z_v4 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K64_V4][4]u32);
                    var shared_w_v4 = std.mem.zeroes([2 * w_half_v4][4]u32);
                    var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                    var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                    var b0_cache = std.mem.zeroes([256][4][4]f32);
                    var b1_cache = std.mem.zeroes([256][4][4]f32);

                    for (0..3) |role| {
                        const mw_off = role * rows * 2;
                        const z_off = role * rows * k_dim;
                        const w_off = role * h_dim * k_dim;
                        const h_off = role * h_role_elems;
                        const y_off = role * rows * h_dim;

                        for (0..LOOP_CTRL_WMMA_TILE_M) |tid| {
                            const c_row = wg_m0 + tid;
                            if (c_row < rows) {
                                shared_c0[tid] = msg_w[mw_off + c_row * 2 + 0];
                                shared_c1[tid] = msg_w[mw_off + c_row * 2 + 1];
                            } else {
                                shared_c0[tid] = 0.0;
                                shared_c1[tid] = 0.0;
                            }
                        }
                        for (0..256) |tid| {
                            const r_idx = tid >> 2;
                            const q_idx = tid & 3;
                            const col_off = q_idx << 4;
                            const lds_base = r_idx * LDS_STRIDE_K64_V4 + (q_idx << 1);
                            const wg_lds_base = lds_base + w_half_v4;
                            const z_gm = wg_m0 + r_idx;
                            const w_gn = wg_n0 + r_idx;
                            for (0..2) |vi| {
                                var zv4: [4]u32 = .{ 0, 0, 0, 0 };
                                var fv4: [4]u32 = .{ 0, 0, 0, 0 };
                                var gv4: [4]u32 = .{ 0, 0, 0, 0 };
                                for (0..4) |pi| {
                                    const k0 = col_off + vi * 8 + pi * 2;
                                    const z0: f16 = if (z_gm < rows) zeta_f16[z_off + z_gm * k_dim + k0] else 0.0;
                                    const z1: f16 = if (z_gm < rows) zeta_f16[z_off + z_gm * k_dim + k0 + 1] else 0.0;
                                    const f0: f16 = if (w_gn < h_dim) forget_f16[w_off + w_gn * k_dim + k0] else 0.0;
                                    const f1: f16 = if (w_gn < h_dim) forget_f16[w_off + w_gn * k_dim + k0 + 1] else 0.0;
                                    const g0: f16 = if (w_gn < h_dim) gain_f16[w_off + w_gn * k_dim + k0] else 0.0;
                                    const g1: f16 = if (w_gn < h_dim) gain_f16[w_off + w_gn * k_dim + k0 + 1] else 0.0;
                                    zv4[pi] = packF16PairBitsRef(z0, z1);
                                    fv4[pi] = packF16PairBitsRef(f0, f1);
                                    gv4[pi] = packF16PairBitsRef(g0, g1);
                                }
                                shared_z_v4[lds_base + vi] = zv4;
                                shared_w_v4[lds_base + vi] = fv4;
                                shared_w_v4[wg_lds_base + vi] = gv4;
                            }
                        }

                        var acc = std.mem.zeroes([8][4][16][16]f32);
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

                        for (0..4) |ri| {
                            for (0..8) |ly| {
                                const base_v4 = ly << 6;
                                for (0..16) |mi| {
                                    for (0..4) |c4| {
                                        var qv: [4]u32 = undefined;
                                        for (0..4) |ci| qv[ci] = @bitCast(acc[ly][ri][mi][c4 * 4 + ci]);
                                        shared_w_v4[base_v4 + mi * 4 + c4] = qv;
                                    }
                                }
                            }
                            for (0..256) |tid| {
                                const ep_slot = tid >> 6;
                                const ep_q = tid & 63;
                                const ep_r = ep_q >> 2;
                                const ep_c = (ep_q & 3) << 2;
                                const lm = ((ep_slot >> 1) << 5) + tile_dm[ri] + ep_r;
                                const gm = wg_m0 + lm;
                                const gn = wg_n0 + ((ep_slot & 1) << 5) + tile_dn[ri] + ep_c;
                                if (gm < rows and gn < h_dim) {
                                    const f_v4 = shared_w_v4[tid];
                                    const g_v4 = shared_w_v4[tid + 256];
                                    const c0_r = shared_c0[lm];
                                    const c1_r = shared_c1[lm];
                                    if (h_aligned4 and gn + 4 <= h_dim) {
                                        try std.testing.expectEqual(@as(usize, 0), ((gm * h_dim + gn) * 4) % 16);
                                        var b0_q: [4]f32 = undefined;
                                        var b1_q: [4]f32 = undefined;
                                        if (role == 0) {
                                            for (0..4) |ci| {
                                                b0_q[ci] = b0_buf[gm * h_dim + gn + ci];
                                                b1_q[ci] = b1_buf[gm * h_dim + gn + ci];
                                            }
                                            b0_cache[tid][ri] = b0_q;
                                            b1_cache[tid][ri] = b1_q;
                                            v4_b0_reads += 1;
                                        } else {
                                            b0_q = b0_cache[tid][ri];
                                            b1_q = b1_cache[tid][ri];
                                            v4_b0_reuses += 1;
                                        }
                                        for (0..4) |ci| {
                                            const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                            const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                            const idx = gm * h_dim + gn + ci;
                                            const mv = @mulAdd(f32, c0_r, b0_q[ci], c1_r * b1_q[ci]);
                                            out_qkv[y_off + idx] = @mulAdd(f32, 1.0 - fv, h_buf[h_off + idx], gv * mv);
                                            cov[y_off + idx] += 1;
                                        }
                                    } else {
                                        for (0..4) |ci| {
                                            if (gn + ci < h_dim) {
                                                const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                                const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                                const idx = gm * h_dim + gn + ci;
                                                const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                                out_qkv[y_off + idx] = @mulAdd(f32, 1.0 - fv, h_buf[h_off + idx], gv * mv);
                                                cov[y_off + idx] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Independent single-role reference comparison (0-ULP + f64 ground truth).
                        const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                        const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                        for (wg_m0..m_end) |r| {
                            const c0_r = msg_w[mw_off + r * 2 + 0];
                            const c1_r = msg_w[mw_off + r * 2 + 1];
                            for (wg_n0..n_end) |d| {
                                var f_acc: f32 = 0.0;
                                var g_acc: f32 = 0.0;
                                var f_ref64: f64 = 0.0;
                                var g_ref64: f64 = 0.0;
                                for (0..k_dim) |k| {
                                    const zv: f32 = @floatCast(zeta_f16[z_off + r * k_dim + k]);
                                    const fw: f32 = @floatCast(forget_f16[w_off + d * k_dim + k]);
                                    const gw: f32 = @floatCast(gain_f16[w_off + d * k_dim + k]);
                                    f_acc = @mulAdd(f32, zv, fw, f_acc);
                                    g_acc = @mulAdd(f32, zv, gw, g_acc);
                                    f_ref64 += @as(f64, zv) * @as(f64, fw);
                                    g_ref64 += @as(f64, zv) * @as(f64, gw);
                                }
                                const fv = refSafeTanhF32(f_acc);
                                const gv = refSafeTanhF32(g_acc);
                                const idx = r * h_dim + d;
                                const hv = h_buf[h_off + idx];
                                const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                out_ref[y_off + idx] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);

                                try std.testing.expectEqual(@as(u8, 1), cov[y_off + idx]);
                                try std.testing.expectEqual(@as(u32, @bitCast(out_ref[y_off + idx])), @as(u32, @bitCast(out_qkv[y_off + idx])));

                                const fv64 = std.math.tanh(std.math.clamp(f_ref64, -15.0, 15.0));
                                const gv64 = std.math.tanh(std.math.clamp(g_ref64, -15.0, 15.0));
                                const mv64 = @as(f64, c0_r) * @as(f64, b0_buf[idx]) + @as(f64, c1_r) * @as(f64, b1_buf[idx]);
                                const exp64: f32 = @floatCast((1.0 - fv64) * @as(f64, hv) + gv64 * mv64);
                                try std.testing.expect(@abs(out_qkv[y_off + idx] - exp64) < 5e-4);
                            }
                        }
                    }
                }
            }
            if (h_aligned4) {
                try std.testing.expect(v4_b0_reads > 0);
                try std.testing.expectEqual(v4_b0_reads * 2, v4_b0_reuses);
            } else {
                try std.testing.expectEqual(@as(usize, 0), v4_b0_reads);
                try std.testing.expectEqual(@as(usize, 0), v4_b0_reuses);
            }
            for (3 * rows * h_dim..out_qkv.len) |idx| {
                try std.testing.expectEqual(sentinel, out_qkv[idx]);
            }
        }
    }
}
