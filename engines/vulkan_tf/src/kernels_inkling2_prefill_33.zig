//! Part 33 of 34 of kernels_inkling2_prefill.zig: tests.
const LDS_STRIDE_K64_V4 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K64_V4;
const LOOP_CTRL_GATE_RANK = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_GATE_RANK;
const LOOP_CTRL_OUT_F16_BIT = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_OUT_F16_BIT;
const LOOP_CTRL_WMMA_TILE_M = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_M;
const LOOP_CTRL_WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_N;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const packF16PairBitsRef = @import("kernels_inkling2_prefill_25.zig").packF16PairBitsRef;
const readLdsV4F16Ref = @import("kernels_inkling2_prefill_25.zig").readLdsV4F16Ref;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const refSafeTanhF32 = @import("kernels_inkling2_prefill_17.zig").refSafeTanhF32;
const std = @import("kernels_inkling2_prefill_01.zig").std;

test "wave 22 LoopCtrlUpBlendWmmaK64V4 FP16 and FP32 output parity across h_dim 64 67 130 2304" {
    const a = std.testing.allocator;
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_v4: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K64_V4;
    const k_dim: usize = LOOP_CTRL_GATE_RANK;
    const sentinel_b: u8 = 0xA5;

    try std.testing.expectEqual(@as(u32, 0x8000_0000), LOOP_CTRL_OUT_F16_BIT);

    const shapes = [_][2]usize{
        .{ 1, 64 },
        .{ 63, 64 },
        .{ 65, 67 },
        .{ 77, 130 },
        .{ 130, 2304 },
    };

    for ([_]bool{ false, true }) |req_out_f16| {
        for (shapes) |sh| {
            const rows = sh[0];
            const h_in: u32 = @intCast(sh[1]);
            const raw_h: u32 = if (req_out_f16) (h_in | LOOP_CTRL_OUT_F16_BIT) else h_in;
            const out_is_f16 = (raw_h & LOOP_CTRL_OUT_F16_BIT) != 0;
            const h_dim: usize = raw_h & 0x7FFF_FFFF;
            try std.testing.expectEqual(req_out_f16, out_is_f16);
            try std.testing.expectEqual(sh[1], h_dim);

            const elem_bytes: usize = if (out_is_f16) 2 else 4;
            const out_total_bytes = rows * h_dim * elem_bytes;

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
            const out_bytes = try a.alloc(u8, out_total_bytes + 32);
            defer a.free(out_bytes);
            const cov = try a.alloc(u8, rows * h_dim);
            defer a.free(cov);
            @memset(out_bytes, sentinel_b);
            @memset(cov, 0);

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

            const h_aligned4 = (h_dim & 3) == 0;
            const n_wg_x = ceilDiv(@intCast(h_dim), LOOP_CTRL_WMMA_TILE_N);
            const n_wg_y = ceilDiv(@intCast(rows), LOOP_CTRL_WMMA_TILE_M);
            var fast_vec_stores: usize = 0;
            var scalar_stores: usize = 0;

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
                                const z0: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0] else 0.0;
                                const z1: f16 = if (z_gm < rows) zeta_f16[z_gm * k_dim + k0 + 1] else 0.0;
                                const f0: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0] else 0.0;
                                const f1: f16 = if (w_gn < h_dim) forget_f16[w_gn * k_dim + k0 + 1] else 0.0;
                                const g0: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0] else 0.0;
                                const g1: f16 = if (w_gn < h_dim) gain_f16[w_gn * k_dim + k0 + 1] else 0.0;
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
                                const elem_idx = gm * h_dim + gn;
                                if (h_aligned4 and gn + 4 <= h_dim) {
                                    var y_elems: [4]f32 = undefined;
                                    for (0..4) |ci| {
                                        const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                        const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                        const idx = elem_idx + ci;
                                        const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                        y_elems[ci] = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);
                                        cov[idx] += 1;
                                    }
                                    if (out_is_f16) {
                                        const dst_off = elem_idx << 1;
                                        try std.testing.expectEqual(@as(usize, 0), dst_off % 8);
                                        const p0 = packF16PairBitsRef(@floatCast(y_elems[0]), @floatCast(y_elems[1]));
                                        const p1 = packF16PairBitsRef(@floatCast(y_elems[2]), @floatCast(y_elems[3]));
                                        std.mem.writeInt(u32, out_bytes[dst_off..][0..4], p0, .little);
                                        std.mem.writeInt(u32, out_bytes[dst_off + 4 ..][0..4], p1, .little);
                                    } else {
                                        const dst_off = elem_idx << 2;
                                        try std.testing.expectEqual(@as(usize, 0), dst_off % 16);
                                        for (0..4) |ci| {
                                            std.mem.writeInt(u32, out_bytes[dst_off + ci * 4 ..][0..4], @bitCast(y_elems[ci]), .little);
                                        }
                                    }
                                    fast_vec_stores += 1;
                                } else {
                                    for (0..4) |ci| {
                                        if (gn + ci < h_dim) {
                                            const fv = refSafeTanhF32(@as(f32, @bitCast(f_v4[ci])));
                                            const gv = refSafeTanhF32(@as(f32, @bitCast(g_v4[ci])));
                                            const idx = elem_idx + ci;
                                            const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                                            const yv = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);
                                            if (out_is_f16) {
                                                const dst_off = idx << 1;
                                                const yh: f16 = @floatCast(yv);
                                                std.mem.writeInt(u16, out_bytes[dst_off..][0..2], @bitCast(yh), .little);
                                            } else {
                                                const dst_off = idx << 2;
                                                std.mem.writeInt(u32, out_bytes[dst_off..][0..4], @bitCast(yv), .little);
                                            }
                                            cov[idx] += 1;
                                            scalar_stores += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    const m_end = @min(wg_m0 + LOOP_CTRL_WMMA_TILE_M, rows);
                    const n_end = @min(wg_n0 + LOOP_CTRL_WMMA_TILE_N, h_dim);
                    for (wg_m0..m_end) |r| {
                        const c0_r = msg_w[r * 2 + 0];
                        const c1_r = msg_w[r * 2 + 1];
                        for (wg_n0..n_end) |d| {
                            var f_acc: f32 = 0.0;
                            var g_acc: f32 = 0.0;
                            for (0..k_dim) |k| {
                                const zv: f32 = @floatCast(zeta_f16[r * k_dim + k]);
                                const fw: f32 = @floatCast(forget_f16[d * k_dim + k]);
                                const gw: f32 = @floatCast(gain_f16[d * k_dim + k]);
                                f_acc = @mulAdd(f32, zv, fw, f_acc);
                                g_acc = @mulAdd(f32, zv, gw, g_acc);
                            }
                            const fv = refSafeTanhF32(f_acc);
                            const gv = refSafeTanhF32(g_acc);
                            const idx = r * h_dim + d;
                            const mv = @mulAdd(f32, c0_r, b0_buf[idx], c1_r * b1_buf[idx]);
                            const ref_y = @mulAdd(f32, 1.0 - fv, h_buf[idx], gv * mv);

                            try std.testing.expectEqual(@as(u8, 1), cov[idx]);
                            if (out_is_f16) {
                                const got_bits = std.mem.readInt(u16, out_bytes[idx * 2 ..][0..2], .little);
                                const exp_h: f16 = @floatCast(ref_y);
                                try std.testing.expectEqual(@as(u16, @bitCast(exp_h)), got_bits);
                            } else {
                                const got_bits = readU32Le(out_bytes, idx * 4);
                                try std.testing.expectEqual(@as(u32, @bitCast(ref_y)), got_bits);
                            }
                        }
                    }
                }
            }

            if (h_aligned4) {
                try std.testing.expect(fast_vec_stores > 0);
                try std.testing.expectEqual(@as(usize, 0), scalar_stores);
            } else {
                try std.testing.expectEqual(@as(usize, 0), fast_vec_stores);
                try std.testing.expect(scalar_stores > 0);
            }
            for (out_total_bytes..out_bytes.len) |bi| {
                try std.testing.expectEqual(sentinel_b, out_bytes[bi]);
            }
        }
    }
}
