//! Part 17 of 34 of kernels_inkling2_prefill.zig: refSituF32 to unpackF16PairRef.
const LDS_STRIDE_K32 = @import("kernels_inkling2_prefill_01.zig").LDS_STRIDE_K32;
const LOOP_CTRL_GATE_RANK = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_GATE_RANK;
const LOOP_CTRL_WMMA_TILE_M = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_M;
const LOOP_CTRL_WMMA_TILE_N = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_WMMA_TILE_N;
const SITU_BETA_F32 = @import("kernels_inkling2_prefill_01.zig").SITU_BETA_F32;
const SITU_BETA_INV_F32 = @import("kernels_inkling2_prefill_01.zig").SITU_BETA_INV_F32;
const SITU_LIN_BETA_F32 = @import("kernels_inkling2_prefill_01.zig").SITU_LIN_BETA_F32;
const SITU_LIN_BETA_INV_F32 = @import("kernels_inkling2_prefill_01.zig").SITU_LIN_BETA_INV_F32;
const WMMA_K_TILE = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const std = @import("kernels_inkling2_prefill_01.zig").std;

test "wave 10 fused 64x64 MoE Gu+SiTU thread and epilogue coverage" {
    // 1. Verify cooperative 256-thread load covers A (64x32) and B_g/B_u (64x32) with exact 1x coverage.
    var seen_a = std.mem.zeroes([64][32]u8);
    var seen_b = std.mem.zeroes([64][32]u8);
    for (0..256) |tid| {
        const r_idx = tid >> 2;
        const col_off = (tid & 3) * 8;
        for (0..8) |c| {
            seen_a[r_idx][col_off + c] += 1;
            seen_b[r_idx][col_off + c] += 1;
        }
    }
    for (0..64) |r| {
        for (0..32) |c| {
            try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
            try std.testing.expectEqual(@as(u8, 1), seen_b[r][c]);
        }
    }

    // 2. Verify 8-wave split (0..3 gate, 4..7 up) and fused shared_c epilogue pair matching across 64x64.
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    var out_cov = std.mem.zeroes([64][64]u8);

    for (0..4) |ri| {
        var shared_c = std.mem.zeroes([8 * 256]u32);
        for (0..8) |ly| {
            const half = ly >> 2;
            const w = ly & 3;
            const wm = (w >> 1) * 32;
            const wn = (w & 1) * 32;
            for (0..16) |r| {
                for (0..16) |c| {
                    const lm = wm + tile_dm[ri] + r;
                    const ln = wn + tile_dn[ri] + c;
                    shared_c[ly * 256 + r * 16 + c] = @intCast((half << 16) | (lm << 8) | ln);
                }
            }
        }

        for (0..8) |ly| {
            const half = ly >> 2;
            const w = ly & 3;
            const wm = (w >> 1) * 32;
            const wn = (w & 1) * 32;
            const g_c_base = w * 256;
            const u_c_base = (w + 4) * 256;
            for (0..32) |lx| {
                for (0..4) |s| {
                    const elem = half * 128 + s * 32 + lx;
                    const lm = wm + tile_dm[ri] + (elem >> 4);
                    const ln = wn + tile_dn[ri] + (elem & 15);
                    const g_tag = shared_c[g_c_base + elem];
                    const u_tag = shared_c[u_c_base + elem];
                    try std.testing.expectEqual(@as(u32, @intCast((0 << 16) | (lm << 8) | ln)), g_tag);
                    try std.testing.expectEqual(@as(u32, @intCast((1 << 16) | (lm << 8) | ln)), u_tag);
                    out_cov[lm][ln] += 1;
                }
            }
        }
    }

    for (0..64) |r| {
        for (0..64) |c| try std.testing.expectEqual(@as(u8, 1), out_cov[r][c]);
    }
}

pub fn refSituF32(g: f32, u: f32) f32 {
    const gc = std.math.clamp(g * SITU_BETA_INV_F32, -15.0, 15.0);
    const uc = std.math.clamp(u * SITU_LIN_BETA_INV_F32, -15.0, 15.0);
    const g_term = (SITU_BETA_F32 * std.math.tanh(gc)) * (1.0 / (1.0 + @exp(-g)));
    const u_term = SITU_LIN_BETA_F32 * std.math.tanh(uc);
    return g_term * u_term;
}

test "wave 11 fused 128x64 MoE Gu+SiTU thread epilogue and numeric coverage" {
    // 1. Verify cooperative 256-thread load covers A (128x32, r_steps=2) and B_g/B_u (64x32) with exact 1x coverage.
    var seen_a = std.mem.zeroes([128][32]u8);
    var seen_b = std.mem.zeroes([64][32]u8);
    for (0..256) |tid| {
        const r_idx = tid >> 2;
        const col_off = (tid & 3) * 8;
        for (0..8) |c| {
            seen_a[r_idx][col_off + c] += 1;
            seen_a[r_idx + 64][col_off + c] += 1;
            seen_b[r_idx][col_off + c] += 1;
        }
    }
    for (0..128) |r| {
        for (0..32) |c| try std.testing.expectEqual(@as(u8, 1), seen_a[r][c]);
    }
    for (0..64) |r| {
        for (0..32) |c| try std.testing.expectEqual(@as(u8, 1), seen_b[r][c]);
    }

    // 2. Verify 4x2 wave spatial layout, wave-private shared_c two-phase epilogue, and exact SiTU->F16 numerics across 128x64.
    var gate_mat = std.mem.zeroes([128][64]f32);
    var up_mat = std.mem.zeroes([128][64]f32);
    for (0..128) |r| {
        for (0..64) |c| {
            const rf: f32 = @floatFromInt(r);
            const cf: f32 = @floatFromInt(c);
            gate_mat[r][c] = (rf - 63.5) * 0.15 + (cf - 31.5) * 0.07;
            up_mat[r][c] = (cf - 31.5) * 0.21 - (rf - 63.5) * 0.05;
        }
    }

    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    var out_cov = std.mem.zeroes([128][64]u8);
    var out_f16 = std.mem.zeroes([128][64]f16);

    for (0..4) |ri| {
        var shared_c = std.mem.zeroes([8 * 256]f32);
        var lane_g = std.mem.zeroes([8][32][8]f32);
        for (0..8) |ly| {
            const wy = ly >> 1;
            const wx = ly & 1;
            const wm = wy << 5;
            const wn = wx << 5;
            for (0..16) |r| {
                for (0..16) |c| {
                    shared_c[ly * 256 + r * 16 + c] = gate_mat[wm + tile_dm[ri] + r][wn + tile_dn[ri] + c];
                }
            }
        }
        for (0..8) |ly| {
            for (0..32) |lx| {
                for (0..8) |s| {
                    lane_g[ly][lx][s] = shared_c[ly * 256 + s * 32 + lx];
                }
            }
        }
        for (0..8) |ly| {
            const wy = ly >> 1;
            const wx = ly & 1;
            const wm = wy << 5;
            const wn = wx << 5;
            for (0..16) |r| {
                for (0..16) |c| {
                    shared_c[ly * 256 + r * 16 + c] = up_mat[wm + tile_dm[ri] + r][wn + tile_dn[ri] + c];
                }
            }
        }
        for (0..8) |ly| {
            const wy = ly >> 1;
            const wx = ly & 1;
            const wm = wy << 5;
            const wn = wx << 5;
            for (0..32) |lx| {
                const lm0 = wm + tile_dm[ri] + (lx >> 4);
                const ln = wn + tile_dn[ri] + (lx & 15);
                for (0..8) |s| {
                    const lm = lm0 + s * 2;
                    const u_val = shared_c[ly * 256 + s * 32 + lx];
                    out_f16[lm][ln] = @floatCast(refSituF32(lane_g[ly][lx][s], u_val));
                    out_cov[lm][ln] += 1;
                }
            }
        }
    }

    for (0..128) |r| {
        for (0..64) |c| {
            try std.testing.expectEqual(@as(u8, 1), out_cov[r][c]);
            const expected: f16 = @floatCast(refSituF32(gate_mat[r][c], up_mat[r][c]));
            try std.testing.expectEqual(@as(u16, @bitCast(expected)), @as(u16, @bitCast(out_f16[r][c])));
        }
    }
}

pub fn refSafeTanhF32(x: f32) f32 {
    return std.math.tanh(std.math.clamp(x, -15.0, 15.0));
}

test "wave 12b 64x64 LoopCtrlUpBlendWmma coverage and numeric exactness" {
    const a = std.testing.allocator;
    const shapes = [_][2]usize{ .{ 77, 134 }, .{ 16, 256 }, .{ 64, 128 } };
    const tile_dm = [4]usize{ 0, 0, 16, 16 };
    const tile_dn = [4]usize{ 0, 16, 0, 16 };
    const w_half_elems: usize = LOOP_CTRL_WMMA_TILE_N * LDS_STRIDE_K32;

    for (shapes) |sh| {
        const rows = sh[0];
        const h_dim = sh[1];
        const k_dim: usize = LOOP_CTRL_GATE_RANK;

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
        const sentinel: f32 = -999.25;
        const out_gpu = try a.alloc(f32, rows * h_dim + 16);
        defer a.free(out_gpu);
        const out_cov = try a.alloc(u8, rows * h_dim);
        defer a.free(out_cov);
        @memset(out_gpu, sentinel);
        @memset(out_cov, 0);

        for (0..rows) |r| {
            const rf: f32 = @floatFromInt(r);
            const c0 = 0.25 + 0.03 * @mod(rf, 17.0);
            msg_w[r * 2 + 0] = c0;
            msg_w[r * 2 + 1] = 1.0 - c0;
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const z_raw: f32 = if (r == 0 and k < 8) 3.5 else @sin(rf * 0.37 + kf * 0.19) * 0.6;
                zeta_f16[r * k_dim + k] = @floatCast(z_raw);
            }
            for (0..h_dim) |d| {
                const df: f32 = @floatFromInt(d);
                h_buf[r * h_dim + d] = @cos(rf * 0.23 - df * 0.07) * 1.4;
                b0_buf[r * h_dim + d] = @sin(rf * 0.17 + df * 0.11) * 1.1;
                b1_buf[r * h_dim + d] = @cos(rf * 0.31 + df * 0.05) * 0.9;
            }
        }
        for (0..h_dim) |d| {
            const df: f32 = @floatFromInt(d);
            for (0..k_dim) |k| {
                const kf: f32 = @floatFromInt(k);
                const f_raw: f32 = if (d == 0 and k < 8) 2.5 else @sin(df * 0.29 + kf * 0.11) * 0.35;
                const g_raw: f32 = if (d == 1 and k < 8) -2.5 else @cos(df * 0.17 - kf * 0.23) * 0.35;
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
                var shared_z = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M * LDS_STRIDE_K32]f16);
                var shared_w = std.mem.zeroes([2 * w_half_elems]f16);
                var shared_c = std.mem.zeroes([8 * 256]f32);
                var shared_c0 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var shared_c1 = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M]f32);
                var acc = std.mem.zeroes([8][4][16][16]f32);

                for (0..64) |tid| {
                    const c_row = wg_m0 + tid;
                    if (c_row < rows) {
                        shared_c0[tid] = msg_w[c_row * 2 + 0];
                        shared_c1[tid] = msg_w[c_row * 2 + 1];
                    }
                }

                // Simulate both K=32 tiles (kt = 0, 32) with 16B-aligned cooperative loads and 2x2 WMMA.
                var kt: usize = 0;
                while (kt < k_dim) : (kt += WMMA_K_TILE) {
                    var seen_z = std.mem.zeroes([LOOP_CTRL_WMMA_TILE_M][WMMA_K_TILE]u8);
                    var seen_w = std.mem.zeroes([2 * LOOP_CTRL_WMMA_TILE_N][WMMA_K_TILE]u8);
                    for (0..256) |tid| {
                        const r_idx = tid >> 2;
                        const col_off = (tid & 3) << 3;
                        const z_gm = wg_m0 + r_idx;
                        const w_gn = wg_n0 + r_idx;
                        try std.testing.expectEqual(@as(usize, 0), ((z_gm * k_dim + kt + col_off) * 2) % 16);
                        try std.testing.expectEqual(@as(usize, 0), ((w_gn * k_dim + kt + col_off) * 2) % 16);
                        for (0..8) |j| {
                            shared_z[r_idx * LDS_STRIDE_K32 + col_off + j] = if (z_gm < rows) zeta_f16[z_gm * k_dim + kt + col_off + j] else 0.0;
                            shared_w[r_idx * LDS_STRIDE_K32 + col_off + j] = if (w_gn < h_dim) forget_f16[w_gn * k_dim + kt + col_off + j] else 0.0;
                            shared_w[w_half_elems + r_idx * LDS_STRIDE_K32 + col_off + j] = if (w_gn < h_dim) gain_f16[w_gn * k_dim + kt + col_off + j] else 0.0;
                            seen_z[r_idx][col_off + j] += 1;
                            seen_w[r_idx][col_off + j] += 1;
                            seen_w[r_idx + 64][col_off + j] += 1;
                        }
                    }
                    for (0..LOOP_CTRL_WMMA_TILE_M) |r| {
                        for (0..WMMA_K_TILE) |k| try std.testing.expectEqual(@as(u8, 1), seen_z[r][k]);
                    }
                    for (0..2 * LOOP_CTRL_WMMA_TILE_N) |r| {
                        for (0..WMMA_K_TILE) |k| try std.testing.expectEqual(@as(u8, 1), seen_w[r][k]);
                    }

                    for (0..8) |ly| {
                        const half = ly >> 2;
                        const w = ly & 3;
                        const wm_off = (w >> 1) * 32;
                        const wn_off = (w & 1) * 32;
                        const w_row_base = half * LOOP_CTRL_WMMA_TILE_N + wn_off;
                        var ks: usize = 0;
                        while (ks < WMMA_K_TILE) : (ks += 16) {
                            for (0..4) |ti| {
                                for (0..16) |mi| {
                                    for (0..16) |ni| {
                                        var s = acc[ly][ti][mi][ni];
                                        for (0..16) |ki| {
                                            const av: f32 = @floatCast(shared_z[(wm_off + tile_dm[ti] + mi) * LDS_STRIDE_K32 + ks + ki]);
                                            const bv: f32 = @floatCast(shared_w[(w_row_base + tile_dn[ti] + ni) * LDS_STRIDE_K32 + ks + ki]);
                                            s = @mulAdd(f32, av, bv, s);
                                        }
                                        acc[ly][ti][mi][ni] = s;
                                    }
                                }
                            }
                        }
                    }
                }

                // Simulate exact 4-step fused emitSafeTanh + bank blend epilogue.
                for (0..4) |ri| {
                    for (0..8) |ly| {
                        for (0..16) |mi| {
                            for (0..16) |ni| {
                                shared_c[ly * 256 + mi * 16 + ni] = acc[ly][ri][mi][ni];
                            }
                        }
                    }
                    for (0..8) |ly| {
                        const half = ly >> 2;
                        const w = ly & 3;
                        const wm_off = (w >> 1) * 32;
                        const wn_off = (w & 1) * 32;
                        const g_c_base = w * 256;
                        const u_c_base = g_c_base + 1024;
                        const base_lm = wm_off + tile_dm[ri];
                        const base_n = wg_n0 + wn_off + tile_dn[ri];
                        for (0..32) |lx| {
                            const ep_elem0 = half * 128 + lx;
                            for (0..4) |s| {
                                const elem = ep_elem0 + s * 32;
                                const lm = base_lm + (elem >> 4);
                                const gm = wg_m0 + lm;
                                const gn = base_n + (elem & 15);
                                if (gm < rows and gn < h_dim) {
                                    const fv = refSafeTanhF32(shared_c[g_c_base + elem]);
                                    const gv = refSafeTanhF32(shared_c[u_c_base + elem]);
                                    const c0_r = shared_c0[lm];
                                    const c1_r = shared_c1[lm];
                                    const hv = h_buf[gm * h_dim + gn];
                                    const mv = @mulAdd(f32, c0_r, b0_buf[gm * h_dim + gn], c1_r * b1_buf[gm * h_dim + gn]);
                                    out_gpu[gm * h_dim + gn] = @mulAdd(f32, 1.0 - fv, hv, gv * mv);
                                    out_cov[gm * h_dim + gn] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compare against independent scalar f64 reference and verify sentinel guard tail.
        var max_err: f32 = 0.0;
        for (0..rows) |r| {
            const c0: f64 = msg_w[r * 2 + 0];
            const c1: f64 = msg_w[r * 2 + 1];
            for (0..h_dim) |d| {
                try std.testing.expectEqual(@as(u8, 1), out_cov[r * h_dim + d]);
                var f_acc: f64 = 0.0;
                var g_acc: f64 = 0.0;
                for (0..k_dim) |k| {
                    const zv: f64 = @floatCast(zeta_f16[r * k_dim + k]);
                    const fw: f64 = @floatCast(forget_f16[d * k_dim + k]);
                    const gw: f64 = @floatCast(gain_f16[d * k_dim + k]);
                    f_acc += zv * fw;
                    g_acc += zv * gw;
                }
                const fv = std.math.tanh(std.math.clamp(f_acc, -15.0, 15.0));
                const gv = std.math.tanh(std.math.clamp(g_acc, -15.0, 15.0));
                const mv = c0 * @as(f64, b0_buf[r * h_dim + d]) + c1 * @as(f64, b1_buf[r * h_dim + d]);
                const expected: f32 = @floatCast((1.0 - fv) * @as(f64, h_buf[r * h_dim + d]) + gv * mv);
                const err = @abs(out_gpu[r * h_dim + d] - expected);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 5e-4);
        for (rows * h_dim..out_gpu.len) |idx| {
            try std.testing.expectEqual(sentinel, out_gpu[idx]);
        }
    }
}

pub fn readU32Le(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off .. off + 4][0..4], .little);
}

pub fn unpackF16PairRef(word: u32) [2]f32 {
    const lo: f16 = @bitCast(@as(u16, @truncate(word)));
    const hi: f16 = @bitCast(@as(u16, @truncate(word >> 16)));
    return .{ @floatCast(lo), @floatCast(hi) };
}
