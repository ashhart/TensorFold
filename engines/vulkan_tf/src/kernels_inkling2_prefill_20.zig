//! Part 20 of 34 of kernels_inkling2_prefill.zig: tests.
const MOE_BUCKET_GEMV_TILE_M = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M;
const MOE_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GEMV_ROWS_PER_WG;
const MOE_GU_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GU_GEMV_ROWS_PER_WG;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const refSituF32 = @import("kernels_inkling2_prefill_17.zig").refSituF32;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const unpackF16PairRef = @import("kernels_inkling2_prefill_17.zig").unpackF16PairRef;

test "wave 15b 1-row MoeBucketGemvGuSitu numeric exactness and SiTU parity" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 4), MOE_GU_GEMV_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 288), ceilDiv(1152, MOE_GU_GEMV_ROWS_PER_WG));

    const Case = struct {
        h_dim: usize,
        i_dim: usize,
        m_counts: []const usize,
    };
    const cases = [_]Case{
        .{ .h_dim = 2304, .i_dim = 24, .m_counts = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
        .{ .h_dim = 2304, .i_dim = 23, .m_counts = &.{ 8, 5, 1, 0 } },
        .{ .h_dim = 2304, .i_dim = 1, .m_counts = &.{3} },
        .{ .h_dim = 256, .i_dim = 15, .m_counts = &.{ 1, 7 } },
        .{ .h_dim = 1024, .i_dim = 16, .m_counts = &.{ 4, 8 } },
    };

    for (cases) |c| {
        const n_tiles = c.h_dim >> 8;
        const n_tiles_4 = n_tiles & ~@as(usize, 3);
        const row_stride = n_tiles * QK4_256_TILE_BYTES;
        const i_stride = c.i_dim * row_stride;
        const exp_stride = 2 * i_stride;
        const num_experts = c.m_counts.len;

        const w_bytes = try a.alloc(u8, num_experts * exp_stride);
        defer a.free(w_bytes);
        for (0..num_experts) |e| {
            for (0..2 * c.i_dim) |r| {
                for (0..n_tiles) |ti| {
                    const base = e * exp_stride + r * row_stride + ti * QK4_256_TILE_BYTES;
                    for (0..4) |sub| {
                        const seed: f32 = @floatFromInt((e * 11 + r * 7 + ti * 5 + sub * 3) % 23);
                        const sc_h: f16 = @floatCast(0.015 + seed * 0.003);
                        const bi_h: f16 = @floatCast(-0.14 + seed * 0.011);
                        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                        std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], hdr, .little);
                    }
                    for (0..128) |bi| {
                        const lo: u8 = @intCast((e * 3 + r * 5 + ti * 7 + bi * 11) & 15);
                        const hi: u8 = @intCast((e * 7 + r * 3 + ti * 13 + bi * 5 + 1) & 15);
                        w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                    }
                }
            }
        }

        const n_tokens: usize = 8;
        const x_buf = try a.alloc(f32, n_tokens * c.h_dim);
        defer a.free(x_buf);
        for (0..n_tokens) |tok| {
            for (0..c.h_dim) |k| {
                const tf: f32 = @floatFromInt(tok);
                const kf: f32 = @floatFromInt(k);
                x_buf[tok * c.h_dim + k] = @sin(tf * 0.53 + kf * 0.019) * 0.65;
            }
        }

        var total_pairs: usize = 0;
        for (c.m_counts) |mc| total_pairs += mc;
        const bucket_tok = try a.alloc(u32, @max(total_pairs, 1));
        defer a.free(bucket_tok);
        for (0..total_pairs) |pi| bucket_tok[pi] = @intCast((pi * 3 + 1) % n_tokens);

        const sentinel: f32 = -888.75;
        const out_gpu = try a.alloc(f32, @max(total_pairs, 1) * c.i_dim + 16);
        defer a.free(out_gpu);
        const out_cov = try a.alloc(u8, @max(total_pairs, 1) * c.i_dim);
        defer a.free(out_cov);
        @memset(out_gpu, sentinel);
        @memset(out_cov, 0);

        const n_wg_x = ceilDiv(@intCast(c.i_dim), MOE_GU_GEMV_ROWS_PER_WG);
        var m_cursor: usize = 0;
        for (c.m_counts, 0..) |m_count, tile_id| {
            const expert_id = tile_id;
            const m_start = m_cursor;
            m_cursor += m_count;

            for (0..n_wg_x) |wg_x| {
                for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                    const r = (wg_x << 2) + ly;
                    if (r >= c.i_dim) continue;

                    const g_base = expert_id * exp_stride + r * row_stride;
                    const u_base = g_base + i_stride;
                    var acc_g = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);
                    var acc_u = std.mem.zeroes([32][MOE_BUCKET_GEMV_TILE_M]f32);

                    var t: usize = 0;
                    while (t < n_tiles_4) : (t += 4) {
                        for (0..32) |lane| {
                            const tile_in_4 = lane >> 3;
                            const v4_in_tile = lane & 7;
                            const hdr_off = (v4_in_tile >> 1) * 4;
                            const pay_off = QK4_256_HEADER_BYTES + v4_in_tile * 16;
                            const tile_off = (t + tile_in_4) * QK4_256_TILE_BYTES;
                            try std.testing.expectEqual(@as(usize, 0), (g_base + tile_off + pay_off) % 16);
                            try std.testing.expectEqual(@as(usize, 0), (u_base + tile_off + pay_off) % 16);
                            const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + tile_off + hdr_off));
                            const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + tile_off + hdr_off));
                            const k0 = (t << 8) + (lane << 5);
                            for (0..4) |wi| {
                                const gw = readU32Le(w_bytes, g_base + tile_off + pay_off + wi * 4);
                                const uw = readU32Le(w_bytes, u_base + tile_off + pay_off + wi * 4);
                                const kw0 = k0 + wi * 8;
                                for (0..m_count) |lm| {
                                    const tok = bucket_tok[m_start + lm];
                                    const x_off = tok * c.h_dim + kw0;
                                    try std.testing.expectEqual(@as(usize, 0), (x_off * 4) % 16);
                                    for (0..8) |ni| {
                                        const sh: u5 = @intCast(ni * 4);
                                        const xv = x_buf[x_off + ni];
                                        const qg: f32 = @floatFromInt((gw >> sh) & 0xF);
                                        const qu: f32 = @floatFromInt((uw >> sh) & 0xF);
                                        acc_g[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, qg, g_sb[0], g_sb[1]), acc_g[lane][lm]);
                                        acc_u[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, qu, u_sb[0], u_sb[1]), acc_u[lane][lm]);
                                    }
                                }
                            }
                        }
                    }
                    while (t < n_tiles) : (t += 1) {
                        for (0..32) |lane| {
                            const hdr_off = (lane >> 3) * 4;
                            const pay_off = QK4_256_HEADER_BYTES + lane * 4;
                            const tile_off = t * QK4_256_TILE_BYTES;
                            const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + tile_off + hdr_off));
                            const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + tile_off + hdr_off));
                            const gw = readU32Le(w_bytes, g_base + tile_off + pay_off);
                            const uw = readU32Le(w_bytes, u_base + tile_off + pay_off);
                            const k0 = (t << 8) + (lane << 3);
                            for (0..m_count) |lm| {
                                const tok = bucket_tok[m_start + lm];
                                const x_off = tok * c.h_dim + k0;
                                try std.testing.expectEqual(@as(usize, 0), (x_off * 4) % 16);
                                for (0..8) |ni| {
                                    const sh: u5 = @intCast(ni * 4);
                                    const xv = x_buf[x_off + ni];
                                    const qg: f32 = @floatFromInt((gw >> sh) & 0xF);
                                    const qu: f32 = @floatFromInt((uw >> sh) & 0xF);
                                    acc_g[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, qg, g_sb[0], g_sb[1]), acc_g[lane][lm]);
                                    acc_u[lane][lm] = @mulAdd(f32, xv, @mulAdd(f32, qu, u_sb[0], u_sb[1]), acc_u[lane][lm]);
                                }
                            }
                        }
                    }

                    for (0..m_count) |lm| {
                        var g_s: f32 = 0.0;
                        var u_s: f32 = 0.0;
                        for (0..32) |lane| {
                            g_s += acc_g[lane][lm];
                            u_s += acc_u[lane][lm];
                        }
                        const dst_row = m_start + lm;
                        out_gpu[dst_row * c.i_dim + r] = refSituF32(g_s, u_s);
                        out_cov[dst_row * c.i_dim + r] += 1;
                    }
                }
            }

            // Compare against scalar f64 QK4_256 + refSituF32 reference.
            for (0..m_count) |lm| {
                const dst_row = m_start + lm;
                const tok = bucket_tok[dst_row];
                for (0..c.i_dim) |r| {
                    try std.testing.expectEqual(@as(u8, 1), out_cov[dst_row * c.i_dim + r]);
                    var g_ref: f64 = 0.0;
                    var u_ref: f64 = 0.0;
                    for (0..n_tiles) |ti| {
                        const g_base = expert_id * exp_stride + r * row_stride + ti * QK4_256_TILE_BYTES;
                        const u_base = g_base + i_stride;
                        for (0..4) |sub| {
                            const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + sub * 4));
                            const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + sub * 4));
                            for (0..8) |w_in_sub| {
                                const wi = sub * 8 + w_in_sub;
                                const gw = readU32Le(w_bytes, g_base + QK4_256_HEADER_BYTES + wi * 4);
                                const uw = readU32Le(w_bytes, u_base + QK4_256_HEADER_BYTES + wi * 4);
                                for (0..8) |ni| {
                                    const xv: f64 = x_buf[tok * c.h_dim + ti * 256 + wi * 8 + ni];
                                    const qg: f64 = @floatFromInt((gw >> @intCast(ni * 4)) & 0xF);
                                    const qu: f64 = @floatFromInt((uw >> @intCast(ni * 4)) & 0xF);
                                    g_ref += xv * (qg * @as(f64, g_sb[0]) + @as(f64, g_sb[1]));
                                    u_ref += xv * (qu * @as(f64, u_sb[0]) + @as(f64, u_sb[1]));
                                }
                            }
                        }
                    }
                    const expected = refSituF32(@floatCast(g_ref), @floatCast(u_ref));
                    const tol: f32 = 5e-4 + 1e-4 * @abs(expected);
                    try std.testing.expectApproxEqAbs(expected, out_gpu[dst_row * c.i_dim + r], tol);
                }
            }
        }

        for (total_pairs * c.i_dim..out_gpu.len) |idx| {
            try std.testing.expectEqual(sentinel, out_gpu[idx]);
        }
    }
}
