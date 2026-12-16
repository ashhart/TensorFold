// GuSituF16M4 address alignment and CPU parity tests for kernels_inkling2_m4.
const std = @import("std");
const owner = @import("kernels_inkling2_m4.zig");
const TILE_M4 = owner.TILE_M4;
const ceilDiv = owner.ceilDiv;
const GU_ROWS_PER_WG = owner.GU_ROWS_PER_WG;
const QK4_256_TILE_ELEMS = owner.QK4_256_TILE_ELEMS;
const QK4_256_TILE_BYTES = owner.QK4_256_TILE_BYTES;
const QK4_256_HEADER_BYTES = owner.QK4_256_HEADER_BYTES;
const SITU_BETA_F32 = owner.SITU_BETA_F32;
const SITU_BETA_INV_F32 = owner.SITU_BETA_INV_F32;
const SITU_LIN_BETA_F32 = owner.SITU_LIN_BETA_F32;
const SITU_LIN_BETA_INV_F32 = owner.SITU_LIN_BETA_INV_F32;

pub fn packF16PairBitsRef(lo: f16, hi: f16) u32 {
    const lo_u: u16 = @bitCast(lo);
    const hi_u: u16 = @bitCast(hi);
    return @as(u32, lo_u) | (@as(u32, hi_u) << 16);
}

pub fn unpackF16PairRef(word: u32) [2]f32 {
    const lo_h: f16 = @bitCast(@as(u16, @truncate(word)));
    const hi_h: f16 = @bitCast(@as(u16, @truncate(word >> 16)));
    return .{ @floatCast(lo_h), @floatCast(hi_h) };
}

pub fn readU32Le(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

pub fn refSituF32(g: f32, u: f32) f32 {
    const g_term = (SITU_BETA_F32 * std.math.tanh(std.math.clamp(g * SITU_BETA_INV_F32, -15.0, 15.0))) * (1.0 / (1.0 + @exp(-g)));
    const u_term = SITU_LIN_BETA_F32 * std.math.tanh(std.math.clamp(u * SITU_LIN_BETA_INV_F32, -15.0, 15.0));
    return g_term * u_term;
}

pub fn refSituF64(g: f64, u: f64) f64 {
    const g_term = (4.0 * std.math.tanh(std.math.clamp(g * 0.25, -15.0, 15.0))) * (1.0 / (1.0 + @exp(-g)));
    const u_term = 25.0 * std.math.tanh(std.math.clamp(u * 0.04, -15.0, 15.0));
    return g_term * u_term;
}

test "wave 21 GuSituF16M4 address alignment, 1x coverage, and end-to-end CPU parity" {
    const a = std.testing.allocator;

    // 1. Prove exact 1x element coverage and 16-byte FP16 activation alignment across n_tiles = 1, 2, 4, 5, 9.
    const x_base_addr: u64 = 0x0000_0005_2468_0000;
    const w_base_addr: u64 = 0x0000_0008_CAFE_0000;
    const test_h_dims = [_]u32{ 256, 512, 1024, 1280, 2304 };
    for (test_h_dims) |h_dim| {
        const n_tiles = h_dim >> 8;
        const n_tiles_4 = n_tiles & 0xFFFF_FFFC;
        const cov = try a.alloc(u8, h_dim);
        defer a.free(cov);
        @memset(cov, 0);

        for (0..32) |lane_usize| {
            const lane: u32 = @intCast(lane_usize);
            var t: u32 = 0;
            while (t < n_tiles_4) : (t += 4) {
                const tile_in_4 = lane >> 3;
                const v4_in_tile = lane & 7;
                const pay_off_fast = QK4_256_HEADER_BYTES + (v4_in_tile << 4);
                const tile_addr = w_base_addr + @as(u64, t + tile_in_4) * QK4_256_TILE_BYTES;
                try std.testing.expectEqual(@as(u64, 0), (tile_addr + pay_off_fast) % 16);
                const k0 = (t << 8) + (lane << 5);
                for (0..4) |wi| {
                    const kw0 = k0 + @as(u32, @intCast(wi * 8));
                    for (0..TILE_M4) |tok| {
                        const row_addr = x_base_addr + ((@as(u64, tok) * @as(u64, h_dim)) << 1);
                        const x_addr = row_addr + (@as(u64, kw0) << 1);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| cov[kw0 + ni] += 1;
                }
            }
            while (t < n_tiles) : (t += 1) {
                const k0_t = (t << 8) + (lane << 3);
                for (0..TILE_M4) |tok| {
                    const row_addr = x_base_addr + ((@as(u64, tok) * @as(u64, h_dim)) << 1);
                    const x_addr = row_addr + (@as(u64, k0_t) << 1);
                    try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                }
                for (0..8) |ni| cov[k0_t + ni] += 1;
            }
        }
        for (cov) |c| try std.testing.expectEqual(@as(u8, 1), c);
    }

    // 2. End-to-end CPU parity across h_dim = 256, 2304, i_dim = 128..1152 (+ odd 13), m_count = 1..4
    const Case = struct { h_dim: usize, i_dim: usize, m_start: usize, m_count: usize, expert_id: usize };
    const cases = [_]Case{
        .{ .h_dim = 256, .i_dim = 13, .m_start = 1, .m_count = 3, .expert_id = 1 },
        .{ .h_dim = 256, .i_dim = 128, .m_start = 0, .m_count = 1, .expert_id = 0 },
        .{ .h_dim = 256, .i_dim = 256, .m_start = 2, .m_count = 2, .expert_id = 1 },
        .{ .h_dim = 256, .i_dim = 384, .m_start = 1, .m_count = 3, .expert_id = 0 },
        .{ .h_dim = 256, .i_dim = 512, .m_start = 3, .m_count = 4, .expert_id = 1 },
        .{ .h_dim = 256, .i_dim = 640, .m_start = 0, .m_count = 2, .expert_id = 0 },
        .{ .h_dim = 256, .i_dim = 768, .m_start = 2, .m_count = 3, .expert_id = 1 },
        .{ .h_dim = 256, .i_dim = 1024, .m_start = 1, .m_count = 4, .expert_id = 0 },
        .{ .h_dim = 256, .i_dim = 1152, .m_start = 4, .m_count = 4, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 128, .m_start = 0, .m_count = 1, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 256, .m_start = 1, .m_count = 2, .expert_id = 0 },
        .{ .h_dim = 2304, .i_dim = 384, .m_start = 2, .m_count = 3, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 512, .m_start = 0, .m_count = 4, .expert_id = 0 },
        .{ .h_dim = 2304, .i_dim = 640, .m_start = 3, .m_count = 1, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 768, .m_start = 1, .m_count = 2, .expert_id = 0 },
        .{ .h_dim = 2304, .i_dim = 1024, .m_start = 2, .m_count = 3, .expert_id = 1 },
        .{ .h_dim = 2304, .i_dim = 1152, .m_start = 2, .m_count = 4, .expert_id = 1 },
    };
    const sentinel_bits: u16 = 0x7C01;
    const n_rows_in: usize = 6;

    for (cases) |gc| {
        const n_experts: usize = gc.expert_id + 1;
        const n_tiles = gc.h_dim >> 8;
        const n_tiles_4 = n_tiles & ~@as(usize, 3);
        const row_stride = n_tiles * QK4_256_TILE_BYTES;
        const exp_stride = 2 * gc.i_dim * row_stride;
        const total_m = gc.m_start + gc.m_count + 2;

        const w_bytes = try a.alloc(u8, n_experts * exp_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        const exp_off = gc.expert_id * exp_stride;
        for (0..2 * gc.i_dim) |r| {
            for (0..n_tiles) |t| {
                const base = exp_off + r * row_stride + t * QK4_256_TILE_BYTES;
                for (0..4) |sub| {
                    const sc_h: f16 = @floatCast(0.008 + @as(f32, @floatFromInt((r * 3 + t + sub) & 7)) * 0.0012);
                    const bi_h: f16 = @floatCast(-0.06 + @as(f32, @floatFromInt((r * 5 + t * 2 + sub) & 7)) * 0.011);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..128) |bi| {
                    const lo: u8 = @intCast((r * 7 + t * 5 + bi * 3) & 15);
                    const hi: u8 = @intCast((r * 3 + t * 11 + bi * 7 + 1) & 15);
                    w_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const x_bytes = try a.alloc(u8, n_rows_in * gc.h_dim * 2);
        defer a.free(x_bytes);
        for (0..n_rows_in) |row| {
            for (0..gc.h_dim) |k| {
                const xv_f16: f16 = @floatCast(@sin(@as(f32, @floatFromInt(row)) * 0.43 + @as(f32, @floatFromInt(k)) * 0.017) * 0.09);
                std.mem.writeInt(u16, x_bytes[(row * gc.h_dim + k) * 2 ..][0..2], @bitCast(xv_f16), .little);
            }
        }

        var bucket_tok = try a.alloc(u32, total_m);
        defer a.free(bucket_tok);
        for (0..total_m) |m| {
            bucket_tok[m] = @intCast((m * 5 + 1) % n_rows_in);
        }

        const out_bytes = try a.alloc(u8, total_m * gc.i_dim * 2 + 16);
        defer a.free(out_bytes);
        var si: usize = 0;
        while (si < out_bytes.len) : (si += 2) {
            std.mem.writeInt(u16, out_bytes[si..][0..2], sentinel_bits, .little);
        }

        const n_wg_x = ceilDiv(@intCast(gc.i_dim), GU_ROWS_PER_WG);
        var max_err: f32 = 0.0;

        for (0..n_wg_x) |wg_x| {
            for (0..GU_ROWS_PER_WG) |ly| {
                const r = (wg_x << 2) + ly;
                if (r >= gc.i_dim) continue;
                const g_row = exp_off + r * row_stride;
                const u_row = g_row + gc.i_dim * row_stride;

                var sum_g = std.mem.zeroes([TILE_M4]f32);
                var sum_u = std.mem.zeroes([TILE_M4]f32);
                for (0..32) |lane| {
                    var ag = std.mem.zeroes([TILE_M4]f32);
                    var au = std.mem.zeroes([TILE_M4]f32);
                    var t: usize = 0;
                    while (t < n_tiles_4) : (t += 4) {
                        const tile_in_4 = lane >> 3;
                        const v4_in_tile = lane & 7;
                        const sub = v4_in_tile >> 1;
                        const tile_off = (t + tile_in_4) * QK4_256_TILE_BYTES;
                        const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_row + tile_off + sub * 4));
                        const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_row + tile_off + sub * 4));
                        const k0 = (t << 8) + (lane << 5);
                        for (0..4) |wi| {
                            const gw_word = readU32Le(w_bytes, g_row + tile_off + QK4_256_HEADER_BYTES + v4_in_tile * 16 + wi * 4);
                            const uw_word = readU32Le(w_bytes, u_row + tile_off + QK4_256_HEADER_BYTES + v4_in_tile * 16 + wi * 4);
                            var gw: [8]f32 = undefined;
                            var uw: [8]f32 = undefined;
                            for (0..8) |ni| {
                                const qg: f32 = @floatFromInt((gw_word >> @intCast(ni * 4)) & 0xF);
                                const qu: f32 = @floatFromInt((uw_word >> @intCast(ni * 4)) & 0xF);
                                gw[ni] = @mulAdd(f32, qg, g_sb[0], g_sb[1]);
                                uw[ni] = @mulAdd(f32, qu, u_sb[0], u_sb[1]);
                            }
                            const kw0 = k0 + wi * 8;
                            for (0..gc.m_count) |lm| {
                                const tok = bucket_tok[gc.m_start + lm];
                                const x_off = (tok * gc.h_dim + kw0) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(x_bytes, x_off + pi * 4));
                                    ag[lm] = @mulAdd(f32, xp[0], gw[pi * 2], ag[lm]);
                                    au[lm] = @mulAdd(f32, xp[0], uw[pi * 2], au[lm]);
                                    ag[lm] = @mulAdd(f32, xp[1], gw[pi * 2 + 1], ag[lm]);
                                    au[lm] = @mulAdd(f32, xp[1], uw[pi * 2 + 1], au[lm]);
                                }
                            }
                        }
                    }
                    while (t < n_tiles) : (t += 1) {
                        const sub = lane >> 3;
                        const tile_off = t * QK4_256_TILE_BYTES;
                        const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_row + tile_off + sub * 4));
                        const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_row + tile_off + sub * 4));
                        const gw_word = readU32Le(w_bytes, g_row + tile_off + QK4_256_HEADER_BYTES + lane * 4);
                        const uw_word = readU32Le(w_bytes, u_row + tile_off + QK4_256_HEADER_BYTES + lane * 4);
                        var gw: [8]f32 = undefined;
                        var uw: [8]f32 = undefined;
                        for (0..8) |ni| {
                            const qg: f32 = @floatFromInt((gw_word >> @intCast(ni * 4)) & 0xF);
                            const qu: f32 = @floatFromInt((uw_word >> @intCast(ni * 4)) & 0xF);
                            gw[ni] = @mulAdd(f32, qg, g_sb[0], g_sb[1]);
                            uw[ni] = @mulAdd(f32, qu, u_sb[0], u_sb[1]);
                        }
                        const k0_t = (t << 8) + (lane << 3);
                        for (0..gc.m_count) |lm| {
                            const tok = bucket_tok[gc.m_start + lm];
                            const x_off = (tok * gc.h_dim + k0_t) * 2;
                            for (0..4) |pi| {
                                const xp = unpackF16PairRef(readU32Le(x_bytes, x_off + pi * 4));
                                ag[lm] = @mulAdd(f32, xp[0], gw[pi * 2], ag[lm]);
                                au[lm] = @mulAdd(f32, xp[0], uw[pi * 2], au[lm]);
                                ag[lm] = @mulAdd(f32, xp[1], gw[pi * 2 + 1], ag[lm]);
                                au[lm] = @mulAdd(f32, xp[1], uw[pi * 2 + 1], au[lm]);
                            }
                        }
                    }
                    for (0..gc.m_count) |lm| {
                        sum_g[lm] += ag[lm];
                        sum_u[lm] += au[lm];
                    }
                }
                for (0..gc.m_count) |lm| {
                    const dst_off = ((gc.m_start + lm) * gc.i_dim + r) * 2;
                    const out_h: f16 = @floatCast(refSituF32(sum_g[lm], sum_u[lm]));
                    std.mem.writeInt(u16, out_bytes[dst_off..][0..2], @bitCast(out_h), .little);
                }
            }
        }

        for (0..gc.m_count) |lm| {
            const tok = bucket_tok[gc.m_start + lm];
            for (0..gc.i_dim) |r| {
                var g_ref: f64 = 0.0;
                var u_ref: f64 = 0.0;
                for (0..gc.h_dim) |k| {
                    const ti = k >> 8;
                    const sub = (k >> 6) & 3;
                    const byte_idx = (k & 255) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const g_base = exp_off + r * row_stride + ti * QK4_256_TILE_BYTES;
                    const u_base = g_base + gc.i_dim * row_stride;
                    const g_sb = unpackF16PairRef(readU32Le(w_bytes, g_base + sub * 4));
                    const u_sb = unpackF16PairRef(readU32Le(w_bytes, u_base + sub * 4));
                    const qg: f64 = @floatFromInt((w_bytes[g_base + QK4_256_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    const qu: f64 = @floatFromInt((w_bytes[u_base + QK4_256_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    const x_bits = std.mem.readInt(u16, x_bytes[(tok * gc.h_dim + k) * 2 ..][0..2], .little);
                    const xv: f64 = @floatCast(@as(f16, @bitCast(x_bits)));
                    g_ref += xv * (qg * @as(f64, g_sb[0]) + @as(f64, g_sb[1]));
                    u_ref += xv * (qu * @as(f64, u_sb[0]) + @as(f64, u_sb[1]));
                }
                const dst_off = ((gc.m_start + lm) * gc.i_dim + r) * 2;
                const got_f32: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, out_bytes[dst_off..][0..2], .little))));
                const exp_f32: f32 = @floatCast(@as(f16, @floatCast(refSituF64(g_ref, u_ref))));
                const err = @abs(got_f32 - exp_f32);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 1e-3);

        for (0..gc.m_start * gc.i_dim) |idx| {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[idx * 2 ..][0..2], .little));
        }
        var tail_off = (gc.m_start + gc.m_count) * gc.i_dim * 2;
        while (tail_off < out_bytes.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[tail_off..][0..2], .little));
        }
    }
}
