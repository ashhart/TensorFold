// DownF16InM4 address alignment and CPU parity tests for kernels_inkling2_m4.
const std = @import("std");
const owner = @import("kernels_inkling2_m4.zig");
const refs = @import("kernels_inkling2_m4_gu_test.zig");
const TILE_M4 = owner.TILE_M4;
const ceilDiv = owner.ceilDiv;
const DOWN_ROWS_PER_WG = owner.DOWN_ROWS_PER_WG;
const GU_ROWS_PER_WG = owner.GU_ROWS_PER_WG;
const QK4_128_TILE_ELEMS = owner.QK4_128_TILE_ELEMS;
const QK4_128_TILE_BYTES = owner.QK4_128_TILE_BYTES;
const QK4_128_HEADER_BYTES = owner.QK4_128_HEADER_BYTES;
const packF16PairBitsRef = refs.packF16PairBitsRef;
const unpackF16PairRef = refs.unpackF16PairRef;
const readU32Le = refs.readU32Le;

test "wave 21 DownF16InM4 address alignment, 1x coverage, and end-to-end CPU parity" {
    const a = std.testing.allocator;

    // 1. Prove exact 1x element coverage, 8-byte weight alignment, and 16-byte stride-indexed FP16 activation
    const act_base_addr: u64 = 0x0000_0007_1234_5000;
    const w_base_addr: u64 = 0x0000_0009_ABCD_0000;
    const test_n_tiles = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 15 };
    for (test_n_tiles) |n_tiles| {
        const i_dim: u32 = n_tiles << 7;
        const n_tiles_8 = n_tiles & 0xFFFF_FFF8;
        const n_tiles_4 = n_tiles & 0xFFFF_FFFC;
        const n_tiles_2 = n_tiles & 0xFFFF_FFFE;
        const row_stride_bytes: u64 = @as(u64, n_tiles) * QK4_128_TILE_BYTES;
        const m_start: u32 = 5;
        const act_row_stride: u64 = @as(u64, i_dim) << 1;
        const act_row0: u64 = act_base_addr + ((@as(u64, m_start) * @as(u64, i_dim)) << 1);
        const w_row0_base: u64 = w_base_addr + row_stride_bytes * 6;
        const w_row1_base: u64 = w_row0_base + row_stride_bytes;

        const cov_r0 = try a.alloc(u8, i_dim);
        defer a.free(cov_r0);
        const cov_r1 = try a.alloc(u8, i_dim);
        defer a.free(cov_r1);
        @memset(cov_r0, 0);
        @memset(cov_r1, 0);

        for (0..32) |lane_usize| {
            const lane: u32 = @intCast(lane_usize);
            var t: u32 = 0;
            while (t < n_tiles_8) : (t += 8) {
                const tile8_off: u64 = @as(u64, t + (lane >> 2)) * QK4_128_TILE_BYTES;
                const v4_in = lane & 3;
                const pay8_off = QK4_128_HEADER_BYTES + (v4_in << 4);
                try std.testing.expectEqual(@as(u64, 0), (w_row0_base + tile8_off + pay8_off) % 8);
                try std.testing.expectEqual(w_row1_base + tile8_off, w_row0_base + tile8_off + row_stride_bytes);
                const k0_8 = (t << 7) + (lane << 5);
                for (0..4) |wi| {
                    const kw0 = k0_8 + @as(u32, @intCast(wi * 8));
                    for (0..TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 1);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 1), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        cov_r0[kw0 + ni] += 1;
                        cov_r1[kw0 + ni] += 1;
                    }
                }
            }

            const is_hi = lane >= 16;
            const lane_in16 = lane & 15;
            if (n_tiles_8 < n_tiles_4) {
                const tile4_in = lane_in16 >> 2;
                const v4_in4 = lane_in16 & 3;
                const pay4_off = QK4_128_HEADER_BYTES + (v4_in4 << 4);
                const tile4_base0 = w_row0_base + @as(u64, n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                const tile4_addr = if (is_hi) tile4_base0 + row_stride_bytes else tile4_base0;
                try std.testing.expectEqual(@as(u64, 0), (tile4_addr + pay4_off) % 8);
                const k0_4 = (n_tiles_8 << 7) + (lane_in16 << 5);
                for (0..4) |wi| {
                    const kw0 = k0_4 + @as(u32, @intCast(wi * 8));
                    for (0..TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 1);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 1), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        if (is_hi) cov_r1[kw0 + ni] += 1 else cov_r0[kw0 + ni] += 1;
                    }
                }
            }
            if (n_tiles_4 < n_tiles_2) {
                const tile2_in = lane_in16 >> 3;
                const v2_in2 = lane_in16 & 7;
                const pay2_off = QK4_128_HEADER_BYTES + (v2_in2 << 3);
                const tile2_base0 = w_row0_base + @as(u64, n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                const tile2_addr = if (is_hi) tile2_base0 + row_stride_bytes else tile2_base0;
                try std.testing.expectEqual(@as(u64, 0), (tile2_addr + pay2_off) % 8);
                const k0_2 = (n_tiles_4 << 7) + (lane_in16 << 4);
                for (0..2) |wi| {
                    const kw0 = k0_2 + @as(u32, @intCast(wi * 8));
                    for (0..TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 1);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 1), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        if (is_hi) cov_r1[kw0 + ni] += 1 else cov_r0[kw0 + ni] += 1;
                    }
                }
            }
            if (n_tiles_2 < n_tiles) {
                const k0_1 = (n_tiles_2 << 7) + (lane_in16 << 3);
                for (0..TILE_M4) |lm| {
                    const x_addr = act_row0 + (@as(u64, k0_1 + @as(u32, @intCast(lm)) * i_dim) << 1);
                    try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, k0_1) << 1), x_addr);
                    try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                }
                for (0..8) |ni| {
                    if (is_hi) cov_r1[k0_1 + ni] += 1 else cov_r0[k0_1 + ni] += 1;
                }
            }
        }
        for (0..i_dim) |k| {
            try std.testing.expectEqual(@as(u8, 1), cov_r0[k]);
            try std.testing.expectEqual(@as(u8, 1), cov_r1[k]);
        }
    }

    // 2. End-to-end CPU parity across i_dim = 128..1152 (+ 1920), h_dim = 256, 2304, even & odd h_dim, m_count =
    const Case = struct { i_dim: usize, h_dim: usize, m_start: usize, m_count: usize, expert_id: usize };
    const cases = [_]Case{
        .{ .i_dim = 128, .h_dim = 1, .m_start = 1, .m_count = 1, .expert_id = 1 },
        .{ .i_dim = 128, .h_dim = 256, .m_start = 0, .m_count = 1, .expert_id = 0 },
        .{ .i_dim = 256, .h_dim = 257, .m_start = 2, .m_count = 2, .expert_id = 1 },
        .{ .i_dim = 384, .h_dim = 256, .m_start = 1, .m_count = 3, .expert_id = 0 },
        .{ .i_dim = 512, .h_dim = 256, .m_start = 3, .m_count = 4, .expert_id = 1 },
        .{ .i_dim = 640, .h_dim = 257, .m_start = 0, .m_count = 2, .expert_id = 0 },
        .{ .i_dim = 768, .h_dim = 256, .m_start = 2, .m_count = 3, .expert_id = 1 },
        .{ .i_dim = 896, .h_dim = 17, .m_start = 1, .m_count = 4, .expert_id = 0 },
        .{ .i_dim = 1024, .h_dim = 256, .m_start = 0, .m_count = 4, .expert_id = 1 },
        .{ .i_dim = 1152, .h_dim = 256, .m_start = 2, .m_count = 4, .expert_id = 0 },
        .{ .i_dim = 1920, .h_dim = 25, .m_start = 1, .m_count = 3, .expert_id = 1 },
        .{ .i_dim = 128, .h_dim = 2304, .m_start = 0, .m_count = 1, .expert_id = 0 },
        .{ .i_dim = 256, .h_dim = 2304, .m_start = 1, .m_count = 2, .expert_id = 1 },
        .{ .i_dim = 384, .h_dim = 2305, .m_start = 2, .m_count = 3, .expert_id = 0 },
        .{ .i_dim = 512, .h_dim = 2304, .m_start = 0, .m_count = 4, .expert_id = 1 },
        .{ .i_dim = 640, .h_dim = 2304, .m_start = 1, .m_count = 1, .expert_id = 0 },
        .{ .i_dim = 768, .h_dim = 2304, .m_start = 2, .m_count = 2, .expert_id = 1 },
        .{ .i_dim = 1024, .h_dim = 2304, .m_start = 1, .m_count = 3, .expert_id = 0 },
        .{ .i_dim = 1152, .h_dim = 2304, .m_start = 3, .m_count = 4, .expert_id = 1 },
        .{ .i_dim = 1152, .h_dim = 2305, .m_start = 2, .m_count = 2, .expert_id = 0 },
    };
    const sentinel_bits: u16 = 0x7C01;

    for (cases) |dc| {
        const n_experts: usize = dc.expert_id + 1;
        const n_tiles = dc.i_dim >> 7;
        const n_tiles_8 = n_tiles & ~@as(usize, 7);
        const n_tiles_4 = n_tiles & ~@as(usize, 3);
        const n_tiles_2 = n_tiles & ~@as(usize, 1);
        const total_m = dc.m_start + dc.m_count + 2;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const exp_stride = dc.h_dim * row_stride;

        const w_bytes = try a.alloc(u8, n_experts * exp_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        const exp_off = dc.expert_id * exp_stride;
        for (0..dc.h_dim) |r| {
            for (0..n_tiles) |t| {
                const base = exp_off + r * row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.012 + @as(f32, @floatFromInt((r + t + sub) & 7)) * 0.002);
                    const bi_h: f16 = @floatCast(-0.08 + @as(f32, @floatFromInt((r * 5 + sub) & 7)) * 0.013);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((r * 7 + t * 5 + bi * 3) & 15);
                    const hi: u8 = @intCast((r * 3 + t * 11 + bi * 7 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const act_bytes = try a.alloc(u8, total_m * dc.i_dim * 2);
        defer a.free(act_bytes);
        for (0..total_m) |m| {
            for (0..dc.i_dim) |k| {
                const av_f16: f16 = @floatCast(@sin(@as(f32, @floatFromInt(m)) * 0.37 + @as(f32, @floatFromInt(k)) * 0.019) * 0.14);
                std.mem.writeInt(u16, act_bytes[(m * dc.i_dim + k) * 2 ..][0..2], @bitCast(av_f16), .little);
            }
        }

        const out_bytes = try a.alloc(u8, total_m * dc.h_dim * 2 + 16);
        defer a.free(out_bytes);
        var si: usize = 0;
        while (si < out_bytes.len) : (si += 2) {
            std.mem.writeInt(u16, out_bytes[si..][0..2], sentinel_bits, .little);
        }

        const h_even = (dc.h_dim & 1) == 0;
        const n_wg_x = ceilDiv(@intCast(dc.h_dim), DOWN_ROWS_PER_WG);
        const act_row0_idx = dc.m_start * dc.i_dim;
        var max_err: f32 = 0.0;

        for (0..n_wg_x) |wg_x| {
            for (0..GU_ROWS_PER_WG) |ly| {
                const r0 = ((wg_x << 2) + ly) << 1;
                if (r0 >= dc.h_dim) continue;
                const r1 = r0 + 1;
                const has_r1 = r1 < dc.h_dim;

                var sum0 = std.mem.zeroes([TILE_M4]f32);
                var sum1 = std.mem.zeroes([TILE_M4]f32);
                for (0..32) |lane| {
                    var a0 = std.mem.zeroes([TILE_M4]f32);
                    var a1 = std.mem.zeroes([TILE_M4]f32);
                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        const tile8_in = lane >> 2;
                        const v4_in = lane & 3;
                        const sub = v4_in >> 1;
                        const b0 = exp_off + r0 * row_stride + (t + tile8_in) * QK4_128_TILE_BYTES;
                        const b1 = if (has_r1) b0 + row_stride else 0;
                        const sb0 = unpackF16PairRef(readU32Le(w_bytes, b0 + sub * 4));
                        const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, b1 + sub * 4)) else [2]f32{ 0.0, 0.0 };
                        for (0..4) |wi| {
                            const w0_word = readU32Le(w_bytes, b0 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                            const w1_word = if (has_r1) readU32Le(w_bytes, b1 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4) else 0;
                            var w0: [8]f32 = undefined;
                            var w1: [8]f32 = undefined;
                            for (0..8) |ni| {
                                const q0: f32 = @floatFromInt((w0_word >> @intCast(ni * 4)) & 0xF);
                                const q1: f32 = @floatFromInt((w1_word >> @intCast(ni * 4)) & 0xF);
                                w0[ni] = @mulAdd(f32, q0, sb0[0], sb0[1]);
                                w1[ni] = @mulAdd(f32, q1, sb1[0], sb1[1]);
                            }
                            const kw0 = (t << 7) + (lane << 5) + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const x_off = (act_row0_idx + kw0 + lm * dc.i_dim) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                    a0[lm] = @mulAdd(f32, xp[0], w0[pi * 2], a0[lm]);
                                    a1[lm] = @mulAdd(f32, xp[0], w1[pi * 2], a1[lm]);
                                    a0[lm] = @mulAdd(f32, xp[1], w0[pi * 2 + 1], a0[lm]);
                                    a1[lm] = @mulAdd(f32, xp[1], w1[pi * 2 + 1], a1[lm]);
                                }
                            }
                        }
                    }

                    const is_hi = lane >= 16;
                    const active_half = !is_hi or has_r1;
                    const lane_in16 = lane & 15;
                    if (n_tiles_8 < n_tiles_4 and active_half) {
                        const tile4_in = lane_in16 >> 2;
                        const v4_in4 = lane_in16 & 3;
                        const sub = v4_in4 >> 1;
                        const base0 = exp_off + r0 * row_stride + (n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const k0_4 = (n_tiles_8 << 7) + (lane_in16 << 5);
                        for (0..4) |wi| {
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + v4_in4 * 16 + wi * 4);
                            var wd: [8]f32 = undefined;
                            for (0..8) |ni| {
                                const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                wd[ni] = @mulAdd(f32, qv, sb[0], sb[1]);
                            }
                            const kw0 = k0_4 + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const x_off = (act_row0_idx + kw0 + lm * dc.i_dim) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                    if (is_hi) {
                                        a1[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a1[lm]);
                                        a1[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a1[lm]);
                                    } else {
                                        a0[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a0[lm]);
                                        a0[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a0[lm]);
                                    }
                                }
                            }
                        }
                    }
                    if (n_tiles_4 < n_tiles_2 and active_half) {
                        const tile2_in = lane_in16 >> 3;
                        const v2_in2 = lane_in16 & 7;
                        const sub = v2_in2 >> 2;
                        const base0 = exp_off + r0 * row_stride + (n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const k0_2 = (n_tiles_4 << 7) + (lane_in16 << 4);
                        for (0..2) |wi| {
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + v2_in2 * 8 + wi * 4);
                            var wd: [8]f32 = undefined;
                            for (0..8) |ni| {
                                const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                wd[ni] = @mulAdd(f32, qv, sb[0], sb[1]);
                            }
                            const kw0 = k0_2 + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const x_off = (act_row0_idx + kw0 + lm * dc.i_dim) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                    if (is_hi) {
                                        a1[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a1[lm]);
                                        a1[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a1[lm]);
                                    } else {
                                        a0[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a0[lm]);
                                        a0[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a0[lm]);
                                    }
                                }
                            }
                        }
                    }
                    if (n_tiles_2 < n_tiles and active_half) {
                        const sub = lane_in16 >> 3;
                        const base0 = exp_off + r0 * row_stride + n_tiles_2 * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + lane_in16 * 4);
                        var wd: [8]f32 = undefined;
                        for (0..8) |ni| {
                            const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                            wd[ni] = @mulAdd(f32, qv, sb[0], sb[1]);
                        }
                        const kw0 = (n_tiles_2 << 7) + (lane_in16 << 3);
                        for (0..dc.m_count) |lm| {
                            const x_off = (act_row0_idx + kw0 + lm * dc.i_dim) * 2;
                            for (0..4) |pi| {
                                const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                if (is_hi) {
                                    a1[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a1[lm]);
                                    a1[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a1[lm]);
                                } else {
                                    a0[lm] = @mulAdd(f32, xp[0], wd[pi * 2], a0[lm]);
                                    a0[lm] = @mulAdd(f32, xp[1], wd[pi * 2 + 1], a0[lm]);
                                }
                            }
                        }
                    }

                    for (0..dc.m_count) |lm| {
                        sum0[lm] += a0[lm];
                        sum1[lm] += a1[lm];
                    }
                }

                for (0..dc.m_count) |lm| {
                    const byte_off = ((dc.m_start + lm) * dc.h_dim + r0) * 2;
                    if (has_r1 and h_even) {
                        try std.testing.expectEqual(@as(usize, 0), byte_off % 4);
                        std.mem.writeInt(u32, out_bytes[byte_off..][0..4], packF16PairBitsRef(@floatCast(sum0[lm]), @floatCast(sum1[lm])), .little);
                    } else {
                        std.mem.writeInt(u16, out_bytes[byte_off..][0..2], @bitCast(@as(f16, @floatCast(sum0[lm]))), .little);
                        if (has_r1) {
                            std.mem.writeInt(u16, out_bytes[byte_off + 2 ..][0..2], @bitCast(@as(f16, @floatCast(sum1[lm]))), .little);
                        }
                    }
                }
            }
        }

        for (0..dc.m_count) |lm| {
            for (0..dc.h_dim) |r| {
                var ref: f64 = 0.0;
                for (0..dc.i_dim) |k| {
                    const ti = k >> 7;
                    const sub = (k >> 6) & 1;
                    const byte_idx = (k & 127) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const base = exp_off + r * row_stride + ti * QK4_128_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    const a_bits = std.mem.readInt(u16, act_bytes[((dc.m_start + lm) * dc.i_dim + k) * 2 ..][0..2], .little);
                    const av: f64 = @floatCast(@as(f16, @bitCast(a_bits)));
                    ref += av * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const byte_off = ((dc.m_start + lm) * dc.h_dim + r) * 2;
                const got_f32: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, out_bytes[byte_off..][0..2], .little))));
                const exp_f32: f32 = @floatCast(@as(f16, @floatCast(ref)));
                const err = @abs(got_f32 - exp_f32);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 1e-3);

        for (0..dc.m_start * dc.h_dim) |idx| {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[idx * 2 ..][0..2], .little));
        }
        var tail_off = (dc.m_start + dc.m_count) * dc.h_dim * 2;
        while (tail_off < out_bytes.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[tail_off..][0..2], .little));
        }
    }
}
