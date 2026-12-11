//! Part 30 of 34 of kernels_inkling2_prefill.zig: tests.
const MOE_BUCKET_GEMV_TILE_M4 = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M4;
const MOE_DOWN_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_DOWN_GEMV_ROWS_PER_WG;
const MOE_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GEMV_ROWS_PER_WG;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const packF16PairBitsRef = @import("kernels_inkling2_prefill_25.zig").packF16PairBitsRef;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const unpackF16PairRef = @import("kernels_inkling2_prefill_17.zig").unpackF16PairRef;

test "wave 20b DownF16M4 stride-indexed split-half 128-bit t4 and 64-bit t2 parity across n_tiles 1..9" {
    const a = std.testing.allocator;

    // 1. Prove exact 1x element coverage, alignment, and 64-bit stride address identity across n_tiles = 1, 2, 3, 4, 5, 6, 8, 9.
    const act_base_addr: u64 = 0x0000_0007_1234_5000;
    const w_base_addr: u64 = 0x0000_0009_ABCD_0000;
    const test_n_tiles = [_]u32{ 1, 2, 3, 4, 5, 6, 8, 9 };
    for (test_n_tiles) |n_tiles| {
        const i_dim: u32 = n_tiles << 7;
        const n_tiles_8 = n_tiles & 0xFFFF_FFF8;
        const n_tiles_4 = n_tiles & 0xFFFF_FFFC;
        const n_tiles_2 = n_tiles & 0xFFFF_FFFE;
        const row_stride_bytes: u64 = @as(u64, n_tiles) * QK4_128_TILE_BYTES;
        const m_start: u32 = 5;
        const act_row_stride: u64 = @as(u64, i_dim) << 2;
        const act_row0: u64 = act_base_addr + ((@as(u64, m_start) * @as(u64, i_dim)) << 2);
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
                    for (0..MOE_BUCKET_GEMV_TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 2);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 2), x_addr);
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
                const ref_addr = (if (is_hi) w_row1_base else w_row0_base) + @as(u64, n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                try std.testing.expectEqual(ref_addr, tile4_addr);
                try std.testing.expectEqual(@as(u64, 0), (tile4_addr + pay4_off) % 8);
                const k0_4 = (n_tiles_8 << 7) + (lane_in16 << 5);
                for (0..4) |wi| {
                    const kw0 = k0_4 + @as(u32, @intCast(wi * 8));
                    for (0..MOE_BUCKET_GEMV_TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 2);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 2), x_addr);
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
                const ref_addr = (if (is_hi) w_row1_base else w_row0_base) + @as(u64, n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                try std.testing.expectEqual(ref_addr, tile2_addr);
                try std.testing.expectEqual(@as(u64, 0), (tile2_addr + pay2_off) % 8);
                const k0_2 = (n_tiles_4 << 7) + (lane_in16 << 4);
                for (0..2) |wi| {
                    const kw0 = k0_2 + @as(u32, @intCast(wi * 8));
                    for (0..MOE_BUCKET_GEMV_TILE_M4) |lm| {
                        const x_addr = act_row0 + (@as(u64, kw0 + @as(u32, @intCast(lm)) * i_dim) << 2);
                        try std.testing.expectEqual(act_row0 + @as(u64, lm) * act_row_stride + (@as(u64, kw0) << 2), x_addr);
                        try std.testing.expectEqual(@as(u64, 0), x_addr % 16);
                    }
                    for (0..8) |ni| {
                        if (is_hi) cov_r1[kw0 + ni] += 1 else cov_r0[kw0 + ni] += 1;
                    }
                }
            }
            if (n_tiles_2 < n_tiles) {
                const tile1_base0 = w_row0_base + @as(u64, n_tiles_2) * QK4_128_TILE_BYTES;
                const tile1_addr = if (is_hi) tile1_base0 + row_stride_bytes else tile1_base0;
                const ref_addr = (if (is_hi) w_row1_base else w_row0_base) + @as(u64, n_tiles_2) * QK4_128_TILE_BYTES;
                try std.testing.expectEqual(ref_addr, tile1_addr);
                const k0_1 = (n_tiles_2 << 7) + (lane_in16 << 3);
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

    // 2. End-to-end 4-stage (lp_t8 + split-half t4 + t2 + t1) DownF16M4 numeric parity across n_tiles = 1, 2, 3, 4, 5, 6, 8, 9, m_count = 1..4, even & odd h_dim.
    const Case = struct { n_tiles: usize, h_dim: usize, m_start: usize, m_count: usize };
    const cases = [_]Case{
        .{ .n_tiles = 1, .h_dim = 16, .m_start = 0, .m_count = 1 },
        .{ .n_tiles = 2, .h_dim = 17, .m_start = 2, .m_count = 2 },
        .{ .n_tiles = 3, .h_dim = 1, .m_start = 1, .m_count = 3 },
        .{ .n_tiles = 4, .h_dim = 24, .m_start = 3, .m_count = 4 },
        .{ .n_tiles = 5, .h_dim = 25, .m_start = 0, .m_count = 2 },
        .{ .n_tiles = 6, .h_dim = 16, .m_start = 5, .m_count = 4 },
        .{ .n_tiles = 6, .h_dim = 17, .m_start = 2, .m_count = 3 },
        .{ .n_tiles = 8, .h_dim = 24, .m_start = 1, .m_count = 4 },
        .{ .n_tiles = 9, .h_dim = 25, .m_start = 4, .m_count = 1 },
        .{ .n_tiles = 9, .h_dim = 16, .m_start = 3, .m_count = 4 },
    };
    const sentinel_bits: u16 = 0x7C01;

    for (cases) |dc| {
        const i_dim = dc.n_tiles << 7;
        const total_m = dc.m_start + dc.m_count + 2;
        const row_stride = dc.n_tiles * QK4_128_TILE_BYTES;
        const w_bytes = try a.alloc(u8, dc.h_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..dc.h_dim) |r| {
            for (0..dc.n_tiles) |t| {
                const base = r * row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.015 + @as(f32, @floatFromInt((r + t + sub) & 7)) * 0.0025);
                    const bi_h: f16 = @floatCast(-0.11 + @as(f32, @floatFromInt((r * 5 + sub) & 7)) * 0.015);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((r * 7 + t * 5 + bi * 3) & 15);
                    const hi: u8 = @intCast((r * 3 + t * 11 + bi * 7 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }
        const act = try a.alloc(f32, total_m * i_dim);
        defer a.free(act);
        for (0..total_m) |m| {
            for (0..i_dim) |k| {
                act[m * i_dim + k] = @sin(@as(f32, @floatFromInt(m)) * 0.37 + @as(f32, @floatFromInt(k)) * 0.019) * 0.2;
            }
        }
        const out_bytes = try a.alloc(u8, total_m * dc.h_dim * 2 + 16);
        defer a.free(out_bytes);
        var si: usize = 0;
        while (si < out_bytes.len) : (si += 2) {
            std.mem.writeInt(u16, out_bytes[si..][0..2], sentinel_bits, .little);
        }

        const h_even = (dc.h_dim & 1) == 0;
        const n_wg_x = ceilDiv(@intCast(dc.h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
        const n_tiles_8 = dc.n_tiles & ~@as(usize, 7);
        const n_tiles_4 = dc.n_tiles & ~@as(usize, 3);
        const n_tiles_2 = dc.n_tiles & ~@as(usize, 1);
        const act_row0_idx = dc.m_start * i_dim;

        for (0..n_wg_x) |wg_x| {
            for (0..MOE_GEMV_ROWS_PER_WG) |ly| {
                const r0 = ((wg_x << 2) + ly) << 1;
                if (r0 >= dc.h_dim) continue;
                const r1 = r0 + 1;
                const has_r1 = r1 < dc.h_dim;

                var sum0 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                var sum1 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                for (0..32) |lane| {
                    var a0 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                    var a1 = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                    var t: usize = 0;
                    while (t < n_tiles_8) : (t += 8) {
                        const tile8_in = lane >> 2;
                        const v4_in = lane & 3;
                        const sub = v4_in >> 1;
                        const b0 = r0 * row_stride + (t + tile8_in) * QK4_128_TILE_BYTES;
                        const b1 = if (has_r1) b0 + row_stride else 0;
                        const sb0 = unpackF16PairRef(readU32Le(w_bytes, b0 + sub * 4));
                        const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, b1 + sub * 4)) else [2]f32{ 0.0, 0.0 };
                        for (0..4) |wi| {
                            const w0 = readU32Le(w_bytes, b0 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                            const w1 = if (has_r1) readU32Le(w_bytes, b1 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4) else 0;
                            const kw0 = (t << 7) + (lane << 5) + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const row_off = act_row0_idx + (kw0 + lm * i_dim);
                                for (0..8) |ni| {
                                    const xv = act[row_off + ni];
                                    const q0: f32 = @floatFromInt((w0 >> @intCast(ni * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((w1 >> @intCast(ni * 4)) & 0xF);
                                    a0[lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), a0[lm]);
                                    a1[lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), a1[lm]);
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
                        const base0 = r0 * row_stride + (n_tiles_8 + tile4_in) * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const k0_4 = (n_tiles_8 << 7) + (lane_in16 << 5);
                        for (0..4) |wi| {
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + v4_in4 * 16 + wi * 4);
                            const kw0 = k0_4 + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const row_off = act_row0_idx + (kw0 + lm * i_dim);
                                for (0..8) |ni| {
                                    const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                    const prod = @mulAdd(f32, qv, sb[0], sb[1]);
                                    if (is_hi) a1[lm] = @mulAdd(f32, act[row_off + ni], prod, a1[lm]) else a0[lm] = @mulAdd(f32, act[row_off + ni], prod, a0[lm]);
                                }
                            }
                        }
                    }
                    if (n_tiles_4 < n_tiles_2 and active_half) {
                        const tile2_in = lane_in16 >> 3;
                        const v2_in2 = lane_in16 & 7;
                        const sub = v2_in2 >> 2;
                        const base0 = r0 * row_stride + (n_tiles_4 + tile2_in) * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const k0_2 = (n_tiles_4 << 7) + (lane_in16 << 4);
                        for (0..2) |wi| {
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + v2_in2 * 8 + wi * 4);
                            const kw0 = k0_2 + wi * 8;
                            for (0..dc.m_count) |lm| {
                                const row_off = act_row0_idx + (kw0 + lm * i_dim);
                                for (0..8) |ni| {
                                    const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                    const prod = @mulAdd(f32, qv, sb[0], sb[1]);
                                    if (is_hi) a1[lm] = @mulAdd(f32, act[row_off + ni], prod, a1[lm]) else a0[lm] = @mulAdd(f32, act[row_off + ni], prod, a0[lm]);
                                }
                            }
                        }
                    }
                    if (n_tiles_2 < dc.n_tiles and active_half) {
                        const sub = lane_in16 >> 3;
                        const base0 = r0 * row_stride + n_tiles_2 * QK4_128_TILE_BYTES;
                        const b = if (is_hi) base0 + row_stride else base0;
                        const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                        const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + lane_in16 * 4);
                        const kw0 = (n_tiles_2 << 7) + (lane_in16 << 3);
                        for (0..dc.m_count) |lm| {
                            const row_off = act_row0_idx + (kw0 + lm * i_dim);
                            for (0..8) |ni| {
                                const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                const prod = @mulAdd(f32, qv, sb[0], sb[1]);
                                if (is_hi) a1[lm] = @mulAdd(f32, act[row_off + ni], prod, a1[lm]) else a0[lm] = @mulAdd(f32, act[row_off + ni], prod, a0[lm]);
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
                for (0..i_dim) |k| {
                    const ti = k >> 7;
                    const sub = (k >> 6) & 1;
                    const byte_idx = (k & 127) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const base = r * row_stride + ti * QK4_128_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    ref += @as(f64, act[(dc.m_start + lm) * i_dim + k]) * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const byte_off = ((dc.m_start + lm) * dc.h_dim + r) * 2;
                const got_bits = std.mem.readInt(u16, out_bytes[byte_off..][0..2], .little);
                const got_f32: f32 = @floatCast(@as(f16, @bitCast(got_bits)));
                const exp_f32: f32 = @floatCast(@as(f16, @floatCast(ref)));
                try std.testing.expect(@abs(got_f32 - exp_f32) <= 2e-3);
            }
        }
        for (0..dc.m_start * dc.h_dim) |idx| {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[idx * 2 ..][0..2], .little));
        }
        var tail_off = (dc.m_start + dc.m_count) * dc.h_dim * 2;
        while (tail_off < out_bytes.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_bytes[tail_off..][0..2], .little));
        }
    }
}
