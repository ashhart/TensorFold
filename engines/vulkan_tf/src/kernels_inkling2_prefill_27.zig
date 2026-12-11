//! Part 27 of 34 of kernels_inkling2_prefill.zig: dequantQk4WordBitTrickToV4Ref.
const MOE_BUCKET_GEMV_TILE_M4 = @import("kernels_inkling2_prefill_01.zig").MOE_BUCKET_GEMV_TILE_M4;
const MOE_DOWN_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_DOWN_GEMV_ROWS_PER_WG;
const MOE_GEMV_ROWS_PER_WG = @import("kernels_inkling2_prefill_01.zig").MOE_GEMV_ROWS_PER_WG;
const QK4_128_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_HEADER_BYTES;
const QK4_128_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_BYTES;
const QK4_128_TILE_ELEMS = @import("kernels_inkling2_prefill_01.zig").QK4_128_TILE_ELEMS;
const QK4_256_HEADER_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_HEADER_BYTES;
const QK4_256_TILE_BYTES = @import("kernels_inkling2_prefill_01.zig").QK4_256_TILE_BYTES;
const WMMA_K_TILE64 = @import("kernels_inkling2_prefill_01.zig").WMMA_K_TILE64;
const ceilDiv = @import("kernels_inkling2_prefill_01.zig").ceilDiv;
const dequantQk4WordToV4Ref = @import("kernels_inkling2_prefill_25.zig").dequantQk4WordToV4Ref;
const maxBucketTilesTiled = @import("kernels_inkling2_prefill_01.zig").maxBucketTilesTiled;
const packF16PairBitsRef = @import("kernels_inkling2_prefill_25.zig").packF16PairBitsRef;
const readU32Le = @import("kernels_inkling2_prefill_17.zig").readU32Le;
const refSituF32 = @import("kernels_inkling2_prefill_17.zig").refSituF32;
const std = @import("kernels_inkling2_prefill_01.zig").std;
const unpackF16PairRef = @import("kernels_inkling2_prefill_17.zig").unpackF16PairRef;

test "wave 18 M4 bucketed MoE GEMV GuSitu and DownF16M4 parity" {
    const a = std.testing.allocator;

    // 1. Verify MOE_BUCKET_GEMV_TILE_M4 constant and maxBucketTilesTiled bounds.
    try std.testing.expectEqual(@as(u32, 4), MOE_BUCKET_GEMV_TILE_M4);
    try std.testing.expectEqual(@as(u32, 0), maxBucketTilesTiled(0, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 16), maxBucketTilesTiled(2, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 32), maxBucketTilesTiled(4, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 64), maxBucketTilesTiled(8, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 128), maxBucketTilesTiled(16, 8, MOE_BUCKET_GEMV_TILE_M4));
    try std.testing.expectEqual(@as(u32, 192), maxBucketTilesTiled(32, 8, MOE_BUCKET_GEMV_TILE_M4));

    // 2. Verify GuSituM4 across m_count = 1..4 and multi-tile expert (6 tokens -> 4 + 2) with H=1280 (4-tile + 1-tile tail).
    const rows_gu: usize = 6;
    const h_gu: usize = 1280;
    const i_gu: usize = 9;
    const n_tiles_gu = h_gu >> 8;
    const row_stride_gu = n_tiles_gu * QK4_256_TILE_BYTES;
    const w_gu_bytes = try a.alloc(u8, 2 * i_gu * row_stride_gu);
    defer a.free(w_gu_bytes);
    @memset(w_gu_bytes, 0);
    for (0..2 * i_gu) |r| {
        for (0..n_tiles_gu) |t| {
            const base = r * row_stride_gu + t * QK4_256_TILE_BYTES;
            for (0..4) |sub| {
                const sc_h: f16 = @floatCast(0.015 + @as(f32, @floatFromInt((r + t + sub) & 7)) * 0.002);
                const bi_h: f16 = @floatCast(-0.11 + @as(f32, @floatFromInt((r * 3 + sub) & 7)) * 0.015);
                std.mem.writeInt(u32, w_gu_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
            }
            for (0..128) |bi| {
                const lo: u8 = @intCast((r * 7 + t * 5 + bi * 3) & 15);
                const hi: u8 = @intCast((r * 5 + t * 11 + bi * 7 + 1) & 15);
                w_gu_bytes[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
            }
        }
    }
    const x_gu = try a.alloc(f32, rows_gu * h_gu);
    defer a.free(x_gu);
    for (0..rows_gu) |tok| {
        for (0..h_gu) |k| {
            x_gu[tok * h_gu + k] = @sin(@as(f32, @floatFromInt(tok)) * 0.37 + @as(f32, @floatFromInt(k)) * 0.013) * 0.15;
        }
    }
    const bucket_tok = [_]u32{ 5, 2, 0, 4, 1, 3 };
    const tile_meta = [_][3]u32{
        .{ 0, 0, 4 },
        .{ 0, 4, 2 },
    };
    const act_out = try a.alloc(f32, rows_gu * i_gu);
    defer a.free(act_out);
    @memset(act_out, -999.0);

    for (tile_meta) |tm| {
        const m_start: usize = tm[1];
        const m_count: usize = @min(tm[2], MOE_BUCKET_GEMV_TILE_M4);
        for (0..i_gu) |r| {
            var acc_g = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
            var acc_u = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
            for (0..32) |lane| {
                var lg = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                var lu = std.mem.zeroes([MOE_BUCKET_GEMV_TILE_M4]f32);
                const n_tiles_4 = n_tiles_gu & ~@as(usize, 3);
                var t: usize = 0;
                while (t < n_tiles_4) : (t += 4) {
                    const tile_in_4 = lane >> 3;
                    const v4_in_tile = lane & 7;
                    const sub = v4_in_tile >> 1;
                    const g_base = r * row_stride_gu + (t + tile_in_4) * QK4_256_TILE_BYTES;
                    const u_base = (i_gu + r) * row_stride_gu + (t + tile_in_4) * QK4_256_TILE_BYTES;
                    const g_sb = unpackF16PairRef(readU32Le(w_gu_bytes, g_base + sub * 4));
                    const u_sb = unpackF16PairRef(readU32Le(w_gu_bytes, u_base + sub * 4));
                    for (0..4) |wi| {
                        const gw = readU32Le(w_gu_bytes, g_base + QK4_256_HEADER_BYTES + v4_in_tile * 16 + wi * 4);
                        const uw = readU32Le(w_gu_bytes, u_base + QK4_256_HEADER_BYTES + v4_in_tile * 16 + wi * 4);
                        const kw0 = (t << 8) + (lane << 5) + wi * 8;
                        for (0..m_count) |lm| {
                            const tok: usize = bucket_tok[m_start + lm];
                            for (0..8) |ni| {
                                const xv = x_gu[tok * h_gu + kw0 + ni];
                                const gq: f32 = @floatFromInt((gw >> @intCast(ni * 4)) & 0xF);
                                const uq: f32 = @floatFromInt((uw >> @intCast(ni * 4)) & 0xF);
                                lg[lm] = @mulAdd(f32, xv, @mulAdd(f32, gq, g_sb[0], g_sb[1]), lg[lm]);
                                lu[lm] = @mulAdd(f32, xv, @mulAdd(f32, uq, u_sb[0], u_sb[1]), lu[lm]);
                            }
                        }
                    }
                }
                while (t < n_tiles_gu) : (t += 1) {
                    const sub = lane >> 3;
                    const g_base = r * row_stride_gu + t * QK4_256_TILE_BYTES;
                    const u_base = (i_gu + r) * row_stride_gu + t * QK4_256_TILE_BYTES;
                    const g_sb = unpackF16PairRef(readU32Le(w_gu_bytes, g_base + sub * 4));
                    const u_sb = unpackF16PairRef(readU32Le(w_gu_bytes, u_base + sub * 4));
                    const gw = readU32Le(w_gu_bytes, g_base + QK4_256_HEADER_BYTES + lane * 4);
                    const uw = readU32Le(w_gu_bytes, u_base + QK4_256_HEADER_BYTES + lane * 4);
                    const kw0 = (t << 8) + (lane << 3);
                    for (0..m_count) |lm| {
                        const tok: usize = bucket_tok[m_start + lm];
                        for (0..8) |ni| {
                            const xv = x_gu[tok * h_gu + kw0 + ni];
                            const gq: f32 = @floatFromInt((gw >> @intCast(ni * 4)) & 0xF);
                            const uq: f32 = @floatFromInt((uw >> @intCast(ni * 4)) & 0xF);
                            lg[lm] = @mulAdd(f32, xv, @mulAdd(f32, gq, g_sb[0], g_sb[1]), lg[lm]);
                            lu[lm] = @mulAdd(f32, xv, @mulAdd(f32, uq, u_sb[0], u_sb[1]), lu[lm]);
                        }
                    }
                }
                for (0..m_count) |lm| {
                    acc_g[lm] += lg[lm];
                    acc_u[lm] += lu[lm];
                }
            }
            for (0..m_count) |lm| {
                act_out[(m_start + lm) * i_gu + r] = refSituF32(acc_g[lm], acc_u[lm]);
            }
        }
    }
    for (0..rows_gu) |p| {
        const tok: usize = bucket_tok[p];
        for (0..i_gu) |r| {
            var gd: f64 = 0.0;
            var ud: f64 = 0.0;
            for (0..h_gu) |k| {
                const ti = k >> 8;
                const sub = (k >> 6) & 3;
                const byte_idx = (k & 255) >> 1;
                const shift: u3 = @intCast((k & 1) * 4);
                const gb = r * row_stride_gu + ti * QK4_256_TILE_BYTES;
                const ub = (i_gu + r) * row_stride_gu + ti * QK4_256_TILE_BYTES;
                const gsb = unpackF16PairRef(readU32Le(w_gu_bytes, gb + sub * 4));
                const usb = unpackF16PairRef(readU32Le(w_gu_bytes, ub + sub * 4));
                const gq: f64 = @floatFromInt((w_gu_bytes[gb + QK4_256_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                const uq: f64 = @floatFromInt((w_gu_bytes[ub + QK4_256_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                const xv: f64 = x_gu[tok * h_gu + k];
                gd += xv * (gq * @as(f64, gsb[0]) + @as(f64, gsb[1]));
                ud += xv * (uq * @as(f64, usb[0]) + @as(f64, usb[1]));
            }
            const ref_val = refSituF32(@floatCast(gd), @floatCast(ud));
            try std.testing.expect(@abs(act_out[p * i_gu + r] - ref_val) < 1e-4);
        }
    }

    // 3. Verify DownF16M4 + unbucket_combine_f16 across even and odd h_dim, m_count = 1..4, and I = 1152 / 1280.
    const DownCase = struct { i_dim: usize, h_dim: usize, m_count: usize };
    const down_cases = [_]DownCase{
        .{ .i_dim = 1152, .h_dim = 16, .m_count = 1 },
        .{ .i_dim = 1152, .h_dim = 24, .m_count = 4 },
        .{ .i_dim = 1152, .h_dim = 1, .m_count = 3 },
        .{ .i_dim = 1152, .h_dim = 17, .m_count = 2 },
        .{ .i_dim = 1280, .h_dim = 25, .m_count = 4 },
    };
    const sentinel_bits: u16 = 0x7C01;

    for (down_cases) |dc| {
        const n_tiles = dc.i_dim >> 7;
        const row_stride = n_tiles * QK4_128_TILE_BYTES;
        const w_bytes = try a.alloc(u8, dc.h_dim * row_stride);
        defer a.free(w_bytes);
        @memset(w_bytes, 0);
        for (0..dc.h_dim) |r| {
            for (0..n_tiles) |t| {
                const base = r * row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.02 + @as(f32, @floatFromInt((r + t + sub) & 7)) * 0.003);
                    const bi_h: f16 = @floatCast(-0.14 + @as(f32, @floatFromInt((r * 5 + sub) & 7)) * 0.02);
                    std.mem.writeInt(u32, w_bytes[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((r * 3 + t * 7 + bi * 5) & 15);
                    const hi: u8 = @intCast((r * 11 + t * 3 + bi * 9 + 1) & 15);
                    w_bytes[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const act = try a.alloc(f32, dc.m_count * dc.i_dim);
        defer a.free(act);
        for (0..dc.m_count) |lm| {
            for (0..dc.i_dim) |k| {
                act[lm * dc.i_dim + k] = @cos(@as(f32, @floatFromInt(lm)) * 0.41 + @as(f32, @floatFromInt(k)) * 0.017) * 0.2;
            }
        }

        const out_f16_bytes = try a.alloc(u8, dc.m_count * dc.h_dim * 2 + 16);
        defer a.free(out_f16_bytes);
        var si: usize = 0;
        while (si < out_f16_bytes.len) : (si += 2) {
            std.mem.writeInt(u16, out_f16_bytes[si..][0..2], sentinel_bits, .little);
        }

        const h_even = (dc.h_dim & 1) == 0;
        const n_wg_x = ceilDiv(@intCast(dc.h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
        const n_tiles_8 = n_tiles & ~@as(usize, 7);
        const n_tiles_2 = n_tiles & ~@as(usize, 1);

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
                        const sb0 = unpackF16PairRef(readU32Le(w_bytes, b0 + sub * 4));
                        const b1 = if (has_r1) r1 * row_stride + (t + tile8_in) * QK4_128_TILE_BYTES else 0;
                        const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, b1 + sub * 4)) else [2]f32{ 0.0, 0.0 };
                        for (0..4) |wi| {
                            const w0 = readU32Le(w_bytes, b0 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                            const w1 = if (has_r1) readU32Le(w_bytes, b1 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4) else 0;
                            const kw0 = (t << 7) + (lane << 5) + wi * 8;
                            for (0..dc.m_count) |lm| {
                                for (0..8) |ni| {
                                    const xv = act[lm * dc.i_dim + kw0 + ni];
                                    const q0: f32 = @floatFromInt((w0 >> @intCast(ni * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((w1 >> @intCast(ni * 4)) & 0xF);
                                    a0[lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), a0[lm]);
                                    a1[lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), a1[lm]);
                                }
                            }
                        }
                    }
                    while (t < n_tiles_2) : (t += 2) {
                        const tile2_in = lane >> 4;
                        const w2_in = lane & 15;
                        const sub = w2_in >> 3;
                        const b0 = r0 * row_stride + (t + tile2_in) * QK4_128_TILE_BYTES;
                        const sb0 = unpackF16PairRef(readU32Le(w_bytes, b0 + sub * 4));
                        const w0 = readU32Le(w_bytes, b0 + QK4_128_HEADER_BYTES + w2_in * 4);
                        const b1 = if (has_r1) r1 * row_stride + (t + tile2_in) * QK4_128_TILE_BYTES else 0;
                        const sb1 = if (has_r1) unpackF16PairRef(readU32Le(w_bytes, b1 + sub * 4)) else [2]f32{ 0.0, 0.0 };
                        const w1 = if (has_r1) readU32Le(w_bytes, b1 + QK4_128_HEADER_BYTES + w2_in * 4) else 0;
                        const kw0 = (t << 7) + (lane << 3);
                        for (0..dc.m_count) |lm| {
                            for (0..8) |ni| {
                                const xv = act[lm * dc.i_dim + kw0 + ni];
                                const q0: f32 = @floatFromInt((w0 >> @intCast(ni * 4)) & 0xF);
                                const q1: f32 = @floatFromInt((w1 >> @intCast(ni * 4)) & 0xF);
                                a0[lm] = @mulAdd(f32, xv, @mulAdd(f32, q0, sb0[0], sb0[1]), a0[lm]);
                                a1[lm] = @mulAdd(f32, xv, @mulAdd(f32, q1, sb1[0], sb1[1]), a1[lm]);
                            }
                        }
                    }
                    if (t < n_tiles) {
                        const is_hi = lane >= 16;
                        if (!is_hi or has_r1) {
                            const l16 = lane & 15;
                            const sub = l16 >> 3;
                            const rr = if (is_hi) r1 else r0;
                            const b = rr * row_stride + t * QK4_128_TILE_BYTES;
                            const sb = unpackF16PairRef(readU32Le(w_bytes, b + sub * 4));
                            const ww = readU32Le(w_bytes, b + QK4_128_HEADER_BYTES + l16 * 4);
                            const kw0 = (t << 7) + (l16 << 3);
                            for (0..dc.m_count) |lm| {
                                for (0..8) |ni| {
                                    const xv = act[lm * dc.i_dim + kw0 + ni];
                                    const qv: f32 = @floatFromInt((ww >> @intCast(ni * 4)) & 0xF);
                                    const prod = @mulAdd(f32, qv, sb[0], sb[1]);
                                    if (is_hi) {
                                        a1[lm] = @mulAdd(f32, xv, prod, a1[lm]);
                                    } else {
                                        a0[lm] = @mulAdd(f32, xv, prod, a0[lm]);
                                    }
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
                    const byte_off = (lm * dc.h_dim + r0) * 2;
                    if (has_r1 and h_even) {
                        try std.testing.expectEqual(@as(usize, 0), byte_off % 4);
                        const packed_u32 = packF16PairBitsRef(@floatCast(sum0[lm]), @floatCast(sum1[lm]));
                        std.mem.writeInt(u32, out_f16_bytes[byte_off..][0..4], packed_u32, .little);
                    } else {
                        std.mem.writeInt(u16, out_f16_bytes[byte_off..][0..2], @bitCast(@as(f16, @floatCast(sum0[lm]))), .little);
                        if (has_r1) {
                            std.mem.writeInt(u16, out_f16_bytes[byte_off + 2 ..][0..2], @bitCast(@as(f16, @floatCast(sum1[lm]))), .little);
                        }
                    }
                }
            }
        }

        // Verify exact FP16 rounding parity against FP64 reference and unbucket_combine_f16 v2u32/scalar reads.
        for (0..dc.m_count) |lm| {
            for (0..dc.h_dim) |r| {
                var ref: f64 = 0.0;
                for (0..dc.i_dim) |k| {
                    const ti = k >> 7;
                    const sub = (k >> 6) & 1;
                    const byte_idx = (k & 127) >> 1;
                    const shift: u3 = @intCast((k & 1) * 4);
                    const base = r * row_stride + ti * QK4_128_TILE_BYTES;
                    const sb = unpackF16PairRef(readU32Le(w_bytes, base + sub * 4));
                    const q: f64 = @floatFromInt((w_bytes[base + QK4_128_HEADER_BYTES + byte_idx] >> shift) & 0xF);
                    ref += @as(f64, act[lm * dc.i_dim + k]) * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                }
                const byte_off = (lm * dc.h_dim + r) * 2;
                const got_bits = std.mem.readInt(u16, out_f16_bytes[byte_off..][0..2], .little);
                const got_f32: f32 = @floatCast(@as(f16, @bitCast(got_bits)));
                const exp_h: f16 = @floatCast(ref);
                const exp_f32: f32 = @floatCast(exp_h);
                try std.testing.expect(@abs(got_f32 - exp_f32) <= 2e-3);
            }
        }
        var tail_off = dc.m_count * dc.h_dim * 2;
        while (tail_off < out_f16_bytes.len) : (tail_off += 2) {
            try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, out_f16_bytes[tail_off..][0..2], .little));
        }
    }
}

pub fn dequantQk4WordBitTrickToV4Ref(word: u32, hdr: u32) [4]u32 {
    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
    const c_bias_bits: u32 = 0x6400_6400;
    const c_neg1024_bits: u32 = 0xE400_E400;
    const neg1024_lo: f16 = @bitCast(@as(u16, @truncate(c_neg1024_bits)));
    const neg1024_hi: f16 = @bitCast(@as(u16, @truncate(c_neg1024_bits >> 16)));
    var out: [4]u32 = undefined;
    inline for (0..4) |pi| {
        const lo: u32 = switch (pi) {
            0 => word & 0x0000_000F,
            1 => (word >> 8) & 0x0000_000F,
            2 => (word >> 16) & 0x0000_000F,
            3 => (word >> 24) & 0x0000_000F,
            else => unreachable,
        };
        const hi: u32 = switch (pi) {
            0 => (word << 12) & 0x000F_0000,
            1 => (word << 4) & 0x000F_0000,
            2 => (word >> 4) & 0x000F_0000,
            3 => (word >> 12) & 0x000F_0000,
            else => unreachable,
        };
        const bits = (lo | hi) | c_bias_bits;
        const b_lo: f16 = @bitCast(@as(u16, @truncate(bits)));
        const b_hi: f16 = @bitCast(@as(u16, @truncate(bits >> 16)));
        const q0: f16 = b_lo + neg1024_lo;
        const q1: f16 = b_hi + neg1024_hi;
        const r0: f16 = @mulAdd(f16, q0, sc_h, bi_h);
        const r1: f16 = @mulAdd(f16, q1, sc_h, bi_h);
        out[pi] = packF16PairBitsRef(r0, r1);
    }
    return out;
}

test "wave 19 IEEE-754 packed v2f16 bit-trick QK4 dequant and 128-bit align-8 B-load parity" {
    // 1. Verify exact IEEE-754 FP16 encodings for +1024.0 (0x6400) and -1024.0 (0xE400).
    try std.testing.expectEqual(@as(u16, 0x6400), @as(u16, @bitCast(@as(f16, 1024.0))));
    try std.testing.expectEqual(@as(u16, 0xE400), @as(u16, @bitCast(@as(f16, -1024.0))));

    // 2. Exhaustively prove bit-exact equality across all 16x16 nibble pairs in all 4 pair slots with decoy nibbles and diverse (sc, bi).
    const test_hdrs = [_][2]f16{
        .{ 0.0625, -0.5 },
        .{ -0.125, 0.75 },
        .{ 0.0, 0.0 },
        .{ 0.03125, -0.25 },
        .{ @bitCast(@as(u16, 0x0001)), @bitCast(@as(u16, 0x8000)) },
        .{ 12.5, -99.25 },
        .{ -0.0009765625, 0.0078125 },
    };
    const decoy_word: u32 = 0xD3B7_95E2;
    for (test_hdrs) |hb| {
        const hdr = packF16PairBitsRef(hb[0], hb[1]);
        for (0..4) |pi| {
            const pair_shift: u5 = @intCast(pi * 8);
            const pair_mask: u32 = @as(u32, 0xFF) << pair_shift;
            for (0..16) |q0| {
                for (0..16) |q1| {
                    const pair_byte: u32 = @intCast(q0 | (q1 << 4));
                    const word = (decoy_word & ~pair_mask) | (pair_byte << pair_shift);
                    const got = dequantQk4WordBitTrickToV4Ref(word, hdr);
                    const exp = dequantQk4WordToV4Ref(word, hdr);
                    try std.testing.expectEqual(exp, got);
                }
            }
        }
    }

    // 3. Verify 128-bit align-8 B-load addresses and packed words match dual v2u32 loads across K=70, 192, 1152.
    const a = std.testing.allocator;
    const ks = [_]usize{ 70, 192, 1152 };
    for (ks) |k_dim| {
        const n_tiles_k = (k_dim + QK4_128_TILE_ELEMS - 1) >> 7;
        const row_stride = n_tiles_k * QK4_128_TILE_BYTES;
        try std.testing.expectEqual(@as(usize, 0), row_stride % 8);
        const w_bytes = try a.alloc(u8, 4 * row_stride);
        defer a.free(w_bytes);
        for (0..w_bytes.len) |bi| w_bytes[bi] = @truncate((bi * 37 + 13) ^ (bi >> 3));
        const hdr = packF16PairBitsRef(0.03125, -0.25);
        for (0..4) |row| {
            var kt: usize = 0;
            while (kt < k_dim) : (kt += WMMA_K_TILE64) {
                const t_col = kt >> 7;
                const sub = (kt >> 6) & 1;
                for (0..2) |b_part| {
                    const addr = row * row_stride + t_col * QK4_128_TILE_BYTES + QK4_128_HEADER_BYTES + (sub << 5) + (b_part << 4);
                    try std.testing.expectEqual(@as(usize, 0), addr % 8);
                    const v4_w = [4]u32{
                        readU32Le(w_bytes, addr + 0),
                        readU32Le(w_bytes, addr + 4),
                        readU32Le(w_bytes, addr + 8),
                        readU32Le(w_bytes, addr + 12),
                    };
                    const v2_0 = [2]u32{ readU32Le(w_bytes, addr + 0), readU32Le(w_bytes, addr + 4) };
                    const v2_1 = [2]u32{ readU32Le(w_bytes, addr + 8), readU32Le(w_bytes, addr + 12) };
                    try std.testing.expectEqual(dequantQk4WordToV4Ref(v2_0[0], hdr), dequantQk4WordBitTrickToV4Ref(v4_w[0], hdr));
                    try std.testing.expectEqual(dequantQk4WordToV4Ref(v2_0[1], hdr), dequantQk4WordBitTrickToV4Ref(v4_w[1], hdr));
                    try std.testing.expectEqual(dequantQk4WordToV4Ref(v2_1[0], hdr), dequantQk4WordBitTrickToV4Ref(v4_w[2], hdr));
                    try std.testing.expectEqual(dequantQk4WordToV4Ref(v2_1[1], hdr), dequantQk4WordBitTrickToV4Ref(v4_w[3], hdr));
                }
            }
        }
    }
}
