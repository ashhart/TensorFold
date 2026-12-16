// Chained M4 parity and wave 26 nontemporal tests for kernels_inkling2_m4.
const std = @import("std");
const spv = @import("spv.zig");
const owner = @import("kernels_inkling2_m4.zig");
const refs = @import("kernels_inkling2_m4_gu_test.zig");
const validate_mod = @import("kernels_inkling2_m4_validate_test.zig");
const TILE_M4 = owner.TILE_M4;
const GU_ROWS_PER_WG = owner.GU_ROWS_PER_WG;
const DOWN_ROWS_PER_WG = owner.DOWN_ROWS_PER_WG;
const QK4_256_TILE_ELEMS = owner.QK4_256_TILE_ELEMS;
const QK4_256_TILE_BYTES = owner.QK4_256_TILE_BYTES;
const QK4_256_HEADER_BYTES = owner.QK4_256_HEADER_BYTES;
const QK4_128_TILE_ELEMS = owner.QK4_128_TILE_ELEMS;
const QK4_128_TILE_BYTES = owner.QK4_128_TILE_BYTES;
const QK4_128_HEADER_BYTES = owner.QK4_128_HEADER_BYTES;
const buildInk2MoeBucketGemvGuSituF16M4 = owner.buildInk2MoeBucketGemvGuSituF16M4;
const buildInk2MoeBucketGemvGuSituF16M4Nt = owner.buildInk2MoeBucketGemvGuSituF16M4Nt;
const buildInk2MoeBucketGemvDownF16InM4 = owner.buildInk2MoeBucketGemvDownF16InM4;
const buildInk2MoeBucketGemvDownF16InM4Nt = owner.buildInk2MoeBucketGemvDownF16InM4Nt;
const packF16PairBitsRef = refs.packF16PairBitsRef;
const unpackF16PairRef = refs.unpackF16PairRef;
const readU32Le = refs.readU32Le;
const refSituF32 = refs.refSituF32;
const refSituF64 = refs.refSituF64;
const validateDeepModule = validate_mod.validateDeepModule;

test "wave 21 chained GuSituF16M4 to DownF16InM4 end-to-end parity and tile edge cases" {
    const a = std.testing.allocator;
    const sentinel_bits: u16 = 0x7C01;

    const Shape = struct { h_dim: usize, i_dim: usize };
    const shapes = [_]Shape{
        .{ .h_dim = 256, .i_dim = 128 },
        .{ .h_dim = 2304, .i_dim = 1152 },
    };

    for (shapes) |sh| {
        const gu_tiles = sh.h_dim >> 8;
        const gu_tiles_4 = gu_tiles & ~@as(usize, 3);
        const gu_row_stride = gu_tiles * QK4_256_TILE_BYTES;
        const dn_tiles = sh.i_dim >> 7;
        const dn_tiles_8 = dn_tiles & ~@as(usize, 7);
        const dn_tiles_4 = dn_tiles & ~@as(usize, 3);
        const dn_tiles_2 = dn_tiles & ~@as(usize, 1);
        const dn_row_stride = dn_tiles * QK4_128_TILE_BYTES;

        const w_gu = try a.alloc(u8, 2 * sh.i_dim * gu_row_stride);
        defer a.free(w_gu);
        for (0..2 * sh.i_dim) |r| {
            for (0..gu_tiles) |t| {
                const base = r * gu_row_stride + t * QK4_256_TILE_BYTES;
                for (0..4) |sub| {
                    const sc_h: f16 = @floatCast(0.006 + @as(f32, @floatFromInt((r + t * 3 + sub) & 7)) * 0.001);
                    const bi_h: f16 = @floatCast(-0.045 + @as(f32, @floatFromInt((r * 3 + sub) & 7)) * 0.008);
                    std.mem.writeInt(u32, w_gu[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..128) |bi| {
                    const lo: u8 = @intCast((r * 5 + t * 3 + bi * 7) & 15);
                    const hi: u8 = @intCast((r * 11 + t * 5 + bi * 3 + 2) & 15);
                    w_gu[base + QK4_256_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const w_dn = try a.alloc(u8, sh.h_dim * dn_row_stride);
        defer a.free(w_dn);
        for (0..sh.h_dim) |r| {
            for (0..dn_tiles) |t| {
                const base = r * dn_row_stride + t * QK4_128_TILE_BYTES;
                for (0..2) |sub| {
                    const sc_h: f16 = @floatCast(0.008 + @as(f32, @floatFromInt((r * 3 + t + sub) & 7)) * 0.0015);
                    const bi_h: f16 = @floatCast(-0.055 + @as(f32, @floatFromInt((r * 7 + sub) & 7)) * 0.009);
                    std.mem.writeInt(u32, w_dn[base + sub * 4 ..][0..4], packF16PairBitsRef(sc_h, bi_h), .little);
                }
                for (0..64) |bi| {
                    const lo: u8 = @intCast((r * 3 + t * 7 + bi * 5) & 15);
                    const hi: u8 = @intCast((r * 9 + t * 11 + bi * 3 + 1) & 15);
                    w_dn[base + QK4_128_HEADER_BYTES + bi] = lo | (hi << 4);
                }
            }
        }

        const n_rows_in: usize = 6;
        const x_bytes = try a.alloc(u8, n_rows_in * sh.h_dim * 2);
        defer a.free(x_bytes);
        for (0..n_rows_in) |row| {
            for (0..sh.h_dim) |k| {
                const xv_h: f16 = @floatCast(@cos(@as(f32, @floatFromInt(row)) * 0.51 + @as(f32, @floatFromInt(k)) * 0.013) * 0.08);
                std.mem.writeInt(u16, x_bytes[(row * sh.h_dim + k) * 2 ..][0..2], @bitCast(xv_h), .little);
            }
        }

        const raw_m_counts = [_]usize{ 0, 1, 2, 3, 4, 7 };
        for (raw_m_counts) |raw_mc| {
            const m_count = @min(raw_mc, TILE_M4);
            const m_start: usize = 1;
            const total_m: usize = m_start + TILE_M4 + 3;
            const bucket_tok = try a.alloc(u32, total_m);
            defer a.free(bucket_tok);
            for (0..total_m) |m| bucket_tok[m] = @intCast((m * 3 + 2) % n_rows_in);

            const act_bytes = try a.alloc(u8, total_m * sh.i_dim * 2);
            defer a.free(act_bytes);
            const down_bytes = try a.alloc(u8, total_m * sh.h_dim * 2);
            defer a.free(down_bytes);
            var si: usize = 0;
            while (si < act_bytes.len) : (si += 2) std.mem.writeInt(u16, act_bytes[si..][0..2], sentinel_bits, .little);
            si = 0;
            while (si < down_bytes.len) : (si += 2) std.mem.writeInt(u16, down_bytes[si..][0..2], sentinel_bits, .little);

            // Stage 1: GuSituF16M4 (skip tile_id >= total_tiles = 1, clamp raw_mc to TILE_M4).
            for (0..2) |tile_id| {
                if (tile_id >= 1) continue;
                for (0..sh.i_dim) |r| {
                    var sum_g = std.mem.zeroes([TILE_M4]f32);
                    var sum_u = std.mem.zeroes([TILE_M4]f32);
                    for (0..32) |lane| {
                        var ag = std.mem.zeroes([TILE_M4]f32);
                        var au = std.mem.zeroes([TILE_M4]f32);
                        var t: usize = 0;
                        while (t < gu_tiles_4) : (t += 4) {
                            const tile_in_4 = lane >> 3;
                            const v4_in = lane & 7;
                            const sub = v4_in >> 1;
                            const toff = (t + tile_in_4) * QK4_256_TILE_BYTES;
                            const g_sb = unpackF16PairRef(readU32Le(w_gu, r * gu_row_stride + toff + sub * 4));
                            const u_sb = unpackF16PairRef(readU32Le(w_gu, (sh.i_dim + r) * gu_row_stride + toff + sub * 4));
                            for (0..4) |wi| {
                                const gw_w = readU32Le(w_gu, r * gu_row_stride + toff + QK4_256_HEADER_BYTES + v4_in * 16 + wi * 4);
                                const uw_w = readU32Le(w_gu, (sh.i_dim + r) * gu_row_stride + toff + QK4_256_HEADER_BYTES + v4_in * 16 + wi * 4);
                                const kw0 = (t << 8) + (lane << 5) + wi * 8;
                                for (0..m_count) |lm| {
                                    const x_off = (bucket_tok[m_start + lm] * sh.h_dim + kw0) * 2;
                                    for (0..4) |pi| {
                                        const xp = unpackF16PairRef(readU32Le(x_bytes, x_off + pi * 4));
                                        const qg0: f32 = @floatFromInt((gw_w >> @intCast((pi * 2) * 4)) & 0xF);
                                        const qg1: f32 = @floatFromInt((gw_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                        const qu0: f32 = @floatFromInt((uw_w >> @intCast((pi * 2) * 4)) & 0xF);
                                        const qu1: f32 = @floatFromInt((uw_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                        ag[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, qg0, g_sb[0], g_sb[1]), ag[lm]);
                                        au[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, qu0, u_sb[0], u_sb[1]), au[lm]);
                                        ag[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, qg1, g_sb[0], g_sb[1]), ag[lm]);
                                        au[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, qu1, u_sb[0], u_sb[1]), au[lm]);
                                    }
                                }
                            }
                        }
                        while (t < gu_tiles) : (t += 1) {
                            const sub = lane >> 3;
                            const toff = t * QK4_256_TILE_BYTES;
                            const g_sb = unpackF16PairRef(readU32Le(w_gu, r * gu_row_stride + toff + sub * 4));
                            const u_sb = unpackF16PairRef(readU32Le(w_gu, (sh.i_dim + r) * gu_row_stride + toff + sub * 4));
                            const gw_w = readU32Le(w_gu, r * gu_row_stride + toff + QK4_256_HEADER_BYTES + lane * 4);
                            const uw_w = readU32Le(w_gu, (sh.i_dim + r) * gu_row_stride + toff + QK4_256_HEADER_BYTES + lane * 4);
                            const kw0 = (t << 8) + (lane << 3);
                            for (0..m_count) |lm| {
                                const x_off = (bucket_tok[m_start + lm] * sh.h_dim + kw0) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(x_bytes, x_off + pi * 4));
                                    const qg0: f32 = @floatFromInt((gw_w >> @intCast((pi * 2) * 4)) & 0xF);
                                    const qg1: f32 = @floatFromInt((gw_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                    const qu0: f32 = @floatFromInt((uw_w >> @intCast((pi * 2) * 4)) & 0xF);
                                    const qu1: f32 = @floatFromInt((uw_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                    ag[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, qg0, g_sb[0], g_sb[1]), ag[lm]);
                                    au[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, qu0, u_sb[0], u_sb[1]), au[lm]);
                                    ag[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, qg1, g_sb[0], g_sb[1]), ag[lm]);
                                    au[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, qu1, u_sb[0], u_sb[1]), au[lm]);
                                }
                            }
                        }
                        for (0..m_count) |lm| {
                            sum_g[lm] += ag[lm];
                            sum_u[lm] += au[lm];
                        }
                    }
                    for (0..m_count) |lm| {
                        const out_h: f16 = @floatCast(refSituF32(sum_g[lm], sum_u[lm]));
                        std.mem.writeInt(u16, act_bytes[((m_start + lm) * sh.i_dim + r) * 2 ..][0..2], @bitCast(out_h), .little);
                    }
                }
            }

            // Stage 2: DownF16InM4 consuming act_bytes directly with zero conversion.
            for (0..2) |tile_id| {
                if (tile_id >= 1) continue;
                var r0: usize = 0;
                while (r0 < sh.h_dim) : (r0 += 2) {
                    var sum0 = std.mem.zeroes([TILE_M4]f32);
                    var sum1 = std.mem.zeroes([TILE_M4]f32);
                    for (0..32) |lane| {
                        var a0 = std.mem.zeroes([TILE_M4]f32);
                        var a1 = std.mem.zeroes([TILE_M4]f32);
                        var t: usize = 0;
                        while (t < dn_tiles_8) : (t += 8) {
                            const tile8_in = lane >> 2;
                            const v4_in = lane & 3;
                            const sub = v4_in >> 1;
                            const b0 = r0 * dn_row_stride + (t + tile8_in) * QK4_128_TILE_BYTES;
                            const b1 = b0 + dn_row_stride;
                            const sb0 = unpackF16PairRef(readU32Le(w_dn, b0 + sub * 4));
                            const sb1 = unpackF16PairRef(readU32Le(w_dn, b1 + sub * 4));
                            for (0..4) |wi| {
                                const w0_w = readU32Le(w_dn, b0 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                                const w1_w = readU32Le(w_dn, b1 + QK4_128_HEADER_BYTES + v4_in * 16 + wi * 4);
                                const kw0 = (t << 7) + (lane << 5) + wi * 8;
                                for (0..m_count) |lm| {
                                    const x_off = ((m_start + lm) * sh.i_dim + kw0) * 2;
                                    for (0..4) |pi| {
                                        const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                        const q00: f32 = @floatFromInt((w0_w >> @intCast((pi * 2) * 4)) & 0xF);
                                        const q01: f32 = @floatFromInt((w0_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                        const q10: f32 = @floatFromInt((w1_w >> @intCast((pi * 2) * 4)) & 0xF);
                                        const q11: f32 = @floatFromInt((w1_w >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                        a0[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, q00, sb0[0], sb0[1]), a0[lm]);
                                        a1[lm] = @mulAdd(f32, xp[0], @mulAdd(f32, q10, sb1[0], sb1[1]), a1[lm]);
                                        a0[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, q01, sb0[0], sb0[1]), a0[lm]);
                                        a1[lm] = @mulAdd(f32, xp[1], @mulAdd(f32, q11, sb1[0], sb1[1]), a1[lm]);
                                    }
                                }
                            }
                        }
                        const is_hi = lane >= 16;
                        const l16 = lane & 15;
                        if (dn_tiles_8 == dn_tiles_4 and dn_tiles_4 == dn_tiles_2 and dn_tiles_2 < dn_tiles) {
                            const sub = l16 >> 3;
                            const b = (if (is_hi) r0 + 1 else r0) * dn_row_stride + dn_tiles_2 * QK4_128_TILE_BYTES;
                            const sb = unpackF16PairRef(readU32Le(w_dn, b + sub * 4));
                            const ww = readU32Le(w_dn, b + QK4_128_HEADER_BYTES + l16 * 4);
                            const kw0 = (dn_tiles_2 << 7) + (l16 << 3);
                            for (0..m_count) |lm| {
                                const x_off = ((m_start + lm) * sh.i_dim + kw0) * 2;
                                for (0..4) |pi| {
                                    const xp = unpackF16PairRef(readU32Le(act_bytes, x_off + pi * 4));
                                    const q0: f32 = @floatFromInt((ww >> @intCast((pi * 2) * 4)) & 0xF);
                                    const q1: f32 = @floatFromInt((ww >> @intCast((pi * 2 + 1) * 4)) & 0xF);
                                    const w0v = @mulAdd(f32, q0, sb[0], sb[1]);
                                    const w1v = @mulAdd(f32, q1, sb[0], sb[1]);
                                    if (is_hi) {
                                        a1[lm] = @mulAdd(f32, xp[0], w0v, a1[lm]);
                                        a1[lm] = @mulAdd(f32, xp[1], w1v, a1[lm]);
                                    } else {
                                        a0[lm] = @mulAdd(f32, xp[0], w0v, a0[lm]);
                                        a0[lm] = @mulAdd(f32, xp[1], w1v, a0[lm]);
                                    }
                                }
                            }
                        }
                        for (0..m_count) |lm| {
                            sum0[lm] += a0[lm];
                            sum1[lm] += a1[lm];
                        }
                    }
                    for (0..m_count) |lm| {
                        const off = ((m_start + lm) * sh.h_dim + r0) * 2;
                        std.mem.writeInt(u32, down_bytes[off..][0..4], packF16PairBitsRef(@floatCast(sum0[lm]), @floatCast(sum1[lm])), .little);
                    }
                }
            }

            // Verify chained numeric accuracy against full f64 reference with FP16 boundary rounding.
            var max_act_err: f32 = 0.0;
            var max_dn_err: f32 = 0.0;
            const act_ref = try a.alloc(f64, m_count * sh.i_dim);
            defer a.free(act_ref);
            for (0..m_count) |lm| {
                const tok = bucket_tok[m_start + lm];
                for (0..sh.i_dim) |r| {
                    var g_ref: f64 = 0.0;
                    var u_ref: f64 = 0.0;
                    for (0..sh.h_dim) |k| {
                        const ti = k >> 8;
                        const sub = (k >> 6) & 3;
                        const bidx = (k & 255) >> 1;
                        const shf: u3 = @intCast((k & 1) * 4);
                        const gb = r * gu_row_stride + ti * QK4_256_TILE_BYTES;
                        const ub = (sh.i_dim + r) * gu_row_stride + ti * QK4_256_TILE_BYTES;
                        const g_sb = unpackF16PairRef(readU32Le(w_gu, gb + sub * 4));
                        const u_sb = unpackF16PairRef(readU32Le(w_gu, ub + sub * 4));
                        const qg: f64 = @floatFromInt((w_gu[gb + QK4_256_HEADER_BYTES + bidx] >> shf) & 0xF);
                        const qu: f64 = @floatFromInt((w_gu[ub + QK4_256_HEADER_BYTES + bidx] >> shf) & 0xF);
                        const xv: f64 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, x_bytes[(tok * sh.h_dim + k) * 2 ..][0..2], .little))));
                        g_ref += xv * (qg * @as(f64, g_sb[0]) + @as(f64, g_sb[1]));
                        u_ref += xv * (qu * @as(f64, u_sb[0]) + @as(f64, u_sb[1]));
                    }
                    const ref_h: f16 = @floatCast(refSituF64(g_ref, u_ref));
                    act_ref[lm * sh.i_dim + r] = @floatCast(ref_h);
                    const got_h: f16 = @bitCast(std.mem.readInt(u16, act_bytes[((m_start + lm) * sh.i_dim + r) * 2 ..][0..2], .little));
                    const err = @abs(@as(f32, @floatCast(got_h)) - @as(f32, @floatCast(ref_h)));
                    if (err > max_act_err) max_act_err = err;
                }
            }
            for (0..m_count) |lm| {
                for (0..sh.h_dim) |r| {
                    var d_ref: f64 = 0.0;
                    for (0..sh.i_dim) |k| {
                        const ti = k >> 7;
                        const sub = (k >> 6) & 1;
                        const bidx = (k & 127) >> 1;
                        const shf: u3 = @intCast((k & 1) * 4);
                        const base = r * dn_row_stride + ti * QK4_128_TILE_BYTES;
                        const sb = unpackF16PairRef(readU32Le(w_dn, base + sub * 4));
                        const q: f64 = @floatFromInt((w_dn[base + QK4_128_HEADER_BYTES + bidx] >> shf) & 0xF);
                        d_ref += act_ref[lm * sh.i_dim + k] * (q * @as(f64, sb[0]) + @as(f64, sb[1]));
                    }
                    const got_h: f16 = @bitCast(std.mem.readInt(u16, down_bytes[((m_start + lm) * sh.h_dim + r) * 2 ..][0..2], .little));
                    const exp_h: f16 = @floatCast(d_ref);
                    const err = @abs(@as(f32, @floatCast(got_h)) - @as(f32, @floatCast(exp_h)));
                    if (err > max_dn_err) max_dn_err = err;
                }
            }
            try std.testing.expect(max_act_err < 1e-3);
            try std.testing.expect(max_dn_err < 1e-3);

            // Verify sentinel guard rows untouched (including all rows when raw_mc=0 and rows 4..6 when raw_mc=7).
            for (0..m_start * sh.h_dim) |idx| {
                try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, down_bytes[idx * 2 ..][0..2], .little));
            }
            for ((m_start + m_count) * sh.h_dim..total_m * sh.h_dim) |idx| {
                try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, down_bytes[idx * 2 ..][0..2], .little));
            }
            for ((m_start + m_count) * sh.i_dim..total_m * sh.i_dim) |idx| {
                try std.testing.expectEqual(sentinel_bits, std.mem.readInt(u16, act_bytes[idx * 2 ..][0..2], .little));
            }
        }
    }
}

test "wave 26 nontemporal mall streaming moe m4 spirv emission" {
    const a = std.testing.allocator;
    const countNtLoads = struct {
        fn run(words: []const u32) u32 {
            var cnt: u32 = 0;
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.load and wc >= 5 and (words[pos + 4] & spv.MemoryOperands.nontemporal) != 0) {
                    cnt += 1;
                }
                pos += wc;
            }
            return cnt;
        }
    }.run;

    const gu_std = try buildInk2MoeBucketGemvGuSituF16M4(a);
    defer a.free(gu_std);
    const gu_nt = try buildInk2MoeBucketGemvGuSituF16M4Nt(a);
    defer a.free(gu_nt);
    const dn_std = try buildInk2MoeBucketGemvDownF16InM4(a);
    defer a.free(dn_std);
    const dn_nt = try buildInk2MoeBucketGemvDownF16InM4Nt(a);
    defer a.free(dn_nt);

    try spv.validateModule(gu_nt);
    try spv.validateModule(dn_nt);
    _ = try validateDeepModule(a, gu_nt);
    _ = try validateDeepModule(a, dn_nt);
    try std.testing.expectEqual(@as(u32, 0), countNtLoads(gu_std));
    try std.testing.expectEqual(@as(u32, 0), countNtLoads(dn_std));
    try std.testing.expect(countNtLoads(gu_nt) >= 8);
    try std.testing.expect(countNtLoads(dn_nt) >= 8);
}
