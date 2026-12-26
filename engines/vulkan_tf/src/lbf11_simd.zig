//! Vectorized tile histogram, bit-packing, and BF16 split/merge kernels for LBF11.

const std = @import("std");
const builtin = @import("builtin");

pub const is_little_endian = builtin.cpu.arch.endian() == .little;
const exp3_esc_mask16: u64 = 0x0000_2492_4924_9249;
const exp3_esc_mask8: u32 = 0x0024_9249;

const crc32_tables: [8][256]u32 = blk: {
    @setEvalBranchQuota(20_000);
    var t: [8][256]u32 = undefined;
    for (0..256) |i| {
        var c: u32 = @intCast(i);
        for (0..8) |_| c = (c >> 1) ^ ((c & 1) * 0xEDB8_8320);
        t[0][i] = c;
    }
    for (1..8) |s| {
        for (0..256) |i| {
            const prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][prev & 0xFF];
        }
    }
    break :blk t;
};

/// Advances an IEEE 802.3 CRC32 accumulator over `bytes` using slice-by-8 lookup tables.
pub fn crc32Update(init_crc: u32, bytes: []const u8) u32 {
    var crc = init_crc;
    var i: usize = 0;
    while (i + 8 <= bytes.len) : (i += 8) {
        const lo = std.mem.readInt(u32, bytes[i..][0..4], .little) ^ crc;
        const hi = std.mem.readInt(u32, bytes[i + 4 ..][0..4], .little);
        crc = crc32_tables[7][@as(u8, @truncate(lo))] ^
            crc32_tables[6][@as(u8, @truncate(lo >> 8))] ^
            crc32_tables[5][@as(u8, @truncate(lo >> 16))] ^
            crc32_tables[4][@as(u8, @truncate(lo >> 24))] ^
            crc32_tables[3][@as(u8, @truncate(hi))] ^
            crc32_tables[2][@as(u8, @truncate(hi >> 8))] ^
            crc32_tables[1][@as(u8, @truncate(hi >> 16))] ^
            crc32_tables[0][@as(u8, @truncate(hi >> 24))];
    }
    while (i < bytes.len) : (i += 1) {
        crc = (crc >> 8) ^ crc32_tables[0][@as(u8, @truncate(crc ^ bytes[i]))];
    }
    return crc;
}

inline fn splitBf16(bits: u16) struct { sm: u8, exp: u8 } {
    return .{
        .sm = @intCast(((bits >> 8) & 0x80) | (bits & 0x7F)),
        .exp = @truncate(bits >> 7),
    };
}

inline fn mergeBf16(sm: u8, exp: u8) u16 {
    return (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7F);
}

inline fn splitSmVec(comptime N: usize, w: @Vector(N, u16)) @Vector(N, u8) {
    const V = @Vector(N, u16);
    const sign: V = (w >> @as(V, @splat(8))) & @as(V, @splat(0x80));
    return @truncate(sign | (w & @as(V, @splat(0x7F))));
}

inline fn mergeBf16Vec(comptime N: usize, sm: @Vector(N, u8), exp: @Vector(N, u8)) @Vector(N, u16) {
    const V = @Vector(N, u16);
    const sm16: V = sm;
    const exp16: V = exp;
    return ((sm16 & @as(V, @splat(0x80))) << @as(V, @splat(8))) |
        (exp16 << @as(V, @splat(7))) |
        (sm16 & @as(V, @splat(0x7F)));
}

inline fn readPackedCode(buf: []const u8, elem_idx: usize, comptime bits: u4) u8 {
    const bit_pos = elem_idx * bits;
    const byte_idx = bit_pos >> 3;
    const shift: u3 = @intCast(bit_pos & 7);
    const lo: u16 = buf[byte_idx];
    const hi: u16 = if (@as(usize, shift) + bits > 8) buf[byte_idx + 1] else 0;
    const word: u16 = lo | (hi << 8);
    const mask: u8 = (@as(u8, 1) << bits) - 1;
    return @as(u8, @truncate(word >> shift)) & mask;
}

/// Ranks top 15 BF16 exponents deterministically using 2-bank counting and SIMD zero-block skipping.
pub fn rankTop15Exponents(tile: []const u16, top_exp: *[15]u8, top_cnt: *[15]u32) usize {
    const n = tile.len;
    var f0: [256]u16 = @splat(0);
    var f1: [256]u16 = @splat(0);
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        f0[@as(u8, @truncate(tile[i] >> 7))] += 1;
        f1[@as(u8, @truncate(tile[i + 1] >> 7))] += 1;
        f0[@as(u8, @truncate(tile[i + 2] >> 7))] += 1;
        f1[@as(u8, @truncate(tile[i + 3] >> 7))] += 1;
    }
    while (i < n) : (i += 1) f0[@as(u8, @truncate(tile[i] >> 7))] += 1;

    top_exp.* = @splat(0);
    top_cnt.* = @splat(0);
    var distinct: usize = 0;
    var k: usize = 0;
    while (k < 256) : (k += 8) {
        const v0: @Vector(8, u32) = @as(@Vector(8, u16), f0[k..][0..8].*);
        const v1: @Vector(8, u32) = @as(@Vector(8, u16), f1[k..][0..8].*);
        const sum = v0 + v1;
        if (@reduce(.Or, sum) == 0) continue;
        const arr: [8]u32 = sum;
        for (arr, 0..) |cnt, lane| {
            if (cnt == 0) continue;
            distinct += 1;
            var pos: usize = 15;
            while (pos > 0 and cnt > top_cnt[pos - 1]) : (pos -= 1) {}
            if (pos < 15) {
                var j: usize = 14;
                while (j > pos) : (j -= 1) {
                    top_cnt[j] = top_cnt[j - 1];
                    top_exp[j] = top_exp[j - 1];
                }
                top_cnt[pos] = cnt;
                top_exp[pos] = @intCast(k + lane);
            }
        }
    }
    return distinct;
}

/// Extracts sign+mantissa bytes from `tile` into `sm_dst` using 16-wide SIMD.
pub fn encodeConstSm(tile: []const u16, sm_dst: []u8) void {
    var i: usize = 0;
    while (i + 16 <= tile.len) : (i += 16) {
        sm_dst[i..][0..16].* = splitSmVec(16, tile[i..][0..16].*);
    }
    while (i < tile.len) : (i += 1) sm_dst[i] = splitBf16(tile[i]).sm;
}

/// Reconstructs BF16 words for a constant-exponent tile using 16-wide SIMD.
pub fn decodeConstExp(sm_plane: []const u8, exp_val: u8, out: []u16) void {
    const exp16: @Vector(16, u8) = @splat(exp_val);
    var i: usize = 0;
    while (i + 16 <= out.len) : (i += 16) {
        out[i..][0..16].* = mergeBf16Vec(16, sm_plane[i..][0..16].*, exp16);
    }
    while (i < out.len) : (i += 1) out[i] = mergeBf16(sm_plane[i], exp_val);
}

/// Encodes `exp3_escape` (7-entry palette, 3-bit codes) in one pass over `tile`.
pub fn encodeExp3Planes(
    tile: []const u16,
    lut: *const [256]u8,
    esc_count: usize,
    sm_dst: []u8,
    codes_dst: []u8,
    esc_dst: []u8,
) usize {
    const n = tile.len;
    var i: usize = 0;
    var b: usize = 0;
    var written_esc: usize = 0;
    while (i + 16 <= n) : ({
        i += 16;
        b += 6;
    }) {
        const w: @Vector(16, u16) = tile[i..][0..16].*;
        sm_dst[i..][0..16].* = splitSmVec(16, w);
        const exps: [16]u8 = @as(@Vector(16, u8), @truncate(w >> @as(@Vector(16, u16), @splat(7))));
        var cs: [16]u8 = undefined;
        inline for (0..16) |k| cs[k] = lut[exps[k]];
        const lo24: u64 = @as(u64, cs[0]) | (@as(u64, cs[1]) << 3) | (@as(u64, cs[2]) << 6) |
            (@as(u64, cs[3]) << 9) | (@as(u64, cs[4]) << 12) | (@as(u64, cs[5]) << 15) |
            (@as(u64, cs[6]) << 18) | (@as(u64, cs[7]) << 21);
        const hi24: u64 = @as(u64, cs[8]) | (@as(u64, cs[9]) << 3) | (@as(u64, cs[10]) << 6) |
            (@as(u64, cs[11]) << 9) | (@as(u64, cs[12]) << 12) | (@as(u64, cs[13]) << 15) |
            (@as(u64, cs[14]) << 18) | (@as(u64, cs[15]) << 21);
        const packed48: u64 = lo24 | (hi24 << 24);
        inline for (0..6) |k| codes_dst[b + k] = @truncate(packed48 >> @intCast(k * 8));
        if (esc_count != 0 and (packed48 & (packed48 >> 1) & (packed48 >> 2) & exp3_esc_mask16) != 0) {
            inline for (0..16) |k| {
                if (cs[k] == 7) {
                    esc_dst[written_esc] = exps[k];
                    written_esc += 1;
                }
            }
        }
    }
    while (i + 8 <= n) : ({
        i += 8;
        b += 3;
    }) {
        const w: @Vector(8, u16) = tile[i..][0..8].*;
        sm_dst[i..][0..8].* = splitSmVec(8, w);
        const exps: [8]u8 = @as(@Vector(8, u8), @truncate(w >> @as(@Vector(8, u16), @splat(7))));
        var packed24: u32 = 0;
        inline for (0..8) |k| packed24 |= @as(u32, lut[exps[k]]) << @intCast(k * 3);
        inline for (0..3) |k| codes_dst[b + k] = @truncate(packed24 >> @intCast(k * 8));
        if (esc_count != 0 and (packed24 & (packed24 >> 1) & (packed24 >> 2) & exp3_esc_mask8) != 0) {
            inline for (0..8) |k| {
                if (lut[exps[k]] == 7) {
                    esc_dst[written_esc] = exps[k];
                    written_esc += 1;
                }
            }
        }
    }
    if (i < n) {
        var tail_bits: u32 = 0;
        var shift: u5 = 0;
        while (i < n) : ({
            i += 1;
            shift += 3;
        }) {
            const sp = splitBf16(tile[i]);
            sm_dst[i] = sp.sm;
            const c = lut[sp.exp];
            tail_bits |= @as(u32, c) << shift;
            if (c == 7) {
                esc_dst[written_esc] = sp.exp;
                written_esc += 1;
            }
        }
        var tb = tail_bits;
        while (b < codes_dst.len) : (b += 1) {
            codes_dst[b] = @truncate(tb);
            tb >>= 8;
        }
    }
    return written_esc;
}

/// Encodes `exp4_escape` (15-entry palette, 4-bit codes) in one pass over `tile`.
pub fn encodeExp4Planes(
    tile: []const u16,
    lut: *const [256]u8,
    esc_count: usize,
    sm_dst: []u8,
    codes_dst: []u8,
    esc_dst: []u8,
) usize {
    const n = tile.len;
    var i: usize = 0;
    var b: usize = 0;
    var written_esc: usize = 0;
    while (i + 16 <= n) : ({
        i += 16;
        b += 8;
    }) {
        const w: @Vector(16, u16) = tile[i..][0..16].*;
        sm_dst[i..][0..16].* = splitSmVec(16, w);
        const exps: [16]u8 = @as(@Vector(16, u8), @truncate(w >> @as(@Vector(16, u16), @splat(7))));
        var cs: [16]u8 = undefined;
        inline for (0..16) |k| cs[k] = lut[exps[k]];
        inline for (0..8) |k| codes_dst[b + k] = cs[k * 2] | (cs[k * 2 + 1] << 4);
        if (esc_count != 0) {
            var any: u8 = 0;
            inline for (0..16) |k| any |= cs[k] + 1;
            if ((any & 16) != 0) {
                inline for (0..16) |k| {
                    if (cs[k] == 15) {
                        esc_dst[written_esc] = exps[k];
                        written_esc += 1;
                    }
                }
            }
        }
    }
    while (i + 2 <= n) : ({
        i += 2;
        b += 1;
    }) {
        const sp0 = splitBf16(tile[i]);
        const sp1 = splitBf16(tile[i + 1]);
        sm_dst[i] = sp0.sm;
        sm_dst[i + 1] = sp1.sm;
        const c0 = lut[sp0.exp];
        const c1 = lut[sp1.exp];
        codes_dst[b] = c0 | (c1 << 4);
        if (c0 == 15) {
            esc_dst[written_esc] = sp0.exp;
            written_esc += 1;
        }
        if (c1 == 15) {
            esc_dst[written_esc] = sp1.exp;
            written_esc += 1;
        }
    }
    if (i < n) {
        const sp = splitBf16(tile[i]);
        sm_dst[i] = sp.sm;
        const c = lut[sp.exp];
        codes_dst[b] = c;
        if (c == 15) {
            esc_dst[written_esc] = sp.exp;
            written_esc += 1;
        }
    }
    return written_esc;
}

/// Decodes `exp3_escape` payload planes into `out` using SWAR escape detection and SIMD BF16 merge.
pub fn decodeExp3Planes(
    palette: []const u8,
    sm_plane: []const u8,
    codes: []const u8,
    escapes: []const u8,
    out: []u16,
) error{CorruptTile}!void {
    const n = out.len;
    var pal8: [8]u8 = @splat(0);
    @memcpy(pal8[0..7], palette[0..7]);
    var pair_lut: [64]u16 = undefined;
    if (is_little_endian and n >= 16) {
        const lo_v: @Vector(8, u16) = @as(@Vector(8, u8), pal8);
        inline for (0..8) |hi_c| {
            const hi_v: @Vector(8, u16) = @splat(@as(u16, pal8[hi_c]) << 8);
            pair_lut[hi_c * 8 ..][0..8].* = lo_v | hi_v;
        }
    }
    var esc_cursor: usize = 0;
    var i: usize = 0;
    var b: usize = 0;
    while (i + 16 <= n and b + 8 <= codes.len) : ({
        i += 16;
        b += 6;
    }) {
        const cw = std.mem.readInt(u64, codes[b..][0..8], .little);
        var exps: [16]u8 = undefined;
        if ((cw & (cw >> 1) & (cw >> 2) & exp3_esc_mask16) == 0) {
            if (is_little_endian) {
                var pairs: [8]u16 = undefined;
                inline for (0..8) |k| pairs[k] = pair_lut[@as(usize, @truncate((cw >> @intCast(k * 6)) & 63))];
                exps = @bitCast(pairs);
            } else {
                inline for (0..16) |k| exps[k] = pal8[@as(usize, @truncate((cw >> @intCast(k * 3)) & 7))];
            }
        } else {
            inline for (0..16) |k| {
                const c: u8 = @truncate((cw >> @intCast(k * 3)) & 7);
                if (c == 7) {
                    if (esc_cursor >= escapes.len) return error.CorruptTile;
                    exps[k] = escapes[esc_cursor];
                    esc_cursor += 1;
                } else exps[k] = pal8[c];
            }
        }
        out[i..][0..16].* = mergeBf16Vec(16, sm_plane[i..][0..16].*, exps);
    }
    while (i + 8 <= n) : ({
        i += 8;
        b += 3;
    }) {
        const cw: u32 = @as(u32, codes[b]) | (@as(u32, codes[b + 1]) << 8) | (@as(u32, codes[b + 2]) << 16);
        var exps: [8]u8 = undefined;
        if ((cw & (cw >> 1) & (cw >> 2) & exp3_esc_mask8) == 0) {
            inline for (0..8) |k| exps[k] = pal8[@as(usize, @truncate((cw >> @intCast(k * 3)) & 7))];
        } else {
            inline for (0..8) |k| {
                const c: u8 = @truncate((cw >> @intCast(k * 3)) & 7);
                if (c == 7) {
                    if (esc_cursor >= escapes.len) return error.CorruptTile;
                    exps[k] = escapes[esc_cursor];
                    esc_cursor += 1;
                } else exps[k] = pal8[c];
            }
        }
        out[i..][0..8].* = mergeBf16Vec(8, sm_plane[i..][0..8].*, exps);
    }
    while (i < n) : (i += 1) {
        const c = readPackedCode(codes, i, 3);
        const exp: u8 = if (c == 7) blk: {
            if (esc_cursor >= escapes.len) return error.CorruptTile;
            const e = escapes[esc_cursor];
            esc_cursor += 1;
            break :blk e;
        } else pal8[c];
        out[i] = mergeBf16(sm_plane[i], exp);
    }
    if (esc_cursor != escapes.len) return error.CorruptTile;
}

/// Decodes `exp4_escape` payload planes into `out` using SWAR nibble escape detection and SIMD BF16 merge.
pub fn decodeExp4Planes(
    palette: []const u8,
    sm_plane: []const u8,
    codes: []const u8,
    escapes: []const u8,
    out: []u16,
) error{CorruptTile}!void {
    const n = out.len;
    var pal16: [16]u8 = @splat(0);
    @memcpy(pal16[0..15], palette[0..15]);
    var esc_cursor: usize = 0;
    var i: usize = 0;
    var b: usize = 0;
    while (i + 16 <= n) : ({
        i += 16;
        b += 8;
    }) {
        const cw = std.mem.readInt(u64, codes[b..][0..8], .little);
        const lo = cw & 0x0F0F_0F0F_0F0F_0F0F;
        const hi = (cw >> 4) & 0x0F0F_0F0F_0F0F_0F0F;
        const has_esc = (((lo + 0x0101_0101_0101_0101) | (hi + 0x0101_0101_0101_0101)) &
            0x1010_1010_1010_1010) != 0;
        var exps: [16]u8 = undefined;
        if (!has_esc) {
            inline for (0..8) |k| {
                const byte: u8 = @truncate(cw >> @intCast(k * 8));
                exps[k * 2] = pal16[byte & 0x0F];
                exps[k * 2 + 1] = pal16[byte >> 4];
            }
        } else {
            inline for (0..8) |k| {
                const byte: u8 = @truncate(cw >> @intCast(k * 8));
                const c0 = byte & 0x0F;
                if (c0 == 15) {
                    if (esc_cursor >= escapes.len) return error.CorruptTile;
                    exps[k * 2] = escapes[esc_cursor];
                    esc_cursor += 1;
                } else exps[k * 2] = pal16[c0];
                const c1 = byte >> 4;
                if (c1 == 15) {
                    if (esc_cursor >= escapes.len) return error.CorruptTile;
                    exps[k * 2 + 1] = escapes[esc_cursor];
                    esc_cursor += 1;
                } else exps[k * 2 + 1] = pal16[c1];
            }
        }
        out[i..][0..16].* = mergeBf16Vec(16, sm_plane[i..][0..16].*, exps);
    }
    while (i < n) : (i += 1) {
        const c = readPackedCode(codes, i, 4);
        const exp: u8 = if (c == 15) blk: {
            if (esc_cursor >= escapes.len) return error.CorruptTile;
            const e = escapes[esc_cursor];
            esc_cursor += 1;
            break :blk e;
        } else pal16[c];
        out[i] = mergeBf16(sm_plane[i], exp);
    }
    if (esc_cursor != escapes.len) return error.CorruptTile;
}
