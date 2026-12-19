//! Lossless bit-exact BF16 (1s 8e 7m) exponent-plane block codec for 1..128 elements.
const std = @import("std");

pub const block_elems: usize = 128;
pub const max_block_bytes: usize = 1 + block_elems * 2;

pub const BlockMode = enum(u8) {
    raw = 0,
    const_exp = 1,
    delta_bits = 2,
    dict16 = 3,
};

pub const BlockError = error{
    EmptyBlock,
    BlockTooLarge,
    OutputTooSmall,
    TruncatedBlock,
    InvalidBlockHeader,
    InvalidBlockPayload,
    TrailingBlockBytes,
};

pub const EncodedBlock = struct {
    bytes: usize,
    mode: BlockMode,
};

pub const Split = struct {
    exp: u8,
    sm: u8,
};

/// Exact bijection splitting BF16 bits into 8-bit exponent and 8-bit sign+mantissa.
pub inline fn splitBits(raw: u16) Split {
    return .{
        .exp = @truncate((raw >> 7) & 0xff),
        .sm = @truncate(((raw >> 8) & 0x80) | (raw & 0x7f)),
    };
}

/// Exact inverse of `splitBits`, preserving every NaN payload, subnormal, and signed zero.
pub inline fn joinBits(exp: u8, sm: u8) u16 {
    return (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7f);
}

pub inline fn packedBytes(count: usize, bit_width: u4) usize {
    return (count * @as(usize, bit_width) + 7) / 8;
}

pub inline fn dictIndexBits(palette_len: usize) u4 {
    if (palette_len <= 2) return 1;
    if (palette_len <= 4) return 2;
    if (palette_len <= 8) return 3;
    return 4;
}

/// Packs `values[0..count]` (each < 1 << bit_width) LSB-first into `dst` with zero-padded tail.
pub fn packBits(values: []const u8, bit_width: u4, dst: []u8) void {
    const out_len = packedBytes(values.len, bit_width);
    @memset(dst[0..out_len], 0);
    var acc: u32 = 0;
    var acc_bits: u5 = 0;
    var out_idx: usize = 0;
    const mask: u32 = (@as(u32, 1) << bit_width) - 1;
    for (values) |v| {
        acc |= (@as(u32, v) & mask) << acc_bits;
        acc_bits += bit_width;
        while (acc_bits >= 8) {
            dst[out_idx] = @truncate(acc);
            out_idx += 1;
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if (acc_bits > 0) dst[out_idx] = @truncate(acc);
}

/// Unpacks `count` LSB-first values of width `bit_width`, rejecting non-zero padding bits.
pub fn unpackBits(src: []const u8, count: usize, bit_width: u4, dst: []u8) BlockError!void {
    const need = packedBytes(count, bit_width);
    if (src.len < need) return error.TruncatedBlock;
    var acc: u32 = 0;
    var acc_bits: u5 = 0;
    var in_idx: usize = 0;
    const mask: u32 = (@as(u32, 1) << bit_width) - 1;
    for (0..count) |i| {
        while (acc_bits < bit_width) {
            acc |= @as(u32, src[in_idx]) << acc_bits;
            in_idx += 1;
            acc_bits += 8;
        }
        dst[i] = @truncate(acc & mask);
        acc >>= bit_width;
        acc_bits -= bit_width;
    }
    if (acc != 0) return error.InvalidBlockPayload;
}

const Choice = union(enum) {
    raw,
    const_exp: u8,
    delta: struct { bits: u4, min_exp: u8 },
    dict_exact: struct { len: u8, bits: u4 },
    dict_escape: struct { bits: u4, palette_len: u8, esc_count: u8 },
};

const Freq = struct { exp: u8, count: u16 };

fn freqDesc(_: void, lhs: Freq, rhs: Freq) bool {
    if (lhs.count != rhs.count) return lhs.count > rhs.count;
    return lhs.exp < rhs.exp;
}

/// Encodes 1..128 BF16 elements using the strictly smallest bit-exact mode.
pub fn encodeBlock(elems: []const u16, dst: []u8) BlockError!EncodedBlock {
    const n = elems.len;
    if (n == 0) return error.EmptyBlock;
    if (n > block_elems) return error.BlockTooLarge;

    var exps: [block_elems]u8 = undefined;
    var sms: [block_elems]u8 = undefined;
    var hist: [256]u16 = @splat(0);
    var min_exp: u8 = 255;
    var max_exp: u8 = 0;
    for (elems, 0..) |raw_u16, i| {
        const s = splitBits(raw_u16);
        exps[i] = s.exp;
        sms[i] = s.sm;
        hist[s.exp] += 1;
        if (s.exp < min_exp) min_exp = s.exp;
        if (s.exp > max_exp) max_exp = s.exp;
    }

    var uniq: [256]Freq = undefined;
    var uniq_len: usize = 0;
    for (hist, 0..) |cnt, e| {
        if (cnt > 0) {
            uniq[uniq_len] = .{ .exp = @intCast(e), .count = cnt };
            uniq_len += 1;
        }
    }
    std.mem.sort(Freq, uniq[0..uniq_len], {}, freqDesc);

    var best_size: usize = 1 + 2 * n;
    var best_choice: Choice = .raw;

    if (min_exp == max_exp) {
        const sz = 2 + n;
        if (sz < best_size) {
            best_size = sz;
            best_choice = .{ .const_exp = min_exp };
        }
    } else {
        const span: u8 = max_exp - min_exp;
        inline for ([_]u4{ 1, 2, 3, 4 }) |bits| {
            if (span <= (@as(u8, 1) << bits) - 1) {
                const sz = 2 + packedBytes(n, bits) + n;
                if (sz < best_size) {
                    best_size = sz;
                    best_choice = .{ .delta = .{ .bits = bits, .min_exp = min_exp } };
                }
            }
        }
    }

    if (uniq_len <= 16) {
        const bits = dictIndexBits(uniq_len);
        const sz = 1 + uniq_len + packedBytes(n, bits) + n;
        if (sz < best_size) {
            best_size = sz;
            best_choice = .{ .dict_exact = .{ .len = @intCast(uniq_len), .bits = bits } };
        }
    }

    inline for ([_]u4{ 2, 3, 4 }) |bits| {
        const pal_len: usize = (@as(usize, 1) << bits) - 1;
        if (uniq_len > pal_len) {
            var covered: usize = 0;
            for (uniq[0..pal_len]) |entry| covered += entry.count;
            const esc_count = n - covered;
            const sz = 2 + pal_len + packedBytes(n, bits) + esc_count + n;
            if (sz < best_size) {
                best_size = sz;
                best_choice = .{ .dict_escape = .{
                    .bits = bits,
                    .palette_len = @intCast(pal_len),
                    .esc_count = @intCast(esc_count),
                } };
            }
        }
    }

    if (dst.len < best_size) return error.OutputTooSmall;

    switch (best_choice) {
        .raw => {
            dst[0] = 0x00;
            for (elems, 0..) |v, i| std.mem.writeInt(u16, dst[1 + 2 * i ..][0..2], v, .little);
            return .{ .bytes = best_size, .mode = .raw };
        },
        .const_exp => |e| {
            dst[0] = 0x20;
            dst[1] = e;
            @memcpy(dst[2 .. 2 + n], sms[0..n]);
            return .{ .bytes = best_size, .mode = .const_exp };
        },
        .delta => |d| {
            dst[0] = 0x40 | @as(u8, d.bits - 1);
            dst[1] = d.min_exp;
            var deltas: [block_elems]u8 = undefined;
            for (0..n) |i| deltas[i] = exps[i] - d.min_exp;
            const pb = packedBytes(n, d.bits);
            packBits(deltas[0..n], d.bits, dst[2 .. 2 + pb]);
            @memcpy(dst[2 + pb .. 2 + pb + n], sms[0..n]);
            return .{ .bytes = best_size, .mode = .delta_bits };
        },
        .dict_exact => |d| {
            dst[0] = 0x60 | (d.len - 1);
            var lut: [256]u8 = @splat(0);
            for (0..d.len) |k| {
                const e = uniq[k].exp;
                dst[1 + k] = e;
                lut[e] = @intCast(k);
            }
            var idxs: [block_elems]u8 = undefined;
            for (0..n) |i| idxs[i] = lut[exps[i]];
            const pb = packedBytes(n, d.bits);
            const off = 1 + @as(usize, d.len);
            packBits(idxs[0..n], d.bits, dst[off .. off + pb]);
            @memcpy(dst[off + pb .. off + pb + n], sms[0..n]);
            return .{ .bytes = best_size, .mode = .dict16 };
        },
        .dict_escape => |d| {
            dst[0] = 0x80 | @as(u8, d.bits - 1);
            dst[1] = d.esc_count;
            var lut: [256]u8 = @splat(d.palette_len);
            for (0..d.palette_len) |k| {
                const e = uniq[k].exp;
                dst[2 + k] = e;
                lut[e] = @intCast(k);
            }
            var codes: [block_elems]u8 = undefined;
            const pb = packedBytes(n, d.bits);
            const code_off = 2 + @as(usize, d.palette_len);
            const esc_off = code_off + pb;
            var esc_idx: usize = 0;
            for (0..n) |i| {
                const code = lut[exps[i]];
                codes[i] = code;
                if (code == d.palette_len) {
                    dst[esc_off + esc_idx] = exps[i];
                    esc_idx += 1;
                }
            }
            packBits(codes[0..n], d.bits, dst[code_off .. code_off + pb]);
            @memcpy(dst[esc_off + esc_idx .. esc_off + esc_idx + n], sms[0..n]);
            return .{ .bytes = best_size, .mode = .dict16 };
        },
    }
}

/// Decodes one encoded BF16 block into `dst[0..elem_count]`, validating exact bounds and padding.
pub fn decodeBlock(src: []const u8, elem_count: usize, dst: []u16) BlockError!void {
    if (elem_count == 0) return error.EmptyBlock;
    if (elem_count > block_elems) return error.BlockTooLarge;
    if (dst.len < elem_count) return error.OutputTooSmall;
    if (src.len == 0) return error.TruncatedBlock;

    const tag = src[0];
    const kind = tag & 0xe0;
    const sub = tag & 0x1f;
    const n = elem_count;

    if (kind == 0x00) {
        if (sub != 0) return error.InvalidBlockHeader;
        const need = 1 + 2 * n;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        for (0..n) |i| dst[i] = std.mem.readInt(u16, src[1 + 2 * i ..][0..2], .little);
        return;
    }
    if (kind == 0x20) {
        if (sub != 0) return error.InvalidBlockHeader;
        const need = 2 + n;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        const e = src[1];
        for (0..n) |i| dst[i] = joinBits(e, src[2 + i]);
        return;
    }
    if (kind == 0x40) {
        if (sub > 3) return error.InvalidBlockHeader;
        const bits: u4 = @intCast(sub + 1);
        const pb = packedBytes(n, bits);
        const need = 2 + pb + n;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        const min_exp = src[1];
        var deltas: [block_elems]u8 = undefined;
        try unpackBits(src[2 .. 2 + pb], n, bits, deltas[0..n]);
        for (0..n) |i| {
            const sum = @as(u16, min_exp) + @as(u16, deltas[i]);
            if (sum > 255) return error.InvalidBlockPayload;
            dst[i] = joinBits(@intCast(sum), src[2 + pb + i]);
        }
        return;
    }
    if (kind == 0x60) {
        if (sub > 15) return error.InvalidBlockHeader;
        const pal_len: usize = @as(usize, sub) + 1;
        const bits = dictIndexBits(pal_len);
        const pb = packedBytes(n, bits);
        const off = 1 + pal_len;
        const need = off + pb + n;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        const palette = src[1..off];
        var idxs: [block_elems]u8 = undefined;
        try unpackBits(src[off .. off + pb], n, bits, idxs[0..n]);
        for (0..n) |i| {
            if (idxs[i] >= pal_len) return error.InvalidBlockPayload;
            dst[i] = joinBits(palette[idxs[i]], src[off + pb + i]);
        }
        return;
    }
    if (kind == 0x80) {
        if (sub < 1 or sub > 3) return error.InvalidBlockHeader;
        const bits: u4 = @intCast(sub + 1);
        const pal_len: usize = (@as(usize, 1) << bits) - 1;
        if (src.len < 2) return error.TruncatedBlock;
        const esc_count: usize = src[1];
        if (esc_count > n) return error.InvalidBlockPayload;
        const pb = packedBytes(n, bits);
        const code_off = 2 + pal_len;
        const esc_off = code_off + pb;
        const sm_off = esc_off + esc_count;
        const need = sm_off + n;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        const palette = src[2..code_off];
        const escapes = src[esc_off..sm_off];
        var codes: [block_elems]u8 = undefined;
        try unpackBits(src[code_off..esc_off], n, bits, codes[0..n]);
        var esc_idx: usize = 0;
        for (0..n) |i| {
            const e = if (codes[i] == pal_len) blk: {
                if (esc_idx >= esc_count) return error.InvalidBlockPayload;
                const v = escapes[esc_idx];
                esc_idx += 1;
                break :blk v;
            } else palette[codes[i]];
            dst[i] = joinBits(e, src[sm_off + i]);
        }
        if (esc_idx != esc_count) return error.InvalidBlockPayload;
        return;
    }
    return error.InvalidBlockHeader;
}
