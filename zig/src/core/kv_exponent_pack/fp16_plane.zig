//! Lossless bit-exact FP16 (1s 5e 10m) exponent-plane block codec for 1..128 elements.
const std = @import("std");
const bf16 = @import("bf16_plane.zig");

pub const block_elems = bf16.block_elems;
pub const max_block_bytes = bf16.max_block_bytes;
pub const BlockMode = bf16.BlockMode;
pub const BlockError = bf16.BlockError;
pub const EncodedBlock = bf16.EncodedBlock;

pub const Split = struct {
    exp: u8,
    sm: u16,
};

/// Exact bijection splitting FP16 bits into 5-bit exponent (0..31) and 11-bit sign+mantissa.
pub inline fn splitBits(raw: u16) Split {
    return .{
        .exp = @truncate((raw >> 10) & 0x1f),
        .sm = ((raw >> 5) & 0x0400) | (raw & 0x03ff),
    };
}

/// Exact inverse of `splitBits`, preserving every NaN payload, subnormal, and signed zero.
pub inline fn joinBits(exp: u8, sm: u16) u16 {
    return ((sm & 0x0400) << 5) | (@as(u16, exp & 0x1f) << 10) | (sm & 0x03ff);
}

pub inline fn smBytes(count: usize) usize {
    return (count * 11 + 7) / 8;
}

/// Packs `count` 11-bit sign+mantissa values LSB-first with zero-padded final byte.
pub fn packSm11(values: []const u16, dst: []u8) void {
    const out_len = smBytes(values.len);
    @memset(dst[0..out_len], 0);
    var acc: u32 = 0;
    var acc_bits: u5 = 0;
    var out_idx: usize = 0;
    for (values) |v| {
        acc |= (@as(u32, v) & 0x7ff) << acc_bits;
        acc_bits += 11;
        while (acc_bits >= 8) {
            dst[out_idx] = @truncate(acc);
            out_idx += 1;
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if (acc_bits > 0) dst[out_idx] = @truncate(acc);
}

/// Unpacks `count` 11-bit sign+mantissa values, rejecting non-zero padding bits.
pub fn unpackSm11(src: []const u8, count: usize, dst: []u16) BlockError!void {
    const need = smBytes(count);
    if (src.len < need) return error.TruncatedBlock;
    var acc: u32 = 0;
    var acc_bits: u5 = 0;
    var in_idx: usize = 0;
    for (0..count) |i| {
        while (acc_bits < 11) {
            acc |= @as(u32, src[in_idx]) << acc_bits;
            in_idx += 1;
            acc_bits += 8;
        }
        dst[i] = @truncate(acc & 0x7ff);
        acc >>= 11;
        acc_bits -= 11;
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

/// Encodes 1..128 FP16 elements using the strictly smallest bit-exact mode.
pub fn encodeBlock(elems: []const u16, dst: []u8) BlockError!EncodedBlock {
    const n = elems.len;
    if (n == 0) return error.EmptyBlock;
    if (n > block_elems) return error.BlockTooLarge;

    var exps: [block_elems]u8 = undefined;
    var sms: [block_elems]u16 = undefined;
    var hist: [32]u16 = @splat(0);
    var min_exp: u8 = 31;
    var max_exp: u8 = 0;
    for (elems, 0..) |raw_u16, i| {
        const s = splitBits(raw_u16);
        exps[i] = s.exp;
        sms[i] = s.sm;
        hist[s.exp] += 1;
        if (s.exp < min_exp) min_exp = s.exp;
        if (s.exp > max_exp) max_exp = s.exp;
    }

    var uniq: [32]Freq = undefined;
    var uniq_len: usize = 0;
    for (hist, 0..) |cnt, e| {
        if (cnt > 0) {
            uniq[uniq_len] = .{ .exp = @intCast(e), .count = cnt };
            uniq_len += 1;
        }
    }
    std.mem.sort(Freq, uniq[0..uniq_len], {}, freqDesc);

    const sm_len = smBytes(n);
    var best_size: usize = 1 + 2 * n;
    var best_choice: Choice = .raw;

    if (min_exp == max_exp) {
        const sz = 2 + sm_len;
        if (sz < best_size) {
            best_size = sz;
            best_choice = .{ .const_exp = min_exp };
        }
    } else {
        const span: u8 = max_exp - min_exp;
        inline for ([_]u4{ 1, 2, 3, 4 }) |bits| {
            if (span <= (@as(u8, 1) << bits) - 1) {
                const sz = 2 + bf16.packedBytes(n, bits) + sm_len;
                if (sz < best_size) {
                    best_size = sz;
                    best_choice = .{ .delta = .{ .bits = bits, .min_exp = min_exp } };
                }
            }
        }
    }

    if (uniq_len <= 16) {
        const bits = bf16.dictIndexBits(uniq_len);
        const sz = 1 + uniq_len + bf16.packedBytes(n, bits) + sm_len;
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
            const sz = 2 + pal_len + bf16.packedBytes(n, bits) + esc_count + sm_len;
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
            packSm11(sms[0..n], dst[2 .. 2 + sm_len]);
            return .{ .bytes = best_size, .mode = .const_exp };
        },
        .delta => |d| {
            dst[0] = 0x40 | @as(u8, d.bits - 1);
            dst[1] = d.min_exp;
            var deltas: [block_elems]u8 = undefined;
            for (0..n) |i| deltas[i] = exps[i] - d.min_exp;
            const pb = bf16.packedBytes(n, d.bits);
            bf16.packBits(deltas[0..n], d.bits, dst[2 .. 2 + pb]);
            packSm11(sms[0..n], dst[2 + pb .. 2 + pb + sm_len]);
            return .{ .bytes = best_size, .mode = .delta_bits };
        },
        .dict_exact => |d| {
            dst[0] = 0x60 | (d.len - 1);
            var lut: [32]u8 = @splat(0);
            for (0..d.len) |k| {
                const e = uniq[k].exp;
                dst[1 + k] = e;
                lut[e] = @intCast(k);
            }
            var idxs: [block_elems]u8 = undefined;
            for (0..n) |i| idxs[i] = lut[exps[i]];
            const pb = bf16.packedBytes(n, d.bits);
            const off = 1 + @as(usize, d.len);
            bf16.packBits(idxs[0..n], d.bits, dst[off .. off + pb]);
            packSm11(sms[0..n], dst[off + pb .. off + pb + sm_len]);
            return .{ .bytes = best_size, .mode = .dict16 };
        },
        .dict_escape => |d| {
            dst[0] = 0x80 | @as(u8, d.bits - 1);
            dst[1] = d.esc_count;
            var lut: [32]u8 = @splat(d.palette_len);
            for (0..d.palette_len) |k| {
                const e = uniq[k].exp;
                dst[2 + k] = e;
                lut[e] = @intCast(k);
            }
            var codes: [block_elems]u8 = undefined;
            const pb = bf16.packedBytes(n, d.bits);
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
            bf16.packBits(codes[0..n], d.bits, dst[code_off .. code_off + pb]);
            packSm11(sms[0..n], dst[esc_off + esc_idx .. esc_off + esc_idx + sm_len]);
            return .{ .bytes = best_size, .mode = .dict16 };
        },
    }
}

/// Decodes one encoded FP16 block into `dst[0..elem_count]`, validating 5-bit exponents and padding.
pub fn decodeBlock(src: []const u8, elem_count: usize, dst: []u16) BlockError!void {
    if (elem_count == 0) return error.EmptyBlock;
    if (elem_count > block_elems) return error.BlockTooLarge;
    if (dst.len < elem_count) return error.OutputTooSmall;
    if (src.len == 0) return error.TruncatedBlock;

    const tag = src[0];
    const kind = tag & 0xe0;
    const sub = tag & 0x1f;
    const n = elem_count;
    const sm_len = smBytes(n);

    if (kind == 0x00) {
        if (sub != 0) return error.InvalidBlockHeader;
        const need = 1 + 2 * n;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        for (0..n) |i| dst[i] = std.mem.readInt(u16, src[1 + 2 * i ..][0..2], .little);
        return;
    }

    var sms: [block_elems]u16 = undefined;
    if (kind == 0x20) {
        if (sub != 0) return error.InvalidBlockHeader;
        const need = 2 + sm_len;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        const e = src[1];
        if (e > 31) return error.InvalidBlockPayload;
        try unpackSm11(src[2 .. 2 + sm_len], n, sms[0..n]);
        for (0..n) |i| dst[i] = joinBits(e, sms[i]);
        return;
    }
    if (kind == 0x40) {
        if (sub > 3) return error.InvalidBlockHeader;
        const bits: u4 = @intCast(sub + 1);
        const pb = bf16.packedBytes(n, bits);
        const need = 2 + pb + sm_len;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        const min_exp = src[1];
        var deltas: [block_elems]u8 = undefined;
        try bf16.unpackBits(src[2 .. 2 + pb], n, bits, deltas[0..n]);
        try unpackSm11(src[2 + pb .. need], n, sms[0..n]);
        for (0..n) |i| {
            const sum = @as(u16, min_exp) + @as(u16, deltas[i]);
            if (sum > 31) return error.InvalidBlockPayload;
            dst[i] = joinBits(@intCast(sum), sms[i]);
        }
        return;
    }
    if (kind == 0x60) {
        if (sub > 15) return error.InvalidBlockHeader;
        const pal_len: usize = @as(usize, sub) + 1;
        const bits = bf16.dictIndexBits(pal_len);
        const pb = bf16.packedBytes(n, bits);
        const off = 1 + pal_len;
        const need = off + pb + sm_len;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        const palette = src[1..off];
        for (palette) |e| if (e > 31) return error.InvalidBlockPayload;
        var idxs: [block_elems]u8 = undefined;
        try bf16.unpackBits(src[off .. off + pb], n, bits, idxs[0..n]);
        try unpackSm11(src[off + pb .. need], n, sms[0..n]);
        for (0..n) |i| {
            if (idxs[i] >= pal_len) return error.InvalidBlockPayload;
            dst[i] = joinBits(palette[idxs[i]], sms[i]);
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
        const pb = bf16.packedBytes(n, bits);
        const code_off = 2 + pal_len;
        const esc_off = code_off + pb;
        const sm_off = esc_off + esc_count;
        const need = sm_off + sm_len;
        if (src.len < need) return error.TruncatedBlock;
        if (src.len > need) return error.TrailingBlockBytes;
        const palette = src[2..code_off];
        for (palette) |e| if (e > 31) return error.InvalidBlockPayload;
        const escapes = src[esc_off..sm_off];
        for (escapes) |e| if (e > 31) return error.InvalidBlockPayload;
        var codes: [block_elems]u8 = undefined;
        try bf16.unpackBits(src[code_off..esc_off], n, bits, codes[0..n]);
        try unpackSm11(src[sm_off..need], n, sms[0..n]);
        var esc_idx: usize = 0;
        for (0..n) |i| {
            const e = if (codes[i] == pal_len) blk: {
                if (esc_idx >= esc_count) return error.InvalidBlockPayload;
                const v = escapes[esc_idx];
                esc_idx += 1;
                break :blk v;
            } else palette[codes[i]];
            dst[i] = joinBits(e, sms[i]);
        }
        if (esc_idx != esc_count) return error.InvalidBlockPayload;
        return;
    }
    return error.InvalidBlockHeader;
}
