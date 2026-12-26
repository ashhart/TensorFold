const std = @import("std");
const frame = @import("frame.zig");
const exp_pack = @import("exp_pack.zig");

const SignMode = exp_pack.SignMode;
const Plan = exp_pack.Plan;
const Error = exp_pack.Error;
const max_code_bits = exp_pack.max_code_bits;
const kraft_target: usize = @as(usize, 1) << max_code_bits;

const deinterleave_lo: [16]i32 = .{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 };
const deinterleave_hi: [16]i32 = .{ 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31 };
const interleave_pairs: [32]i32 = .{
    0, -1, 1, -2,  2,  -3,  3,  -4,  4,  -5,  5,  -6,  6,  -7,  7,  -8,
    8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16,
};

pub inline fn expOf(comptime dtype: frame.KvDtype, word: u16) u8 {
    return switch (dtype) {
        .bf16 => @truncate(word >> 7),
        .fp16 => @truncate((word >> 10) & 0x1f),
    };
}

pub inline fn readWord(raw: []const u8, i: usize) u16 {
    return std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
}

pub inline fn writeWord(page: []u8, i: usize, word: u16) void {
    std.mem.writeInt(u16, page[2 * i ..][0..2], word, .little);
}

inline fn packSmWord(
    comptime dtype: frame.KvDtype,
    comptime sign_mode: SignMode,
    word: u16,
    stored_mant_bits: u4,
    mant_shift: u4,
) u16 {
    const mant_mask: u16 = if (dtype == .bf16) 0x007f else 0x03ff;
    const shifted: u16 = (word & mant_mask) >> mant_shift;
    return switch (sign_mode) {
        .mixed => ((word >> 15) << stored_mant_bits) | shifted,
        .all_pos, .all_neg => shifted,
    };
}

inline fn assembleWord(
    comptime dtype: frame.KvDtype,
    comptime sign_mode: SignMode,
    exp: u8,
    sm_val: u16,
    stored_mant_bits: u4,
    mant_shift: u4,
    sm_mant_mask: u16,
) u16 {
    const sign: u16 = switch (sign_mode) {
        .mixed => sm_val >> stored_mant_bits,
        .all_pos => 0,
        .all_neg => 1,
    };
    const mant: u16 = switch (sign_mode) {
        .mixed => (sm_val & sm_mant_mask) << mant_shift,
        .all_pos, .all_neg => sm_val << mant_shift,
    };
    return switch (dtype) {
        .bf16 => (sign << 15) | (@as(u16, exp) << 7) | (mant & 0x007f),
        .fp16 => (sign << 15) | (@as(u16, exp & 0x1f) << 10) | (mant & 0x03ff),
    };
}

pub fn BitWriter(comptime is_output: bool) type {
    const Slice = if (is_output) []u8 else []const u8;
    return struct {
        dst: Slice,
        at: usize = 0,
        acc: u64 = 0,
        bits: u7 = 0,

        pub inline fn putByte(self: *@This(), byte: u8) bool {
            if (self.at == self.dst.len) return false;
            if (is_output) {
                self.dst[self.at] = byte;
            } else if (self.dst[self.at] != byte) {
                return false;
            }
            self.at += 1;
            return true;
        }

        pub inline fn writeBitsTail(self: *@This(), val: u16, nbits: u5) bool {
            self.acc = (self.acc << @intCast(nbits)) | @as(u64, val);
            self.bits += nbits;
            while (self.bits >= 8) {
                self.bits -= 8;
                if (!self.putByte(@truncate(self.acc >> @intCast(self.bits)))) return false;
            }
            return true;
        }

        pub fn flushZeroPad(self: *@This()) bool {
            while (self.bits >= 8) {
                self.bits -= 8;
                if (!self.putByte(@truncate(self.acc >> @intCast(self.bits)))) return false;
            }
            if (self.bits > 0) {
                const shift: u3 = @intCast(8 - self.bits);
                const mask: u64 = (@as(u64, 1) << @intCast(self.bits)) - 1;
                if (!self.putByte(@truncate((self.acc & mask) << shift))) return false;
                self.bits = 0;
            }
            self.acc = 0;
            return true;
        }
    };
}

pub fn encodeExps(
    comptime is_output: bool,
    comptime dtype: frame.KvDtype,
    raw: []const u8,
    p: *const Plan,
    w: *BitWriter(is_output),
    limit: usize,
) bool {
    const count = raw.len / 2;
    const dst = w.dst;
    var at = w.at;
    var acc: u64 = w.acc;
    var bits: u7 = w.bits;
    var mismatch: u32 = 0;
    var i: usize = 0;
    // Two symbols add at most 24 bits to bits <= 31 (total <= 55 < 64), flushing one u32 when bits >= 32.
    while (i + 4 <= count and at + 8 <= limit) : (i += 4) {
        const chunk = std.mem.readInt(u64, raw[2 * i ..][0..8], .little);
        inline for (0..2) |half| {
            inline for (0..2) |k| {
                const exp = expOf(dtype, @truncate(chunk >> @intCast((half * 2 + k) * 16)));
                const len = p.sym_len[exp];
                acc = (acc << @intCast(len)) | @as(u64, p.sym_code[exp]);
                bits += len;
            }
            if (bits >= 32) {
                bits -= 32;
                const word: u32 = @truncate(acc >> @intCast(bits));
                if (is_output) {
                    std.mem.writeInt(u32, dst[at..][0..4], word, .big);
                } else {
                    mismatch |= std.mem.readInt(u32, dst[at..][0..4], .big) ^ word;
                }
                at += 4;
            }
        }
    }
    w.at = at;
    w.acc = acc;
    w.bits = bits;
    if (!is_output and mismatch != 0) return false;
    while (i < count) : (i += 1) {
        const exp = expOf(dtype, readWord(raw, i));
        if (!w.writeBitsTail(p.sym_code[exp], p.sym_len[exp])) return false;
    }
    return w.flushZeroPad();
}

pub fn encodeSm(
    comptime is_output: bool,
    comptime dtype: frame.KvDtype,
    comptime sign_mode: SignMode,
    raw: []const u8,
    p: *const Plan,
    w: *BitWriter(is_output),
    sm_bits: u5,
    limit: usize,
) bool {
    const count = raw.len / 2;
    if (sm_bits == 8) {
        if (w.dst.len - w.at < count) return false;
        const dst_sm = w.dst[w.at..][0..count];
        var i: usize = 0;
        if (dtype == .bf16 and sign_mode == .mixed) {
            const mask_hi: @Vector(16, u8) = @splat(0x80);
            const mask_lo: @Vector(16, u8) = @splat(0x7f);
            while (i + 16 <= count) : (i += 16) {
                const in_v: @Vector(32, u8) = raw[2 * i ..][0..32].*;
                const lo_v = @shuffle(u8, in_v, undefined, deinterleave_lo);
                const hi_v = @shuffle(u8, in_v, undefined, deinterleave_hi);
                const sm_v = (hi_v & mask_hi) | (lo_v & mask_lo);
                if (is_output) {
                    dst_sm[i..][0..16].* = sm_v;
                } else {
                    const exp_v: @Vector(16, u8) = dst_sm[i..][0..16].*;
                    if (!@reduce(.And, sm_v == exp_v)) return false;
                }
            }
        } else {
            var mismatch: u32 = 0;
            while (i + 4 <= count) : (i += 4) {
                const chunk = std.mem.readInt(u64, raw[2 * i ..][0..8], .little);
                var packed4: u32 = 0;
                inline for (0..4) |k| {
                    const word: u16 = @truncate(chunk >> @intCast(k * 16));
                    const b: u32 = @as(u8, @truncate(packSmWord(dtype, sign_mode, word, p.stored_mant_bits, p.mant_shift)));
                    packed4 |= b << @intCast(k * 8);
                }
                if (is_output) {
                    std.mem.writeInt(u32, dst_sm[i..][0..4], packed4, .little);
                } else {
                    mismatch |= std.mem.readInt(u32, dst_sm[i..][0..4], .little) ^ packed4;
                }
            }
            if (!is_output and mismatch != 0) return false;
        }
        while (i < count) : (i += 1) {
            const byte: u8 = @truncate(packSmWord(dtype, sign_mode, readWord(raw, i), p.stored_mant_bits, p.mant_shift));
            if (is_output) {
                dst_sm[i] = byte;
            } else if (dst_sm[i] != byte) {
                return false;
            }
        }
        w.at += count;
        return true;
    }
    const dst = w.dst;
    var at = w.at;
    var acc: u64 = w.acc;
    var bits: u7 = w.bits;
    var mismatch: u32 = 0;
    var i: usize = 0;
    const sm_shift: u6 = @intCast(sm_bits);
    while (i + 4 <= count and at + 8 <= limit) : (i += 4) {
        const chunk = std.mem.readInt(u64, raw[2 * i ..][0..8], .little);
        inline for (0..2) |half| {
            inline for (0..2) |k| {
                const word: u16 = @truncate(chunk >> @intCast((half * 2 + k) * 16));
                const sm = packSmWord(dtype, sign_mode, word, p.stored_mant_bits, p.mant_shift);
                acc = (acc << sm_shift) | @as(u64, sm);
                bits += sm_bits;
            }
            if (bits >= 32) {
                bits -= 32;
                const word: u32 = @truncate(acc >> @intCast(bits));
                if (is_output) {
                    std.mem.writeInt(u32, dst[at..][0..4], word, .big);
                } else {
                    mismatch |= std.mem.readInt(u32, dst[at..][0..4], .big) ^ word;
                }
                at += 4;
            }
        }
    }
    w.at = at;
    w.acc = acc;
    w.bits = bits;
    if (!is_output and mismatch != 0) return false;
    while (i < count) : (i += 1) {
        const sm = packSmWord(dtype, sign_mode, readWord(raw, i), p.stored_mant_bits, p.mant_shift);
        if (!w.writeBitsTail(sm, sm_bits)) return false;
    }
    return w.flushZeroPad();
}

inline fn peekBitsTail(src: []const u8, byte_pos: usize, bit_off: u3) u64 {
    if (byte_pos + 8 <= src.len) return std.mem.readInt(u64, src[byte_pos..][0..8], .big) << bit_off;
    var b: u64 = 0;
    var shift: u6 = 56;
    for (src[byte_pos..]) |byte| {
        b |= @as(u64, byte) << shift;
        shift -%= 8;
    }
    return b << bit_off;
}

fn alignAndVerifyZeroPad(payload: []const u8, bit_pos: usize) Error!usize {
    const pad_rem = bit_pos & 7;
    if (pad_rem == 0) return bit_pos >> 3;
    const rem_bits: u3 = @intCast(8 - pad_rem);
    const mask: u8 = (@as(u8, 1) << rem_bits) - 1;
    if ((payload[bit_pos >> 3] & mask) != 0) return error.NonCanonicalPayload;
    return (bit_pos >> 3) + 1;
}

pub fn decodeExps(
    payload: []const u8,
    at_in: usize,
    page: []u8,
    count: usize,
    bl_count: *const [max_code_bits + 1]u16,
    ordered_syms: *const [256]u8,
    max_len: u4,
) Error!usize {
    var lut1: [kraft_target]u16 = undefined;
    var bit_pos: usize = at_in * 8;
    var i: usize = 0;

    if (count >= 4096) {
        var slot: usize = 0;
        var sym_i: usize = 0;
        for (1..max_code_bits + 1) |bits| {
            const span = @as(usize, 1) << @intCast(max_code_bits - bits);
            const len_hi: u16 = @as(u16, @intCast(bits)) << 8;
            for (0..bl_count[bits]) |_| {
                @memset(lut1[slot..][0..span], len_hi | ordered_syms[sym_i]);
                slot += span;
                sym_i += 1;
            }
        }
        // Pack up to three consecutive canonical symbols whose combined bit length fits in 12 bits.
        var lut3: [kraft_target]u32 = undefined;
        for (0..kraft_target) |idx| {
            const e0 = lut1[idx];
            const l0: u5 = @intCast(e0 >> 8);
            const s0: u32 = @as(u8, @truncate(e0));
            var entry: u32 = (@as(u32, 1) << 28) | (@as(u32, l0) << 24) | s0;
            if (l0 < max_code_bits) {
                const e1 = lut1[(idx << @intCast(l0)) & (kraft_target - 1)];
                const l01: u5 = l0 + @as(u5, @intCast(e1 >> 8));
                if (l01 <= max_code_bits) {
                    const s1: u32 = @as(u8, @truncate(e1));
                    entry = (@as(u32, 2) << 28) | (@as(u32, l01) << 24) | (s1 << 8) | s0;
                    if (l01 < max_code_bits) {
                        const e2 = lut1[(idx << @intCast(l01)) & (kraft_target - 1)];
                        const l012: u5 = l01 + @as(u5, @intCast(e2 >> 8));
                        if (l012 <= max_code_bits) {
                            const s2: u32 = @as(u8, @truncate(e2));
                            entry = (@as(u32, 3) << 28) | (@as(u32, l012) << 24) | (s2 << 16) | (s1 << 8) | s0;
                        }
                    }
                }
            }
            lut3[idx] = entry;
        }
        while (i + 13 <= count and (bit_pos >> 3) + 8 <= payload.len) {
            var b = std.mem.readInt(u64, payload[bit_pos >> 3 ..][0..8], .big) << @intCast(bit_pos & 7);
            var consumed: usize = 0;
            inline for (0..4) |_| {
                const e = lut3[@intCast(b >> 52)];
                std.mem.writeInt(u32, page[count + i ..][0..4], e, .little);
                i += @intCast(e >> 28);
                const len: u6 = @intCast((e >> 24) & 0x0f);
                b <<= len;
                consumed += len;
            }
            bit_pos += consumed;
        }
        while (i < count) : (i += 1) {
            const byte_pos = bit_pos >> 3;
            if (byte_pos >= payload.len) return error.TruncatedPayload;
            const avail_bits: usize = (payload.len - byte_pos) * 8 - (bit_pos & 7);
            const b = peekBitsTail(payload, byte_pos, @intCast(bit_pos & 7));
            const entry = lut1[@intCast(b >> 52)];
            const len: usize = entry >> 8;
            if (len > avail_bits) return error.TruncatedPayload;
            page[count + i] = @truncate(entry);
            bit_pos += len;
        }
        return alignAndVerifyZeroPad(payload, bit_pos);
    }

    const rshift: u6 = @intCast(64 - @as(u7, max_len));
    var slot: usize = 0;
    var sym_i: usize = 0;
    for (1..@as(usize, max_len) + 1) |bits| {
        const span = @as(usize, 1) << @intCast(max_len - bits);
        const len_hi: u16 = @as(u16, @intCast(bits)) << 8;
        for (0..bl_count[bits]) |_| {
            @memset(lut1[slot..][0..span], len_hi | ordered_syms[sym_i]);
            slot += span;
            sym_i += 1;
        }
    }
    while (i + 4 <= count and (bit_pos >> 3) + 8 <= payload.len) : (i += 4) {
        var b = std.mem.readInt(u64, payload[bit_pos >> 3 ..][0..8], .big) << @intCast(bit_pos & 7);
        var consumed: usize = 0;
        inline for (0..4) |k| {
            const entry = lut1[@intCast(b >> rshift)];
            page[count + i + k] = @truncate(entry);
            const len: u6 = @intCast(entry >> 8);
            b <<= len;
            consumed += len;
        }
        bit_pos += consumed;
    }
    while (i < count) : (i += 1) {
        const byte_pos = bit_pos >> 3;
        if (byte_pos >= payload.len) return error.TruncatedPayload;
        const avail_bits: usize = (payload.len - byte_pos) * 8 - (bit_pos & 7);
        const b = peekBitsTail(payload, byte_pos, @intCast(bit_pos & 7));
        const entry = lut1[@intCast(b >> rshift)];
        const len: usize = entry >> 8;
        if (len > avail_bits) return error.TruncatedPayload;
        page[count + i] = @truncate(entry);
        bit_pos += len;
    }
    return alignAndVerifyZeroPad(payload, bit_pos);
}

pub fn decodeSmBits(
    comptime dtype: frame.KvDtype,
    comptime sign_mode: SignMode,
    payload: []const u8,
    at_in: usize,
    page: []u8,
    count: usize,
    stored_mant: u4,
    mant_shift: u4,
    sm_bits: u5,
) Error!usize {
    const sm_mant_mask: u16 = (@as(u16, 1) << stored_mant) - 1;
    if (sm_bits == 0) {
        for (0..count) |i| writeWord(page, i, assembleWord(dtype, sign_mode, page[count + i], 0, stored_mant, mant_shift, sm_mant_mask));
        return at_in;
    }
    if (sm_bits == 8) {
        if (payload.len - at_in < count) return error.TruncatedPayload;
        const sm_src = payload[at_in..][0..count];
        var i: usize = 0;
        if (dtype == .bf16 and sign_mode == .mixed) {
            const mask_hi: @Vector(16, u8) = @splat(0x80);
            const mask_lo: @Vector(16, u8) = @splat(0x7f);
            while (i + 16 <= count) : (i += 16) {
                const exp_v: @Vector(16, u8) = page[count + i ..][0..16].*;
                const sm_v: @Vector(16, u8) = sm_src[i..][0..16].*;
                const lo_v = (exp_v << @as(@Vector(16, u3), @splat(7))) | (sm_v & mask_lo);
                const hi_v = (sm_v & mask_hi) | (exp_v >> @as(@Vector(16, u3), @splat(1)));
                page[2 * i ..][0..32].* = @shuffle(u8, lo_v, hi_v, interleave_pairs);
            }
        } else {
            while (i + 4 <= count) : (i += 4) {
                const exp4 = std.mem.readInt(u32, page[count + i ..][0..4], .little);
                const sms = std.mem.readInt(u32, sm_src[i..][0..4], .little);
                var out4: u64 = 0;
                inline for (0..4) |k| {
                    const exp: u8 = @truncate(exp4 >> @intCast(k * 8));
                    const sm_b: u16 = @as(u8, @truncate(sms >> @intCast(k * 8)));
                    const w: u64 = assembleWord(dtype, sign_mode, exp, sm_b, stored_mant, mant_shift, sm_mant_mask);
                    out4 |= w << @intCast(k * 16);
                }
                std.mem.writeInt(u64, page[2 * i ..][0..8], out4, .little);
            }
        }
        while (i < count) : (i += 1) {
            writeWord(page, i, assembleWord(dtype, sign_mode, page[count + i], sm_src[i], stored_mant, mant_shift, sm_mant_mask));
        }
        return at_in + count;
    }
    var bit_pos: usize = at_in * 8;
    const rshift: u6 = @intCast(64 - @as(u7, sm_bits));
    const lshift: u6 = @intCast(sm_bits);
    var i: usize = 0;
    if (dtype == .fp16 and sign_mode == .mixed and mant_shift == 0) {
        while (i + 4 <= count and (bit_pos >> 3) + 8 <= payload.len) : (i += 4) {
            const b = std.mem.readInt(u64, payload[bit_pos >> 3 ..][0..8], .big) << @intCast(bit_pos & 7);
            const exp4 = std.mem.readInt(u32, page[count + i ..][0..4], .little);
            var out4: u64 = 0;
            inline for (0..4) |k| {
                const sm_raw: u16 = @intCast((b >> @intCast(64 - (k + 1) * 11)) & 0x7ff);
                const exp: u16 = @as(u8, @truncate(exp4 >> @intCast(k * 8)));
                const w: u64 = ((sm_raw & 0x400) << 5) | (exp << 10) | (sm_raw & 0x3ff);
                out4 |= w << @intCast(k * 16);
            }
            std.mem.writeInt(u64, page[2 * i ..][0..8], out4, .little);
            bit_pos += 44;
        }
    } else {
        while (i + 4 <= count and (bit_pos >> 3) + 8 <= payload.len) : (i += 4) {
            var b = std.mem.readInt(u64, payload[bit_pos >> 3 ..][0..8], .big) << @intCast(bit_pos & 7);
            const exp4 = std.mem.readInt(u32, page[count + i ..][0..4], .little);
            var out4: u64 = 0;
            inline for (0..4) |k| {
                const sm_raw: u16 = @intCast(b >> rshift);
                b <<= lshift;
                const exp: u8 = @truncate(exp4 >> @intCast(k * 8));
                const w: u64 = assembleWord(dtype, sign_mode, exp, sm_raw, stored_mant, mant_shift, sm_mant_mask);
                out4 |= w << @intCast(k * 16);
            }
            std.mem.writeInt(u64, page[2 * i ..][0..8], out4, .little);
            bit_pos += 4 * @as(usize, sm_bits);
        }
    }
    while (i < count) : (i += 1) {
        const byte_pos = bit_pos >> 3;
        if (byte_pos >= payload.len) return error.TruncatedPayload;
        const avail_bits: usize = (payload.len - byte_pos) * 8 - (bit_pos & 7);
        if (sm_bits > avail_bits) return error.TruncatedPayload;
        const b = peekBitsTail(payload, byte_pos, @intCast(bit_pos & 7));
        const sm_raw: u16 = @intCast(b >> rshift);
        writeWord(page, i, assembleWord(dtype, sign_mode, page[count + i], sm_raw, stored_mant, mant_shift, sm_mant_mask));
        bit_pos += sm_bits;
    }
    return alignAndVerifyZeroPad(payload, bit_pos);
}
