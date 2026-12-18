const std = @import("std");
const frame = @import("frame.zig");

pub const max_code_bits: u4 = 12;
const kraft_target: u32 = @as(u32, 1) << max_code_bits;
const no_parent: u16 = 0xffff;

pub const Error = error{
    TruncatedPayload,
    TrailingPayload,
    InvalidExpTable,
    NonCanonicalPayload,
};

pub const SignMode = enum(u2) {
    mixed = 0,
    all_pos = 1,
    all_neg = 2,
};

pub const Target = union(enum) {
    output: []u8,
    expected: []const u8,
};

pub const Plan = struct {
    flags: u8,
    sign_mode: SignMode,
    mant_shift: u4,
    stored_mant_bits: u4,
    num_syms: u16,
    syms: [256]u8,
    lens: [256]u4,
    sym_len: [256]u4,
    sym_code: [256]u16,
    payload_len: usize,
};

const Node = struct {
    weight: u64,
    parent: u16,
    active: bool,
};

const Parts = struct {
    sign: u1,
    exp: u8,
    mant: u16,
};

fn fullMantBits(dtype: frame.KvDtype) u4 {
    return switch (dtype) {
        .bf16 => 7,
        .fp16 => 10,
    };
}

fn alphabetSize(dtype: frame.KvDtype) usize {
    return switch (dtype) {
        .bf16 => 256,
        .fp16 => 32,
    };
}

fn splitWord(word: u16, dtype: frame.KvDtype) Parts {
    return switch (dtype) {
        .bf16 => .{
            .sign = @truncate(word >> 15),
            .exp = @truncate(word >> 7),
            .mant = word & 0x007f,
        },
        .fp16 => .{
            .sign = @truncate(word >> 15),
            .exp = @truncate((word >> 10) & 0x1f),
            .mant = word & 0x03ff,
        },
    };
}

fn joinWord(sign: u1, exp: u8, mant: u16, dtype: frame.KvDtype) u16 {
    return switch (dtype) {
        .bf16 => (@as(u16, sign) << 15) | (@as(u16, exp) << 7) | (mant & 0x007f),
        .fp16 => (@as(u16, sign) << 15) | (@as(u16, exp & 0x1f) << 10) | (mant & 0x03ff),
    };
}

fn readWord(raw: []const u8, i: usize) u16 {
    return std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
}

fn writeWord(page: []u8, i: usize, word: u16) void {
    std.mem.writeInt(u16, page[2 * i ..][0..2], word, .little);
}

fn packSm(sign: u1, mant: u16, sign_mode: SignMode, stored_mant_bits: u4, mant_shift: u4) u16 {
    const shifted: u16 = mant >> mant_shift;
    return switch (sign_mode) {
        .mixed => (@as(u16, sign) << stored_mant_bits) | shifted,
        .all_pos, .all_neg => shifted,
    };
}

fn unpackSm(sm_val: u16, sign_mode: SignMode, stored_mant_bits: u4, mant_shift: u4) struct { sign: u1, mant: u16 } {
    return switch (sign_mode) {
        .mixed => .{
            .sign = @truncate(sm_val >> stored_mant_bits),
            .mant = (sm_val & ((@as(u16, 1) << stored_mant_bits) - 1)) << mant_shift,
        },
        .all_pos => .{ .sign = 0, .mant = sm_val << mant_shift },
        .all_neg => .{ .sign = 1, .mant = sm_val << mant_shift },
    };
}

fn smBitWidth(sign_mode: SignMode, stored_mant_bits: u4) u5 {
    const sign_bits: u5 = if (sign_mode == .mixed) 1 else 0;
    return sign_bits + @as(u5, stored_mant_bits);
}

// Builds a deterministic length-limited (<=12-bit) canonical exponent prefix plan without allocation.
pub fn plan(raw: []const u8, dtype: frame.KvDtype) Plan {
    const count = raw.len / 2;
    const full_mant = fullMantBits(dtype);
    const alpha = alphabetSize(dtype);
    var hist: [256]u32 = @splat(0);
    var mant_or: u16 = 0;
    var saw_pos = false;
    var saw_neg = false;
    for (0..count) |i| {
        const parts = splitWord(readWord(raw, i), dtype);
        hist[parts.exp] += 1;
        mant_or |= parts.mant;
        if (parts.sign == 0) saw_pos = true else saw_neg = true;
    }
    const sign_mode: SignMode = if (saw_pos and saw_neg) .mixed else if (saw_neg) .all_neg else .all_pos;
    const mant_shift: u4 = if (mant_or == 0) full_mant else @intCast(@ctz(mant_or));
    const stored_mant = full_mant - mant_shift;
    const flags: u8 = (@as(u8, @backingInt(sign_mode)) << 4) | @as(u8, mant_shift);

    var out: Plan = .{
        .flags = flags,
        .sign_mode = sign_mode,
        .mant_shift = mant_shift,
        .stored_mant_bits = stored_mant,
        .num_syms = 0,
        .syms = @splat(0),
        .lens = @splat(0),
        .sym_len = @splat(0),
        .sym_code = @splat(0),
        .payload_len = 0,
    };

    var weights: [256]u32 = @splat(0);
    for (0..alpha) |s| {
        if (hist[s] > 0) {
            out.syms[out.num_syms] = @intCast(s);
            weights[out.num_syms] = hist[s];
            out.num_syms += 1;
        }
    }
    const n: usize = out.num_syms;
    if (n >= 2) {
        buildLengthLimitedLengths(weights[0..n], out.syms[0..n], out.lens[0..n]);
        assignCanonicalCodes(out.syms[0..n], out.lens[0..n], &out.sym_len, &out.sym_code);
    }

    var total_exp_bits: usize = 0;
    if (n >= 2) {
        for (0..n) |i| total_exp_bits += @as(usize, weights[i]) * @as(usize, out.lens[i]);
    }
    const table_bytes: usize = if (n == 1) 1 else n + (n + 1) / 2;
    const exp_bytes: usize = (total_exp_bits + 7) / 8;
    const sm_bits: usize = smBitWidth(sign_mode, stored_mant);
    const sm_bytes: usize = (count * sm_bits + 7) / 8;
    out.payload_len = 2 + table_bytes + exp_bytes + sm_bytes;
    return out;
}

fn buildLengthLimitedLengths(weights: []const u32, syms: []const u8, lens: []u4) void {
    const n = weights.len;
    var nodes: [511]Node = undefined;
    for (0..n) |i| nodes[i] = .{ .weight = weights[i], .parent = no_parent, .active = true };

    var total_nodes = n;
    for (0..n - 1) |_| {
        const a = pickMinNode(nodes[0..total_nodes], null);
        const b = pickMinNode(nodes[0..total_nodes], a);
        nodes[a].active = false;
        nodes[b].active = false;
        const p: u16 = @intCast(total_nodes);
        nodes[a].parent = p;
        nodes[b].parent = p;
        nodes[total_nodes] = .{ .weight = nodes[a].weight + nodes[b].weight, .parent = no_parent, .active = true };
        total_nodes += 1;
    }

    var kraft: u32 = 0;
    for (0..n) |i| {
        var depth: u32 = 0;
        var cur: u16 = @intCast(i);
        while (nodes[cur].parent != no_parent) : (cur = nodes[cur].parent) depth += 1;
        lens[i] = @intCast(@min(depth, max_code_bits));
        kraft += @as(u32, 1) << @intCast(max_code_bits - lens[i]);
    }

    while (kraft > kraft_target) {
        var best: usize = 0;
        var found = false;
        for (0..n) |i| {
            if (lens[i] >= max_code_bits) continue;
            if (!found or lens[i] > lens[best] or
                (lens[i] == lens[best] and (weights[i] < weights[best] or
                    (weights[i] == weights[best] and syms[i] > syms[best]))))
            {
                best = i;
                found = true;
            }
        }
        std.debug.assert(found);
        kraft -= @as(u32, 1) << @intCast(max_code_bits - lens[best] - 1);
        lens[best] += 1;
    }

    while (kraft < kraft_target) {
        const deficit = kraft_target - kraft;
        var best: usize = 0;
        var found = false;
        for (0..n) |i| {
            if (lens[i] <= 1) continue;
            const gain = @as(u32, 1) << @intCast(max_code_bits - lens[i]);
            if (gain > deficit) continue;
            if (!found or weights[i] > weights[best] or
                (weights[i] == weights[best] and (lens[i] < lens[best] or
                    (lens[i] == lens[best] and syms[i] < syms[best]))))
            {
                best = i;
                found = true;
            }
        }
        std.debug.assert(found);
        kraft += @as(u32, 1) << @intCast(max_code_bits - lens[best]);
        lens[best] -= 1;
    }
    std.debug.assert(kraft == kraft_target);
}

fn pickMinNode(nodes: []const Node, exclude: ?usize) usize {
    var best: usize = 0;
    var found = false;
    for (nodes, 0..) |node, i| {
        if (!node.active) continue;
        if (exclude) |ex| if (i == ex) continue;
        if (!found or node.weight < nodes[best].weight) {
            best = i;
            found = true;
        }
    }
    std.debug.assert(found);
    return best;
}

fn assignCanonicalCodes(syms: []const u8, lens: []const u4, sym_len: *[256]u4, sym_code: *[256]u16) void {
    var bl_count: [max_code_bits + 1]u16 = @splat(0);
    for (lens) |l| bl_count[l] += 1;
    var next_code: [max_code_bits + 1]u16 = @splat(0);
    var code: u16 = 0;
    for (1..max_code_bits + 1) |bits| {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (syms, lens) |s, l| {
        sym_len[s] = l;
        sym_code[s] = next_code[l];
        next_code[l] += 1;
    }
}

const BitWriter = struct {
    target: Target,
    at: usize = 0,
    acc: u32 = 0,
    bits: u6 = 0,

    fn putByte(self: *BitWriter, byte: u8) bool {
        switch (self.target) {
            .output => |out| {
                if (self.at == out.len) return false;
                out[self.at] = byte;
            },
            .expected => |exp| {
                if (self.at == exp.len or exp[self.at] != byte) return false;
            },
        }
        self.at += 1;
        return true;
    }

    fn writeBits(self: *BitWriter, val: u16, nbits: u5) bool {
        if (nbits == 0) return true;
        const mask: u32 = (@as(u32, 1) << nbits) - 1;
        self.acc = (self.acc << nbits) | (@as(u32, val) & mask);
        self.bits += nbits;
        while (self.bits >= 8) {
            self.bits -= 8;
            const shift: u5 = @intCast(self.bits);
            const byte: u8 = @truncate(self.acc >> shift);
            if (!self.putByte(byte)) return false;
            self.acc &= (@as(u32, 1) << shift) - 1;
        }
        return true;
    }

    fn flushZeroPad(self: *BitWriter) bool {
        if (self.bits == 0) return true;
        const shift: u3 = @intCast(8 - self.bits);
        const byte: u8 = @truncate(self.acc << shift);
        self.bits = 0;
        self.acc = 0;
        return self.putByte(byte);
    }
};

const BitReader = struct {
    src: []const u8,
    at: usize,
    bit_pos: u4 = 0,

    fn readBit(self: *BitReader) Error!u1 {
        if (self.at >= self.src.len) return error.TruncatedPayload;
        const shift: u3 = @intCast(7 - self.bit_pos);
        const bit: u1 = @truncate(self.src[self.at] >> shift);
        self.bit_pos += 1;
        if (self.bit_pos == 8) {
            self.bit_pos = 0;
            self.at += 1;
        }
        return bit;
    }

    fn readBits(self: *BitReader, nbits: u5) Error!u16 {
        var val: u16 = 0;
        var i: u5 = 0;
        while (i < nbits) : (i += 1) val = (val << 1) | @as(u16, try self.readBit());
        return val;
    }

    fn alignAndVerifyZeroPad(self: *BitReader) Error!void {
        if (self.bit_pos == 0) return;
        const rem: u3 = @intCast(8 - self.bit_pos);
        const mask: u8 = (@as(u8, 1) << rem) - 1;
        if ((self.src[self.at] & mask) != 0) return error.NonCanonicalPayload;
        self.bit_pos = 0;
        self.at += 1;
    }
};

pub fn encode(raw: []const u8, dtype: frame.KvDtype, p: *const Plan, target: Target) bool {
    const count = raw.len / 2;
    const n: usize = p.num_syms;
    var w: BitWriter = .{ .target = target };
    if (!w.putByte(p.flags) or !w.putByte(@intCast(n - 1))) return false;
    if (n == 1) {
        if (!w.putByte(p.syms[0])) return false;
    } else {
        for (0..n) |i| if (!w.putByte(p.syms[i])) return false;
        const nibbles = (n + 1) / 2;
        for (0..nibbles) |b| {
            const lo: u8 = p.lens[2 * b];
            const hi: u8 = if (2 * b + 1 < n) p.lens[2 * b + 1] else 0;
            if (!w.putByte(lo | (hi << 4))) return false;
        }
        for (0..count) |i| {
            const exp = splitWord(readWord(raw, i), dtype).exp;
            if (!w.writeBits(p.sym_code[exp], p.sym_len[exp])) return false;
        }
        if (!w.flushZeroPad()) return false;
    }

    const sm_bits = smBitWidth(p.sign_mode, p.stored_mant_bits);
    if (sm_bits == 8) {
        for (0..count) |i| {
            const parts = splitWord(readWord(raw, i), dtype);
            const sm = packSm(parts.sign, parts.mant, p.sign_mode, p.stored_mant_bits, p.mant_shift);
            if (!w.putByte(@truncate(sm))) return false;
        }
    } else if (sm_bits > 0) {
        for (0..count) |i| {
            const parts = splitWord(readWord(raw, i), dtype);
            const sm = packSm(parts.sign, parts.mant, p.sign_mode, p.stored_mant_bits, p.mant_shift);
            if (!w.writeBits(sm, sm_bits)) return false;
        }
        if (!w.flushZeroPad()) return false;
    }
    return w.at == p.payload_len;
}

pub fn decode(payload: []const u8, dtype: frame.KvDtype, page: []u8) Error!void {
    if (payload.len < 2) return error.TruncatedPayload;
    const flags = payload[0];
    if ((flags & 0xc0) != 0) return error.InvalidExpTable;
    const sign_mode = std.enums.fromInt(SignMode, @as(u2, @truncate(flags >> 4))) orelse
        return error.InvalidExpTable;
    const mant_shift: u4 = @truncate(flags & 0x0f);
    const full_mant = fullMantBits(dtype);
    if (mant_shift > full_mant) return error.InvalidExpTable;
    const stored_mant = full_mant - mant_shift;

    const alpha = alphabetSize(dtype);
    const num_syms: usize = @as(usize, payload[1]) + 1;
    if (num_syms > alpha) return error.InvalidExpTable;

    const count = page.len / 2;
    var at: usize = 2;
    if (num_syms == 1) {
        if (at >= payload.len) return error.TruncatedPayload;
        const single = payload[at];
        at += 1;
        if (single >= alpha) return error.InvalidExpTable;
        @memset(page[count .. 2 * count], single);
    } else {
        const nibbles = (num_syms + 1) / 2;
        if (payload.len - at < num_syms + nibbles) return error.TruncatedPayload;
        var syms: [256]u8 = undefined;
        var lens: [256]u4 = undefined;
        var bl_count: [max_code_bits + 1]u16 = @splat(0);
        var kraft: u32 = 0;
        const len_start = at + num_syms;
        for (0..num_syms) |i| {
            const s = payload[at + i];
            if (s >= alpha) return error.InvalidExpTable;
            if (i > 0 and s <= syms[i - 1]) return error.InvalidExpTable;
            syms[i] = s;
            const packed_byte = payload[len_start + i / 2];
            const l_raw: u8 = if (i % 2 == 0) packed_byte & 0x0f else packed_byte >> 4;
            if (l_raw == 0 or l_raw > max_code_bits) return error.InvalidExpTable;
            const l: u4 = @intCast(l_raw);
            lens[i] = l;
            bl_count[l] += 1;
            kraft += @as(u32, 1) << @intCast(max_code_bits - l);
        }
        if (num_syms % 2 == 1 and (payload[len_start + nibbles - 1] >> 4) != 0)
            return error.InvalidExpTable;
        if (kraft != kraft_target) return error.InvalidExpTable;
        at = len_start + nibbles;

        var first_idx: [max_code_bits + 1]u16 = @splat(0);
        var offset: u16 = 0;
        for (1..max_code_bits + 1) |bits| {
            first_idx[bits] = offset;
            offset += bl_count[bits];
        }
        var ordered_syms: [256]u8 = undefined;
        var pos = first_idx;
        for (0..num_syms) |i| {
            ordered_syms[pos[lens[i]]] = syms[i];
            pos[lens[i]] += 1;
        }
        var first_code: [max_code_bits + 1]u16 = @splat(0);
        var c: u32 = 0;
        for (1..max_code_bits + 1) |bits| {
            c = (c + bl_count[bits - 1]) << 1;
            first_code[bits] = @intCast(c);
        }

        var reader: BitReader = .{ .src = payload, .at = at };
        for (0..count) |i| {
            var acc: u32 = 0;
            var decoded_sym: ?u8 = null;
            for (1..max_code_bits + 1) |bits| {
                acc = (acc << 1) | @as(u32, try reader.readBit());
                const base: u32 = first_code[bits];
                if (acc >= base and acc - base < bl_count[bits]) {
                    decoded_sym = ordered_syms[first_idx[bits] + @as(usize, @intCast(acc - base))];
                    break;
                }
            }
            page[count + i] = decoded_sym orelse return error.InvalidExpTable;
        }
        try reader.alignAndVerifyZeroPad();
        at = reader.at;
    }

    const sm_bits = smBitWidth(sign_mode, stored_mant);
    if (sm_bits == 0) {
        const sign: u1 = if (sign_mode == .all_neg) 1 else 0;
        for (0..count) |i| writeWord(page, i, joinWord(sign, page[count + i], 0, dtype));
    } else if (sm_bits == 8) {
        if (payload.len - at < count) return error.TruncatedPayload;
        for (0..count) |i| {
            const exp = page[count + i];
            const sm = unpackSm(payload[at + i], sign_mode, stored_mant, mant_shift);
            writeWord(page, i, joinWord(sm.sign, exp, sm.mant, dtype));
        }
        at += count;
    } else {
        var reader: BitReader = .{ .src = payload, .at = at };
        for (0..count) |i| {
            const exp = page[count + i];
            const sm_raw = try reader.readBits(sm_bits);
            const sm = unpackSm(sm_raw, sign_mode, stored_mant, mant_shift);
            writeWord(page, i, joinWord(sm.sign, exp, sm.mant, dtype));
        }
        try reader.alignAndVerifyZeroPad();
        at = reader.at;
    }
    if (at != payload.len) return error.TrailingPayload;
}
