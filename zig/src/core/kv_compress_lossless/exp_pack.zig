const std = @import("std");
const frame = @import("frame.zig");
const bits_io = @import("exp_pack_bits.zig");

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

fn smBitWidth(sign_mode: SignMode, stored_mant_bits: u4) u5 {
    const sign_bits: u5 = if (sign_mode == .mixed) 1 else 0;
    return sign_bits + @as(u5, stored_mant_bits);
}

fn scanStats(comptime dtype: frame.KvDtype, raw: []const u8, hist: *[256]u32) struct { sign_mode: SignMode, mant_or: u16 } {
    const count = raw.len / 2;
    const alpha = comptime alphabetSize(dtype);
    const mant_mask: u16 = if (dtype == .bf16) 0x007f else 0x03ff;
    var h0: [alpha]u32 = @splat(0);
    var h1: [alpha]u32 = @splat(0);
    var h2: [alpha]u32 = @splat(0);
    var h3: [alpha]u32 = @splat(0);
    var or_all: u16 = 0;
    var and_all: u16 = 0xffff;
    var i: usize = 0;
    while (i + 4 <= count) : (i += 4) {
        const chunk = std.mem.readInt(u64, raw[2 * i ..][0..8], .little);
        const w0: u16 = @truncate(chunk);
        const w1: u16 = @truncate(chunk >> 16);
        const w2: u16 = @truncate(chunk >> 32);
        const w3: u16 = @truncate(chunk >> 48);
        or_all |= w0 | w1 | w2 | w3;
        and_all &= w0 & w1 & w2 & w3;
        h0[bits_io.expOf(dtype, w0)] += 1;
        h1[bits_io.expOf(dtype, w1)] += 1;
        h2[bits_io.expOf(dtype, w2)] += 1;
        h3[bits_io.expOf(dtype, w3)] += 1;
    }
    while (i < count) : (i += 1) {
        const w = bits_io.readWord(raw, i);
        or_all |= w;
        and_all &= w;
        h0[bits_io.expOf(dtype, w)] += 1;
    }
    for (0..alpha) |s| hist[s] = h0[s] + h1[s] + h2[s] + h3[s];
    const saw_neg = count > 0 and (or_all & 0x8000) != 0;
    const saw_pos = count > 0 and (and_all & 0x8000) == 0;
    const sign_mode: SignMode = if (saw_pos and saw_neg) .mixed else if (saw_neg) .all_neg else .all_pos;
    return .{ .sign_mode = sign_mode, .mant_or = or_all & mant_mask };
}

// Builds a deterministic length-limited (<=12-bit) canonical exponent prefix plan without allocation.
pub fn plan(raw: []const u8, dtype: frame.KvDtype) Plan {
    const count = raw.len / 2;
    const full_mant = fullMantBits(dtype);
    const alpha = alphabetSize(dtype);
    var hist: [256]u32 = @splat(0);
    const stats = switch (dtype) {
        .bf16 => scanStats(.bf16, raw, &hist),
        .fp16 => scanStats(.fp16, raw, &hist),
    };
    const sign_mode = stats.sign_mode;
    const mant_shift: u4 = if (stats.mant_or == 0) full_mant else @intCast(@ctz(stats.mant_or));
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

fn encodeImpl(comptime is_output: bool, comptime dtype: frame.KvDtype, raw: []const u8, p: *const Plan, dst: if (is_output) []u8 else []const u8) bool {
    const n: usize = p.num_syms;
    const limit = @min(dst.len, p.payload_len);
    var w: bits_io.BitWriter(is_output) = .{ .dst = dst };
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
        if (!bits_io.encodeExps(is_output, dtype, raw, p, &w, limit)) return false;
    }
    const sm_bits = smBitWidth(p.sign_mode, p.stored_mant_bits);
    if (sm_bits > 0) {
        const ok = switch (p.sign_mode) {
            .mixed => bits_io.encodeSm(is_output, dtype, .mixed, raw, p, &w, sm_bits, limit),
            .all_pos => bits_io.encodeSm(is_output, dtype, .all_pos, raw, p, &w, sm_bits, limit),
            .all_neg => bits_io.encodeSm(is_output, dtype, .all_neg, raw, p, &w, sm_bits, limit),
        };
        if (!ok) return false;
    }
    return w.at == p.payload_len;
}

pub fn encode(raw: []const u8, dtype: frame.KvDtype, p: *const Plan, target: Target) bool {
    return switch (target) {
        .output => |out| switch (dtype) {
            .bf16 => encodeImpl(true, .bf16, raw, p, out),
            .fp16 => encodeImpl(true, .fp16, raw, p, out),
        },
        .expected => |exp| switch (dtype) {
            .bf16 => encodeImpl(false, .bf16, raw, p, exp),
            .fp16 => encodeImpl(false, .fp16, raw, p, exp),
        },
    };
}

fn dispatchDecodeSm(comptime dtype: frame.KvDtype, sign_mode: SignMode, payload: []const u8, at_in: usize, page: []u8, count: usize, stored_mant: u4, mant_shift: u4, sm_bits: u5) Error!usize {
    return switch (sign_mode) {
        .mixed => bits_io.decodeSmBits(dtype, .mixed, payload, at_in, page, count, stored_mant, mant_shift, sm_bits),
        .all_pos => bits_io.decodeSmBits(dtype, .all_pos, payload, at_in, page, count, stored_mant, mant_shift, sm_bits),
        .all_neg => bits_io.decodeSmBits(dtype, .all_neg, payload, at_in, page, count, stored_mant, mant_shift, sm_bits),
    };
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
        var max_len: u4 = 0;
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
            if (l > max_len) max_len = l;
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
        at = try bits_io.decodeExps(payload, at, page, count, &bl_count, &ordered_syms, max_len);
    }

    const sm_bits = smBitWidth(sign_mode, stored_mant);
    at = switch (dtype) {
        .bf16 => try dispatchDecodeSm(.bf16, sign_mode, payload, at, page, count, stored_mant, mant_shift, sm_bits),
        .fp16 => try dispatchDecodeSm(.fp16, sign_mode, payload, at, page, count, stored_mant, mant_shift, sm_bits),
    };
    if (at != payload.len) return error.TrailingPayload;
}
