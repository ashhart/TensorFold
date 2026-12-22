//! Bit-exact 0-ULP BF16 ExpPack codec (rotl(1) + 4-stream 10-bit LUT canonical Huffman).
const std = @import("std");

pub const chunk_elems: usize = 65536; // 128 KiB raw BF16 per chunk (L2-resident)
const max_huff_bits: u4 = 10;
const huff_lut_size: usize = @as(usize, 1) << max_huff_bits;
const kraft_target: u32 = @as(u32, 1) << max_huff_bits;
const no_parent: u16 = 0xffff;
const min_huff_elems: usize = 64;
const max_lane_bytes: usize = ((chunk_elems / 4) + 16) * max_huff_bits / 8 + 16;

pub const ChunkMode = enum(u8) {
    raw = 0,
    const_exp = 1,
    huff4 = 2,
};

pub const PairConst = struct { a: []const u16, b: []const u16 };
pub const PairMut = struct { a: []u16, b: []u16 };

pub fn subPairConst(s0: []const u16, s1: []const u16, off: usize, len: usize) PairConst {
    if (len == 0) return .{ .a = &.{}, .b = &.{} };
    if (off >= s0.len) return .{ .a = s1[off - s0.len ..][0..len], .b = &.{} };
    const take0 = @min(len, s0.len - off);
    return .{ .a = s0[off..][0..take0], .b = s1[0 .. len - take0] };
}

pub fn subPairMut(s0: []u16, s1: []u16, off: usize, len: usize) PairMut {
    if (len == 0) return .{ .a = &.{}, .b = &.{} };
    if (off >= s0.len) return .{ .a = s1[off - s0.len ..][0..len], .b = &.{} };
    const take0 = @min(len, s0.len - off);
    return .{ .a = s0[off..][0..take0], .b = s1[0 .. len - take0] };
}

pub fn ringPairConst(base: []const u16, ring_size: u32, row_elems: usize, at: u32, kept: u32) PairConst {
    if (kept == 0) return .{ .a = &.{}, .b = &.{} };
    const mask: u32 = ring_size - 1;
    const start: u32 = at - kept;
    const pos0: usize = start & mask;
    const n0: usize = @min(@as(usize, kept), @as(usize, ring_size) - pos0);
    const n1: usize = @as(usize, kept) - n0;
    return .{
        .a = base[pos0 * row_elems ..][0 .. n0 * row_elems],
        .b = base[0 .. n1 * row_elems],
    };
}

pub fn ringPairMut(base: []u16, ring_size: u32, row_elems: usize, at: u32, kept: u32) PairMut {
    if (kept == 0) return .{ .a = &.{}, .b = &.{} };
    const mask: u32 = ring_size - 1;
    const start: u32 = at - kept;
    const pos0: usize = start & mask;
    const n0: usize = @min(@as(usize, kept), @as(usize, ring_size) - pos0);
    const n1: usize = @as(usize, kept) - n0;
    return .{
        .a = base[pos0 * row_elems ..][0 .. n0 * row_elems],
        .b = base[0 .. n1 * row_elems],
    };
}

const HuffNode = struct {
    weight: u32,
    parent: u16,
    active: bool,
};

fn pickMinNode(nodes: []const HuffNode, exclude: ?usize) usize {
    var best: usize = 0;
    var found = false;
    for (nodes, 0..) |node, i| {
        if (!node.active) continue;
        if (exclude != null and exclude.? == i) continue;
        if (!found or node.weight < nodes[best].weight) {
            best = i;
            found = true;
        }
    }
    std.debug.assert(found);
    return best;
}

fn buildCodeLengths(weights: []const u32, syms: []const u8, lens: []u4) void {
    const n = weights.len;
    std.debug.assert(n >= 2 and n <= 256);
    var nodes: [511]HuffNode = undefined;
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
        lens[i] = @intCast(@min(depth, max_huff_bits));
        kraft += @as(u32, 1) << @intCast(max_huff_bits - lens[i]);
    }

    while (kraft > kraft_target) {
        var best: usize = 0;
        var found = false;
        for (0..n) |i| {
            if (lens[i] >= max_huff_bits) continue;
            if (!found or lens[i] > lens[best] or
                (lens[i] == lens[best] and (weights[i] < weights[best] or
                    (weights[i] == weights[best] and syms[i] > syms[best]))))
            {
                best = i;
                found = true;
            }
        }
        std.debug.assert(found);
        kraft -= @as(u32, 1) << @intCast(max_huff_bits - lens[best] - 1);
        lens[best] += 1;
    }

    while (kraft < kraft_target) {
        const deficit = kraft_target - kraft;
        var best: usize = 0;
        var found = false;
        for (0..n) |i| {
            if (lens[i] <= 1) continue;
            const gain = @as(u32, 1) << @intCast(max_huff_bits - lens[i]);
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
        kraft += @as(u32, 1) << @intCast(max_huff_bits - lens[best]);
        lens[best] -= 1;
    }
    std.debug.assert(kraft == kraft_target);
}

fn assignCanonicalRevCodes(syms: []const u8, lens: []const u4, sym_len: *[256]u4, sym_rev: *[256]u16) void {
    @memset(sym_len, 0);
    @memset(sym_rev, 0);
    var code: u16 = 0;
    for (1..@as(usize, max_huff_bits) + 1) |bl_usize| {
        const bl: u4 = @intCast(bl_usize);
        for (0..syms.len) |i| {
            if (lens[i] == bl) {
                const rev: u16 = @bitReverse(code) >> @intCast(16 - @as(u5, bl));
                sym_len[syms[i]] = bl;
                sym_rev[syms[i]] = rev;
                code += 1;
            }
        }
        code <<= 1;
    }
}

fn buildDecodeLut(syms: []const u8, lens: []const u4, lut: *[huff_lut_size]u16) !void {
    var kraft: u32 = 0;
    var sym_len: [256]u4 = @splat(0);
    var sym_rev: [256]u16 = @splat(0);
    for (0..syms.len) |i| {
        if (i > 0 and syms[i] <= syms[i - 1]) return error.CorruptSnapshot;
        if (lens[i] == 0 or lens[i] > max_huff_bits) return error.CorruptSnapshot;
        kraft += @as(u32, 1) << @intCast(max_huff_bits - lens[i]);
    }
    if (kraft != kraft_target) return error.CorruptSnapshot;
    assignCanonicalRevCodes(syms, lens, &sym_len, &sym_rev);
    for (0..syms.len) |i| {
        const s = syms[i];
        const bl = sym_len[s];
        const rev = sym_rev[s];
        const entry: u16 = (@as(u16, bl) << 8) | s;
        const step: usize = @as(usize, 1) << bl;
        var idx: usize = rev;
        while (idx < huff_lut_size) : (idx += step) {
            lut[idx] = entry;
        }
    }
}

/// Split BF16 slice into exponent and sign+mantissa planes via rotl(u16, 1) with 4-way histograms.
inline fn splitBf16Slice(src: []const u16, dst_exp: []u8, dst_sm: []u8, hist: *[256]u32) void {
    const Vec16 = @Vector(16, u16);
    var h1: [256]u32 = @splat(0);
    var h2: [256]u32 = @splat(0);
    var h3: [256]u32 = @splat(0);
    var i: usize = 0;
    while (i + 16 <= src.len) : (i += 16) {
        const v: Vec16 = src[i..][0..16].*;
        const rot = (v << @splat(1)) | (v >> @splat(15));
        const ev: @Vector(16, u8) = @truncate(rot >> @splat(8));
        const sv: @Vector(16, u8) = @truncate(rot);
        dst_exp[i..][0..16].* = ev;
        dst_sm[i..][0..16].* = sv;
        const ea: [16]u8 = ev;
        inline for (0..4) |g| {
            hist[ea[g * 4 + 0]] += 1;
            h1[ea[g * 4 + 1]] += 1;
            h2[ea[g * 4 + 2]] += 1;
            h3[ea[g * 4 + 3]] += 1;
        }
    }
    while (i < src.len) : (i += 1) {
        const rot = std.math.rotl(u16, src[i], 1);
        const e: u8 = @truncate(rot >> 8);
        dst_exp[i] = e;
        dst_sm[i] = @truncate(rot);
        hist[e] += 1;
    }
    for (0..256) |b| hist[b] += h1[b] + h2[b] + h3[b];
}

/// Join exponent and sign+mantissa slices back to BF16 via exact rotr(u16, 1) bijection.
inline fn joinBf16Slice(src_exp: []const u8, src_sm: []const u8, dst: []u16) void {
    const Vec16 = @Vector(16, u16);
    var i: usize = 0;
    while (i + 16 <= dst.len) : (i += 16) {
        const ev: @Vector(16, u8) = src_exp[i..][0..16].*;
        const sv: @Vector(16, u8) = src_sm[i..][0..16].*;
        const joined: Vec16 = (@as(Vec16, ev) << @splat(8)) | @as(Vec16, sv);
        dst[i..][0..16].* = (joined >> @splat(1)) | (joined << @splat(15));
    }
    while (i < dst.len) : (i += 1) {
        const joined: u16 = (@as(u16, src_exp[i]) << 8) | src_sm[i];
        dst[i] = std.math.rotr(u16, joined, 1);
    }
}

inline fn joinBf16ConstExp(exp_val: u8, src_sm: []const u8, dst: []u16) void {
    const Vec16 = @Vector(16, u16);
    const e_hi: Vec16 = @splat(@as(u16, exp_val) << 8);
    var i: usize = 0;
    while (i + 16 <= dst.len) : (i += 16) {
        const sv: @Vector(16, u8) = src_sm[i..][0..16].*;
        const joined: Vec16 = e_hi | @as(Vec16, sv);
        dst[i..][0..16].* = (joined >> @splat(1)) | (joined << @splat(15));
    }
    const e_scalar: u16 = @as(u16, exp_val) << 8;
    while (i < dst.len) : (i += 1) {
        dst[i] = std.math.rotr(u16, e_scalar | src_sm[i], 1);
    }
}

pub const ChunkScratch = struct {
    exp_buf: [chunk_elems]u8,
    sm_buf: [chunk_elems]u8,
    lane_buf: [4][max_lane_bytes]u8,
};

pub fn maxChunkBytes(n: usize) usize {
    return 1 + n * 2;
}

fn writeRawChunk(dst: []u8, pair: PairConst) usize {
    const a_bytes = pair.a.len * 2;
    const b_bytes = pair.b.len * 2;
    const total = 1 + a_bytes + b_bytes;
    std.debug.assert(dst.len >= total);
    dst[0] = @backingInt(ChunkMode.raw);
    if (a_bytes > 0) @memcpy(dst[1 .. 1 + a_bytes], std.mem.sliceAsBytes(pair.a));
    if (b_bytes > 0) @memcpy(dst[1 + a_bytes .. total], std.mem.sliceAsBytes(pair.b));
    return total;
}

pub fn encodeChunkInto(dst: []u8, sc: *ChunkScratch, pair: PairConst) usize {
    const n = pair.a.len + pair.b.len;
    std.debug.assert(n > 0 and n <= chunk_elems and dst.len >= maxChunkBytes(n));
    const raw_bytes = n * 2;
    if (n < min_huff_elems) return writeRawChunk(dst, pair);

    var hist: [256]u32 = @splat(0);
    splitBf16Slice(pair.a, sc.exp_buf[0..pair.a.len], sc.sm_buf[0..pair.a.len], &hist);
    if (pair.b.len > 0) {
        splitBf16Slice(pair.b, sc.exp_buf[pair.a.len..n], sc.sm_buf[pair.a.len..n], &hist);
    }

    var syms: [256]u8 = undefined;
    var weights: [256]u32 = undefined;
    var n_syms: usize = 0;
    for (hist, 0..) |cnt, s| {
        if (cnt > 0) {
            syms[n_syms] = @intCast(s);
            weights[n_syms] = cnt;
            n_syms += 1;
        }
    }

    if (n_syms == 1) {
        dst[0] = @backingInt(ChunkMode.const_exp);
        dst[1] = syms[0];
        @memcpy(dst[2 .. 2 + n], sc.sm_buf[0..n]);
        return 2 + n;
    }

    var lens: [256]u4 = undefined;
    buildCodeLengths(weights[0..n_syms], syms[0..n_syms], lens[0..n_syms]);
    var sym_len: [256]u4 = undefined;
    var sym_rev: [256]u16 = undefined;
    assignCanonicalRevCodes(syms[0..n_syms], lens[0..n_syms], &sym_len, &sym_rev);

    var total_exp_bits: usize = 0;
    for (0..n_syms) |i| total_exp_bits += @as(usize, weights[i]) * @as(usize, lens[i]);
    const table_bytes: usize = n_syms + (n_syms + 1) / 2;
    const est_size: usize = 2 + table_bytes + 8 + (total_exp_bits + 31) / 8 + 4 + n;
    if (est_size >= 1 + raw_bytes) return writeRawChunk(dst, pair);

    // 4-stream branchless LSB-first canonical Huffman encode.
    var pos: [4]usize = .{ 0, 0, 0, 0 };
    var acc: [4]u64 = .{ 0, 0, 0, 0 };
    var nbits: [4]u6 = .{ 0, 0, 0, 0 };

    const full16 = n / 16;
    var off: usize = 0;
    for (0..full16) |_| {
        inline for (0..4) |lane| {
            var a_reg = acc[lane];
            var nb: u6 = nbits[lane];
            inline for (0..4) |k| {
                const sym = sc.exp_buf[off + lane * 4 + k];
                a_reg |= @as(u64, sym_rev[sym]) << nb;
                nb += sym_len[sym];
            }
            std.mem.writeInt(u64, sc.lane_buf[lane][pos[lane]..][0..8], a_reg, .little);
            const whole: usize = nb >> 3;
            pos[lane] += whole;
            acc[lane] = a_reg >> @intCast(whole << 3);
            nbits[lane] = nb & 7;
        }
        off += 16;
    }
    // Encode remaining 0..15 symbols into lane 0.
    while (off < n) : (off += 1) {
        const sym = sc.exp_buf[off];
        acc[0] |= @as(u64, sym_rev[sym]) << nbits[0];
        nbits[0] += sym_len[sym];
        if (nbits[0] >= 32) {
            std.mem.writeInt(u64, sc.lane_buf[0][pos[0]..][0..8], acc[0], .little);
            const whole: usize = nbits[0] >> 3;
            pos[0] += whole;
            acc[0] >>= @intCast(whole << 3);
            nbits[0] &= 7;
        }
    }
    inline for (0..4) |lane| {
        if (nbits[lane] > 0) {
            std.mem.writeInt(u64, sc.lane_buf[lane][pos[lane]..][0..8], acc[lane], .little);
            pos[lane] += (nbits[lane] + 7) >> 3;
        }
    }

    const streams_total = pos[0] + pos[1] + pos[2] + pos[3];
    const encoded_total = 2 + table_bytes + 8 + streams_total + n;
    if (encoded_total >= 1 + raw_bytes) return writeRawChunk(dst, pair);

    var w: usize = 0;
    dst[w] = @backingInt(ChunkMode.huff4);
    w += 1;
    dst[w] = @intCast(n_syms - 1);
    w += 1;
    @memcpy(dst[w .. w + n_syms], syms[0..n_syms]);
    w += n_syms;
    var i: usize = 0;
    while (i < n_syms) : (i += 2) {
        const lo: u8 = @as(u8, lens[i] - 1);
        const hi: u8 = if (i + 1 < n_syms) @as(u8, lens[i + 1] - 1) else 0;
        dst[w] = lo | (hi << 4);
        w += 1;
    }
    inline for (0..4) |lane| {
        std.mem.writeInt(u16, dst[w..][0..2], @intCast(pos[lane]), .little);
        w += 2;
    }
    inline for (0..4) |lane| {
        @memcpy(dst[w .. w + pos[lane]], sc.lane_buf[lane][0..pos[lane]]);
        w += pos[lane];
    }
    @memcpy(dst[w .. w + n], sc.sm_buf[0..n]);
    w += n;
    std.debug.assert(w == encoded_total);
    return w;
}

pub fn decodeChunk(src: []const u8, pair: PairMut) !void {
    const n = pair.a.len + pair.b.len;
    if (n == 0 or n > chunk_elems or src.len == 0) return error.CorruptSnapshot;
    const mode: ChunkMode = switch (src[0]) {
        0 => .raw,
        1 => .const_exp,
        2 => .huff4,
        else => return error.CorruptSnapshot,
    };
    switch (mode) {
        .raw => {
            if (src.len != 1 + n * 2) return error.CorruptSnapshot;
            const a_bytes = pair.a.len * 2;
            if (a_bytes > 0) @memcpy(std.mem.sliceAsBytes(pair.a), src[1 .. 1 + a_bytes]);
            if (pair.b.len > 0) @memcpy(std.mem.sliceAsBytes(pair.b), src[1 + a_bytes ..]);
        },
        .const_exp => {
            if (src.len != 2 + n) return error.CorruptSnapshot;
            const e0 = src[1];
            const sm = src[2..];
            if (pair.a.len > 0) joinBf16ConstExp(e0, sm[0..pair.a.len], pair.a);
            if (pair.b.len > 0) joinBf16ConstExp(e0, sm[pair.a.len..n], pair.b);
        },
        .huff4 => {
            if (n < min_huff_elems or src.len < 2) return error.CorruptSnapshot;
            const n_syms: usize = @as(usize, src[1]) + 1;
            if (n_syms < 2) return error.CorruptSnapshot;
            const nib_bytes = (n_syms + 1) / 2;
            const hdr_end = 2 + n_syms + nib_bytes + 8;
            if (src.len < hdr_end + n) return error.CorruptSnapshot;

            const syms = src[2 .. 2 + n_syms];
            var lens: [256]u4 = undefined;
            const nibs = src[2 + n_syms .. 2 + n_syms + nib_bytes];
            for (0..n_syms) |i| {
                const byte = nibs[i >> 1];
                const raw_nib: u4 = @truncate(if ((i & 1) == 0) (byte & 0x0f) else (byte >> 4));
                if (raw_nib >= max_huff_bits) return error.CorruptSnapshot;
                lens[i] = raw_nib + 1;
            }

            var lut: [huff_lut_size]u16 = undefined;
            try buildDecodeLut(syms, lens[0..n_syms], &lut);

            var s_len: [4]usize = undefined;
            const len_off = 2 + n_syms + nib_bytes;
            inline for (0..4) |lane| {
                s_len[lane] = std.mem.readInt(u16, src[len_off + lane * 2 ..][0..2], .little);
            }
            const s0_off = hdr_end;
            const s1_off = s0_off + s_len[0];
            const s2_off = s1_off + s_len[1];
            const s3_off = s2_off + s_len[2];
            const sm_off = s3_off + s_len[3];
            if (sm_off + n != src.len) return error.CorruptSnapshot;

            var p: [4]usize = .{ s0_off, s1_off, s2_off, s3_off };
            const ends: [4]usize = .{ s1_off, s2_off, s3_off, sm_off };
            var bo: [4]u6 = .{ 0, 0, 0, 0 };
            const sm = src[sm_off..];

            const Vec16 = @Vector(16, u16);
            const full16 = n / 16;
            const a_len = pair.a.len;
            var off: usize = 0;

            for (0..full16) |_| {
                var e16: [16]u8 = undefined;
                inline for (0..4) |lane| {
                    if (p[lane] > ends[lane]) return error.CorruptSnapshot;
                    // Safe because sm (n >= 64 bytes) sits immediately after ends[3].
                    var bits = std.mem.readInt(u64, src[p[lane]..][0..8], .little) >> bo[lane];
                    var consumed: usize = bo[lane];
                    inline for (0..4) |k| {
                        const ent = lut[bits & (huff_lut_size - 1)];
                        const bl: u6 = @truncate(ent >> 8);
                        e16[lane * 4 + k] = @truncate(ent);
                        bits >>= bl;
                        consumed += bl;
                    }
                    p[lane] += consumed >> 3;
                    bo[lane] = @intCast(consumed & 7);
                }
                const ev: @Vector(16, u8) = e16;
                const sv: @Vector(16, u8) = sm[off..][0..16].*;
                const joined: Vec16 = (@as(Vec16, ev) << @splat(8)) | @as(Vec16, sv);
                const bf16_v = (joined >> @splat(1)) | (joined << @splat(15));
                if (off + 16 <= a_len) {
                    pair.a[off..][0..16].* = bf16_v;
                } else if (off >= a_len) {
                    pair.b[off - a_len ..][0..16].* = bf16_v;
                } else {
                    const tmp: [16]u16 = bf16_v;
                    const take_a = a_len - off;
                    @memcpy(pair.a[off..a_len], tmp[0..take_a]);
                    @memcpy(pair.b[0 .. 16 - take_a], tmp[take_a..16]);
                }
                off += 16;
            }

            // Decode remaining 0..15 symbols from lane 0.
            while (off < n) : (off += 1) {
                if (p[0] > ends[0]) return error.CorruptSnapshot;
                const bits = std.mem.readInt(u64, src[p[0]..][0..8], .little) >> bo[0];
                const ent = lut[bits & (huff_lut_size - 1)];
                const bl: u6 = @truncate(ent >> 8);
                const e: u8 = @truncate(ent);
                const consumed: usize = @as(usize, bo[0]) + bl;
                p[0] += consumed >> 3;
                bo[0] = @intCast(consumed & 7);
                const w = std.math.rotr(u16, (@as(u16, e) << 8) | sm[off], 1);
                if (off < a_len) pair.a[off] = w else pair.b[off - a_len] = w;
            }

            inline for (0..4) |lane| {
                const used_end = p[lane] + @intFromBool(bo[lane] > 0);
                if (used_end != ends[lane]) return error.CorruptSnapshot;
            }
        },
    }
}
