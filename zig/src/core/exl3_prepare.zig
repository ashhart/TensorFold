//! The run-time weight forms built at load from named host tensors: linear strips, routed + shared experts' tables.

const std = @import("std");
const builtin = @import("builtin");

/// Trellis int16 [kt, nt, words] -> int32 [nt/8, kt, 8, words/2]: each 128-column block's tiles in K order.
pub fn strips(gpa: std.mem.Allocator, src: []const u8, kt: usize, nt: usize, words: usize) ![]align(16) u8 {
    if (kt == 0 or nt == 0 or nt % 8 != 0 or words == 0 or words % 2 != 0) return error.BadTrellis;
    const tiles = std.math.mul(usize, kt, nt) catch return error.BadTrellis;
    const count = std.math.mul(usize, tiles, words) catch return error.BadTrellis;
    const bytes = std.math.mul(usize, count, 2) catch return error.BadTrellis;
    if (src.len != bytes) return error.BadTrellis;
    const run = 8 * words * 2; // 8 tiles of one K row inside one 128-column block
    const out = try gpa.alignedAlloc(u8, .@"16", src.len);
    const blocks = nt / 8;
    for (0..blocks * kt) |i| {
        const nb = i / kt;
        const k = i % kt;
        @memcpy(out[i * run ..][0..run], src[(k * nt + nb * 8) * words * 2 ..][0..run]);
    }
    return out;
}

/// Strips words -> dense3's lanes layout (dense3.cu to_lanes_kernel): per strip, lane L's bits of each G-step group.
pub fn lanes(gpa: std.mem.Allocator, strip_words: []const u8, kt: usize, k2: usize) ![]align(16) u8 {
    const G: usize = if (k2 == 16) 1 else 2;
    if (kt == 0 or k2 < 4 or k2 > 16 or k2 % 2 != 0 or kt % G != 0 or strip_words.len == 0) return error.BadStrips;
    const product = std.math.mul(usize, kt, k2) catch return error.BadStrips;
    const strip = std.math.mul(usize, 128, product) catch return error.BadStrips;
    if (strip_words.len % strip != 0) return error.BadStrips;
    const out = try gpa.alignedAlloc(u8, .@"16", strip_words.len);
    switch (k2) {
        4 => lanesK4(strip_words, out),
        6 => lanesK6(strip_words, out),
        8 => lanesK8(strip_words, out),
        10 => lanesBytePack(5, strip_words, out),
        12 => lanesK12(strip_words, out),
        14 => lanesBytePack(7, strip_words, out),
        16 => lanesK16(strip_words, out),
        else => unreachable,
    }
    return out;
}

inline fn load16(comptime T: type, ptr: *const [16]u8) @Vector(16 / @sizeOf(T), T) {
    return @as(*align(1) const @Vector(16 / @sizeOf(T), T), @ptrCast(ptr)).*;
}

inline fn store16(dst: []align(16) u8, off: usize, v: anytype) void {
    const slot: *align(16) @TypeOf(v) = @ptrCast(@alignCast(dst[off..][0..16]));
    slot.* = v;
}

inline fn zip32(a: anytype, b: anytype, comptime mask: @Vector(4, i32)) @Vector(2, u64) {
    const va: @Vector(4, u32) = @bitCast(a);
    const vb: @Vector(4, u32) = @bitCast(b);
    return @bitCast(@shuffle(u32, va, vb, mask));
}

inline fn zip64(a: @Vector(2, u64), b: @Vector(2, u64), comptime mask: @Vector(2, i32)) @Vector(2, u64) {
    return @shuffle(u64, a, b, mask);
}

inline fn transpose8x8u16(r: [8]@Vector(8, u16)) [8]@Vector(8, u16) {
    const lo16 = @Vector(8, i32){ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3) };
    const hi16 = @Vector(8, i32){ 4, ~@as(i32, 4), 5, ~@as(i32, 5), 6, ~@as(i32, 6), 7, ~@as(i32, 7) };
    const lo32 = @Vector(4, i32){ 0, ~@as(i32, 0), 1, ~@as(i32, 1) };
    const hi32 = @Vector(4, i32){ 2, ~@as(i32, 2), 3, ~@as(i32, 3) };
    const lo64 = @Vector(2, i32){ 0, ~@as(i32, 0) };
    const hi64 = @Vector(2, i32){ 1, ~@as(i32, 1) };
    const a0 = @shuffle(u16, r[0], r[1], lo16);
    const a1 = @shuffle(u16, r[0], r[1], hi16);
    const a2 = @shuffle(u16, r[2], r[3], lo16);
    const a3 = @shuffle(u16, r[2], r[3], hi16);
    const a4 = @shuffle(u16, r[4], r[5], lo16);
    const a5 = @shuffle(u16, r[4], r[5], hi16);
    const a6 = @shuffle(u16, r[6], r[7], lo16);
    const a7 = @shuffle(u16, r[6], r[7], hi16);
    const b0 = zip32(a0, a2, lo32);
    const b1 = zip32(a0, a2, hi32);
    const b2 = zip32(a1, a3, lo32);
    const b3 = zip32(a1, a3, hi32);
    const b4 = zip32(a4, a6, lo32);
    const b5 = zip32(a4, a6, hi32);
    const b6 = zip32(a5, a7, lo32);
    const b7 = zip32(a5, a7, hi32);
    return .{
        @bitCast(zip64(b0, b4, lo64)),
        @bitCast(zip64(b0, b4, hi64)),
        @bitCast(zip64(b1, b5, lo64)),
        @bitCast(zip64(b1, b5, hi64)),
        @bitCast(zip64(b2, b6, lo64)),
        @bitCast(zip64(b2, b6, hi64)),
        @bitCast(zip64(b3, b7, lo64)),
        @bitCast(zip64(b3, b7, hi64)),
    };
}

/// K2=4 (nb=2, G=2): paired-row 8x8 u16 SIMD transpose directly maps half-words without byte swaps.
fn lanesK4(src: []const u8, dst: []align(16) u8) void {
    var g0: usize = 0;
    while (g0 < src.len) : (g0 += 1024) {
        const sg = src[g0..][0..1024];
        const dg: []align(16) u8 = @alignCast(dst[g0..][0..1024]);
        for (0..2) |c| {
            for (0..4) |blk| {
                const l0 = blk * 8;
                var r: [8]@Vector(8, u16) = undefined;
                inline for (0..8) |i| r[i] = load16(u16, sg[(8 * c + (i ^ 1)) * 64 + l0 * 2 ..][0..16]);
                const t = transpose8x8u16(r);
                inline for (0..8) |k| store16(dg, (c * 32 + l0 + (k ^ 1)) * 16, t[k]);
            }
        }
    }
}

/// K2=12 (nb=6, G=2): 3x(8x8 u16) SIMD de-interleave, transpose, and re-interleave without byte swaps.
fn lanesK12(src: []const u8, dst: []align(16) u8) void {
    var g0: usize = 0;
    while (g0 < src.len) : (g0 += 3072) {
        const sg = src[g0..][0..3072];
        const dg: []align(16) u8 = @alignCast(dst[g0..][0..3072]);
        for (0..2) |half| {
            const base_t = half * 8;
            const base_c = half * 3;
            for (0..4) |blk| {
                const l0 = blk * 8;
                var q0: [8]@Vector(8, u16) = undefined;
                var q1: [8]@Vector(8, u16) = undefined;
                var q2: [8]@Vector(8, u16) = undefined;
                inline for (0..8) |r| {
                    const row = sg[(base_t + r) * 192 + l0 * 6 ..][0..48];
                    const v0 = load16(u16, row[0..16]);
                    const v1 = load16(u16, row[16..32]);
                    const v2 = load16(u16, row[32..48]);
                    const a0 = @shuffle(u16, v0, v1, @Vector(8, i32){ 1, 2, 7, ~@as(i32, 0), ~@as(i32, 5), ~@as(i32, 6), 0, 0 });
                    q0[r] = @shuffle(u16, a0, v2, @Vector(8, i32){ 0, 1, 2, 3, 4, 5, ~@as(i32, 3), ~@as(i32, 4) });
                    const a1 = @shuffle(u16, v0, v1, @Vector(8, i32){ 0, 5, 6, ~@as(i32, 3), ~@as(i32, 4), 0, 0, 0 });
                    q1[r] = @shuffle(u16, a1, v2, @Vector(8, i32){ 0, 1, 2, 3, 4, ~@as(i32, 1), ~@as(i32, 2), ~@as(i32, 7) });
                    const a2 = @shuffle(u16, v0, v1, @Vector(8, i32){ 3, 4, ~@as(i32, 1), ~@as(i32, 2), ~@as(i32, 7), 0, 0, 0 });
                    q2[r] = @shuffle(u16, a2, v2, @Vector(8, i32){ 0, 1, 2, 3, 4, ~@as(i32, 0), ~@as(i32, 5), ~@as(i32, 6) });
                }
                const t0 = transpose8x8u16(q0);
                const t1 = transpose8x8u16(q1);
                const t2 = transpose8x8u16(q2);
                inline for (0..8) |k| {
                    const p0 = @shuffle(u16, t0[k], t1[k], @Vector(8, i32){ ~@as(i32, 0), 0, 1, 0, 0, ~@as(i32, 1), ~@as(i32, 2), 2 });
                    const c0 = @shuffle(u16, p0, t2[k], @Vector(8, i32){ 0, 1, 2, ~@as(i32, 0), ~@as(i32, 1), 5, 6, 7 });
                    const p1 = @shuffle(u16, t0[k], t1[k], @Vector(8, i32){ 3, 0, 0, ~@as(i32, 3), ~@as(i32, 4), 4, 5, 0 });
                    const c1 = @shuffle(u16, p1, t2[k], @Vector(8, i32){ 0, ~@as(i32, 2), ~@as(i32, 3), 3, 4, 5, 6, ~@as(i32, 4) });
                    const p2 = @shuffle(u16, t0[k], t1[k], @Vector(8, i32){ 0, ~@as(i32, 5), ~@as(i32, 6), 6, 7, 0, 0, ~@as(i32, 7) });
                    const c2 = @shuffle(u16, p2, t2[k], @Vector(8, i32){ ~@as(i32, 5), 1, 2, 3, 4, ~@as(i32, 6), ~@as(i32, 7), 7 });
                    store16(dg, ((base_c + 0) * 32 + l0 + k) * 16, c0);
                    store16(dg, ((base_c + 1) * 32 + l0 + k) * 16, c1);
                    store16(dg, ((base_c + 2) * 32 + l0 + k) * 16, c2);
                }
            }
        }
    }
}

inline fn transpose4x4u32(r: [4]@Vector(4, u32)) [4]@Vector(4, u32) {
    const lo32 = @Vector(4, i32){ 0, ~@as(i32, 0), 1, ~@as(i32, 1) };
    const hi32 = @Vector(4, i32){ 2, ~@as(i32, 2), 3, ~@as(i32, 3) };
    const lo64 = @Vector(2, i32){ 0, ~@as(i32, 0) };
    const hi64 = @Vector(2, i32){ 1, ~@as(i32, 1) };
    const a0 = zip32(r[0], r[1], lo32);
    const a1 = zip32(r[0], r[1], hi32);
    const a2 = zip32(r[2], r[3], lo32);
    const a3 = zip32(r[2], r[3], hi32);
    return .{
        @bitCast(zip64(a0, a2, lo64)),
        @bitCast(zip64(a0, a2, hi64)),
        @bitCast(zip64(a1, a3, lo64)),
        @bitCast(zip64(a1, a3, hi64)),
    };
}

inline fn lanesK6Group(sg: *const [1536]u8, blk: usize, comptime g: usize) [4]@Vector(4, u32) {
    const unpack = @Vector(16, i32){ 3, 2, 1, 0, 0, 7, 6, 0, 5, 4, 11, 0, 10, 9, 8, 0 };
    const unpack_tail = @Vector(16, i32){ 7, 6, 5, 4, 4, 11, 10, 4, 9, 8, 15, 4, 14, 13, 12, 4 };
    const pack = @Vector(16, i32){ 4, 2, 1, 0, 9, 8, 6, 5, 14, 13, 12, 10, 0, 0, 0, 0 };
    const l0 = blk * 4;
    var rows: [4]@Vector(4, u32) = undefined;
    inline for (0..4) |r| {
        const off = (g * 4 + r) * 96 + l0 * 3;
        const v = if (g == 3 and r == 3 and blk == 7)
            @shuffle(u8, load16(u8, sg[off - 4 ..][0..16]), undefined, unpack_tail)
        else
            @shuffle(u8, load16(u8, sg[off..][0..16]), undefined, unpack);
        rows[r] = @bitCast(v);
    }
    const tr = transpose4x4u32(rows);
    var out: [4]@Vector(4, u32) = undefined;
    inline for (0..4) |k| {
        const bytes: @Vector(16, u8) = @bitCast(tr[k]);
        out[k] = @bitCast(@shuffle(u8, bytes, undefined, pack));
    }
    return out;
}

/// K2=6 (nb=3, G=2): SIMD 4-lane byte-shuffle unpack, 4x4 u32 transpose, and streaming chunk repack.
fn lanesK6(src: []const u8, dst: []align(16) u8) void {
    const m0 = @Vector(4, i32){ 0, 1, 2, ~@as(i32, 0) };
    const m1 = @Vector(4, i32){ 1, 2, ~@as(i32, 0), ~@as(i32, 1) };
    const m2 = @Vector(4, i32){ 2, ~@as(i32, 0), ~@as(i32, 1), ~@as(i32, 2) };
    var g0: usize = 0;
    while (g0 < src.len) : (g0 += 1536) {
        const sg = src[g0..][0..1536];
        const dg: []align(16) u8 = @alignCast(dst[g0..][0..1536]);
        for (0..8) |blk| {
            const l0 = blk * 4;
            const p0 = lanesK6Group(sg, blk, 0);
            const p1 = lanesK6Group(sg, blk, 1);
            inline for (0..4) |k| store16(dg, (0 * 32 + l0 + k) * 16, @shuffle(u32, p0[k], p1[k], m0));
            const p2 = lanesK6Group(sg, blk, 2);
            inline for (0..4) |k| store16(dg, (1 * 32 + l0 + k) * 16, @shuffle(u32, p1[k], p2[k], m1));
            const p3 = lanesK6Group(sg, blk, 3);
            inline for (0..4) |k| store16(dg, (2 * 32 + l0 + k) * 16, @shuffle(u32, p2[k], p3[k], m2));
        }
    }
}

/// K2=8 (nb=4, G=2): 4x4 u32 SIMD transpose directly maps whole 32-bit words without byte swaps.
fn lanesK8(src: []const u8, dst: []align(16) u8) void {
    var g0: usize = 0;
    while (g0 < src.len) : (g0 += 2048) {
        const sg = src[g0..][0..2048];
        const dg: []align(16) u8 = @alignCast(dst[g0..][0..2048]);
        for (0..4) |c| {
            for (0..8) |blk| {
                const l0 = blk * 4;
                const tr = transpose4x4u32(.{
                    load16(u32, sg[(4 * c + 0) * 128 + l0 * 4 ..][0..16]),
                    load16(u32, sg[(4 * c + 1) * 128 + l0 * 4 ..][0..16]),
                    load16(u32, sg[(4 * c + 2) * 128 + l0 * 4 ..][0..16]),
                    load16(u32, sg[(4 * c + 3) * 128 + l0 * 4 ..][0..16]),
                });
                inline for (0..4) |k| store16(dg, (c * 32 + l0 + k) * 16, tr[k]);
            }
        }
    }
}

/// K2=16 (nb=8, G=1): 2x2 u64 SIMD transpose directly maps whole 64-bit word pairs without byte swaps.
fn lanesK16(src: []const u8, dst: []align(16) u8) void {
    const lo64 = @Vector(2, i32){ 0, ~@as(i32, 0) };
    const hi64 = @Vector(2, i32){ 1, ~@as(i32, 1) };
    var g0: usize = 0;
    while (g0 < src.len) : (g0 += 2048) {
        const sg = src[g0..][0..2048];
        const dg: []align(16) u8 = @alignCast(dst[g0..][0..2048]);
        for (0..4) |c| {
            inline for (0..16) |blk| {
                const l0 = blk * 2;
                const r0 = load16(u64, sg[(2 * c + 0) * 256 + l0 * 8 ..][0..16]);
                const r1 = load16(u64, sg[(2 * c + 1) * 256 + l0 * 8 ..][0..16]);
                store16(dg, (c * 32 + l0 + 0) * 16, zip64(r0, r1, lo64));
                store16(dg, (c * 32 + l0 + 1) * 16, zip64(r0, r1, hi64));
            }
        }
    }
}

inline fn readPiece(comptime nb: usize, ptr: []const u8) u64 {
    const mask: u64 = (@as(u64, 1) << (nb * 8)) - 1;
    return std.mem.readInt(u64, ptr[0..8], .little) & mask;
}

inline fn storeSwapped16(dst: []align(16) u8, off: usize, words: [2]u64) void {
    const slot: *align(16) [16]u8 = @alignCast(dst[off..][0..16]);
    if (comptime builtin.cpu.arch.endian() == .little) {
        const v: @Vector(4, u32) = @bitCast(words);
        const out: *align(16) @Vector(4, u32) = @ptrCast(slot);
        out.* = @byteSwap(v);
    } else {
        std.mem.writeInt(u32, slot[0..4], @truncate(words[0]), .big);
        std.mem.writeInt(u32, slot[4..8], @truncate(words[0] >> 32), .big);
        std.mem.writeInt(u32, slot[8..12], @truncate(words[1]), .big);
        std.mem.writeInt(u32, slot[12..16], @truncate(words[1] >> 32), .big);
    }
}

/// K2 in {10, 14} (nb in {5, 7}, G=2): SIMD u32 byte-swap into L1, then register-packed 16-byte stores.
fn lanesBytePack(comptime nb: usize, src: []const u8, dst: []align(16) u8) void {
    const tile = 32 * nb;
    const group_bytes = 16 * tile;
    var tmp: [group_bytes + 8]u8 align(32) = undefined;
    tmp[group_bytes..][0..8].* = @splat(0);
    var g0: usize = 0;
    while (g0 < src.len) : (g0 += group_bytes) {
        const sg = src[g0..][0..group_bytes];
        const dg: []align(16) u8 = @alignCast(dst[g0..][0..group_bytes]);
        var off: usize = 0;
        while (off < group_bytes) : (off += 32) {
            const v = @as(*align(1) const @Vector(8, u32), @ptrCast(sg[off..][0..32])).*;
            const out: *align(32) @Vector(8, u32) = @ptrCast(@alignCast(tmp[off..][0..32]));
            out.* = @byteSwap(v);
        }
        for (0..32) |L| {
            var acc: u64 = 0;
            comptime var filled: usize = 0;
            var words: [2]u64 = undefined;
            comptime var word_idx: usize = 0;
            comptime var chunk_idx: usize = 0;
            inline for (0..16) |tt| {
                const piece = readPiece(nb, tmp[tt * tile + L * nb ..]);
                if (filled + nb < 8) {
                    acc = if (filled == 0) piece else acc | (piece << @intCast(filled * 8));
                    filled += nb;
                } else {
                    words[word_idx] = acc | (piece << @intCast(filled * 8));
                    word_idx += 1;
                    if (word_idx == 2) {
                        storeSwapped16(dg, (chunk_idx * 32 + L) * 16, words);
                        word_idx = 0;
                        chunk_idx += 1;
                    }
                    const spill = filled + nb - 8;
                    acc = if (spill == 0) 0 else piece >> @intCast((8 - filled) * 8);
                    filled = spill;
                }
            }
            comptime std.debug.assert(filled == 0 and word_idx == 0 and chunk_idx == nb);
        }
    }
}

/// One expert of a projection: its trellis's device address and K2, its scales as stored (fp16).
pub const Expert = struct { trellis: u64, k2: i32, suh: []const u8, svh: []const u8 };

/// A projection's tables: int64 addresses, int32 K2s, suh [E, K] and svh [E, N] fp16.
pub const Tables = struct {
    ptrs: []i64,
    k2s: []i32,
    suh: []align(16) u8,
    svh: []align(16) u8,
    k2_lo: i32,
    k2_hi: i32,

    pub fn deinit(t: *Tables, gpa: std.mem.Allocator) void {
        gpa.free(t.ptrs);
        gpa.free(t.k2s);
        gpa.free(t.suh);
        gpa.free(t.svh);
        t.* = undefined;
    }
};

/// The tables of `experts` in order, the shared expert last; every suh / svh must have the projection's K and N.
pub fn tables(gpa: std.mem.Allocator, experts: []const Expert) !Tables {
    if (experts.len == 0) return error.NoExperts;
    const kb = experts[0].suh.len;
    const nb = experts[0].svh.len;
    const ptrs = try gpa.alloc(i64, experts.len);
    errdefer gpa.free(ptrs);
    const k2s = try gpa.alloc(i32, experts.len);
    errdefer gpa.free(k2s);
    const suh = try gpa.alignedAlloc(u8, .@"16", try std.math.mul(usize, experts.len, kb));
    errdefer gpa.free(suh);
    const svh = try gpa.alignedAlloc(u8, .@"16", try std.math.mul(usize, experts.len, nb));
    var t: Tables = .{ .ptrs = ptrs, .k2s = k2s, .suh = suh, .svh = svh, .k2_lo = std.math.maxInt(i32), .k2_hi = 0 };
    errdefer gpa.free(svh);
    for (experts, 0..) |e, i| {
        if (e.suh.len != kb or e.svh.len != nb) return error.ExpertShapesDiffer;
        t.ptrs[i] = @bitCast(e.trellis);
        t.k2s[i] = e.k2;
        @memcpy(t.suh[i * kb ..][0..kb], e.suh);
        @memcpy(t.svh[i * nb ..][0..nb], e.svh);
        t.k2_lo = @min(t.k2_lo, e.k2);
        t.k2_hi = @max(t.k2_hi, e.k2);
    }
    return t;
}

const testing = std.testing;

test "strips: each 128-column block's tiles in K order" {
    const a = testing.allocator;
    const kt = 3;
    const nt = 16;
    const words = 2; // one int32 a tile, to keep the check readable
    var src: [kt * nt * words * 2]u8 = undefined;
    // tile (k, n) holds the byte 16 k + n
    for (0..kt) |k| for (0..nt) |n| @memset(src[(k * nt + n) * words * 2 ..][0 .. words * 2], @intCast(16 * k + n));
    const out = try strips(a, &src, kt, nt, words);
    defer a.free(out);
    // out[nb][k][j] = tile (k, 8 nb + j)
    for (0..2) |nb| for (0..kt) |k| for (0..8) |j| {
        try testing.expectEqual(@as(u8, @intCast(16 * k + 8 * nb + j)), out[((nb * kt + k) * 8 + j) * words * 2]);
    };
    try testing.expectError(error.BadTrellis, strips(a, src[0..8], kt, nt, words));
}

test "lanes: the numpy reference's layout (to_lanes) at every dense3 width" {
    // fixtures/lanes-ref.bin: for K2 4, 6, 8, 10, 12, 16: u32 K2, u32 NB, u32 KT, strips words, lanes words
    const a = testing.allocator;
    var rest: []const u8 = @embedFile("fixtures/lanes-ref.bin");
    var cases: usize = 0;
    while (rest.len > 0) : (cases += 1) {
        const k2 = std.mem.readInt(u32, rest[0..4], .little);
        const nb = std.mem.readInt(u32, rest[4..8], .little);
        const kt = std.mem.readInt(u32, rest[8..12], .little);
        const bytes = 4 * nb * kt * 32 * k2;
        const src = rest[12..][0..bytes];
        const want = rest[12 + bytes ..][0..bytes];
        const got = try lanes(a, src, kt, k2);
        defer a.free(got);
        try testing.expectEqualSlices(u8, want, got);
        rest = rest[12 + 2 * bytes ..];
    }
    try testing.expectEqual(@as(usize, 6), cases);
}

test "expert tables: addresses, K2s and stacked scales in order, the width range" {
    const a = testing.allocator;
    const s1 = [_]u8{ 1, 2, 3, 4 };
    const s2 = [_]u8{ 5, 6, 7, 8 };
    const v1 = [_]u8{ 9, 9 };
    const v2 = [_]u8{ 7, 7 };
    var t = try tables(a, &.{ .{ .trellis = 0x7f00_0000_1000, .k2 = 4, .suh = &s1, .svh = &v1 }, .{ .trellis = 0x7f00_0002_0000, .k2 = 10, .suh = &s2, .svh = &v2 } });
    defer t.deinit(a);
    try testing.expectEqualSlices(i64, &.{ 0x7f00_0000_1000, 0x7f00_0002_0000 }, t.ptrs);
    try testing.expectEqualSlices(i32, &.{ 4, 10 }, t.k2s);
    try testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, t.suh);
    try testing.expectEqualSlices(u8, &.{ 9, 9, 7, 7 }, t.svh);
    try testing.expect(t.k2_lo == 4 and t.k2_hi == 10);
    try testing.expectError(error.ExpertShapesDiffer, tables(a, &.{ .{ .trellis = 1, .k2 = 4, .suh = &s1, .svh = &v1 }, .{ .trellis = 2, .k2 = 4, .suh = s2[0..2], .svh = &v2 } }));
}

pub const source_bytes = @embedFile("exl3_prepare.zig");
test "common EXL3 forms reject zero and overflowing geometry before division" {
    const t = std.testing;
    try t.expectError(error.BadStrips, lanes(t.allocator, &.{}, 0, 4));
    try t.expectError(error.BadTrellis, strips(t.allocator, &.{}, std.math.maxInt(usize), 8, 32));
}

test "real expert table constructor balances every allocation failure" {
    const C = struct {
        fn run(a: std.mem.Allocator) !void {
            var t = try tables(a, &.{.{ .trellis = 7, .k2 = 4, .suh = &.{ 1, 2 }, .svh = &.{ 3, 4 } }});
            defer t.deinit(a);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, C.run, .{});
}

fn lanesScalarRef(gpa: std.mem.Allocator, strip_words: []const u8, kt: usize, k2: usize) ![]align(16) u8 {
    const G: usize = if (k2 == 16) 1 else 2;
    const nb = k2 / 2;
    const strip = 128 * kt * k2;
    const out = try gpa.alignedAlloc(u8, .@"16", strip_words.len);
    const tile = 16 * k2;
    for (0..strip_words.len / strip) |s| {
        const src = strip_words[s * strip ..][0..strip];
        const dst = out[s * strip ..][0..strip];
        for (0..kt / G) |gi| {
            const g0 = gi * G * 8 * tile;
            for (0..32) |L| for (0..8 * G) |tt| for (0..nb) |j| {
                const sb = g0 + tt * tile + L * nb + j;
                const lb = tt * nb + j;
                const w = lb / 4;
                const db = g0 + 4 * (((w / 4) * 32 + L) * 4 + w % 4) + (lb % 4);
                dst[4 * (db / 4) + 3 - db % 4] = src[4 * (sb / 4) + 3 - sb % 4];
            };
        }
    }
    return out;
}

test "lanes: matches scalar reference across all seven widths, multi-strip geometries, and unaligned inputs" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xe313_1a4e);
    const rng = prng.random();
    const widths = [_]usize{ 4, 6, 8, 10, 12, 14, 16 };
    for (widths) |k2| {
        const G: usize = if (k2 == 16) 1 else 2;
        const kts = [_]usize{ G, 2 * G, 3 * G };
        for (kts) |kt| {
            for ([_]usize{ 1, 2 }) |num_strips| {
                const total = num_strips * 128 * kt * k2;
                const raw = try a.alloc(u8, total + 3);
                defer a.free(raw);
                rng.bytes(raw);
                const misalign: usize = (k2 + kt + num_strips) % 4;
                const input = raw[misalign..][0..total];
                const want = try lanesScalarRef(a, input, kt, k2);
                defer a.free(want);
                const got = try lanes(a, input, kt, k2);
                defer a.free(got);
                try testing.expectEqual(@as(usize, 0), @intFromPtr(got.ptr) % 16);
                try testing.expectEqualSlices(u8, want, got);
            }
        }
    }
}

test "lanes: rejects invalid widths, odd kt for G=2, bad lengths, overflow, and OOM cleanly" {
    const a = testing.allocator;
    var buf: [4096]u8 = @splat(0xab);
    for ([_]usize{ 0, 2, 3, 5, 7, 9, 11, 13, 15, 18, 32 }) |bad_k2| {
        try testing.expectError(error.BadStrips, lanes(a, &buf, 2, bad_k2));
    }
    for ([_]usize{ 4, 6, 8, 10, 12, 14 }) |k2| {
        try testing.expectError(error.BadStrips, lanes(a, &buf, 3, k2));
    }
    try testing.expectError(error.BadStrips, lanes(a, buf[0..1020], 2, 4));
    try testing.expectError(error.BadStrips, lanes(a, buf[0..1028], 2, 4));
    try testing.expectError(error.BadStrips, lanes(a, &buf, std.math.maxInt(usize) - 1, 4));
    const C = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var src: [1024]u8 = @splat(0x3c);
            const out = try lanes(alloc, &src, 2, 4);
            defer alloc.free(out);
        }
    };
    try testing.checkAllAllocationFailures(a, C.run, .{});
}
