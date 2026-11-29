//! Host replay of the 3-bit dense decoder: no Metal compiler or GPU is needed.
const std = @import("std");

const seed = 0x13579BDF;
const multiplier = 0x9E3779B1;

const Tables = struct {
    lut: [256]u32,
    c64: [64][4]f16,
};

fn makeTables() Tables {
    var t: Tables = undefined;
    for (0..256) |i| {
        const x: f16 = @as(f16, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) / 16.0;
        const y: f16 = @as(f16, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) / 16.0;
        t.lut[i] = @as(u32, @as(u16, @bitCast(x))) | (@as(u32, @as(u16, @bitCast(y))) << 16);
    }
    for (0..64) |i| for (0..4) |j| {
        t.c64[i][j] = @as(f16, @floatFromInt(@as(i32, @intCast((i + 3 * j) % 11)) - 5)) / 8.0;
    };
    return t;
}

fn advance(st: *u32, m24: u32) void {
    st.* = (st.* << 24) | m24;
}

fn initialState(words: []const u32, base: usize, bc0: usize, lane: usize) u32 {
    if (bc0 == 0) return seed ^ (@as(u32, @intCast(lane)) *% multiplier);
    // Four 3-bit transitions make (s0 << 24) | m24 equal the block's final a2.
    return words[base + (bc0 * 6 - 1) * 32 + lane];
}

fn lutPair(word: u32) [2]f16 {
    return .{ @bitCast(@as(u16, @truncate(word))), @bitCast(@as(u16, @truncate(word >> 16))) };
}

fn decode(st: *u32, m24: u32, tables: *const Tables, out: []u16) void {
    const s0 = st.*;
    const h0 = s0 *% multiplier;
    const h1 = ((s0 << 6) | (m24 >> 18)) *% multiplier;
    const h2 = ((s0 << 12) | (m24 >> 12)) *% multiplier;
    const h3 = ((s0 << 18) | (m24 >> 6)) *% multiplier;
    const c0 = tables.c64[(h0 >> 16) & 63];
    const c2 = tables.c64[(h2 >> 16) & 63];
    const a = lutPair(tables.lut[(((m24 >> 16) & 0xFC) ^ (h0 >> 24)) & 255]);
    const b = lutPair(tables.lut[(((m24 >> 10) & 0xFC) ^ (h1 >> 24)) & 255]);
    const c = lutPair(tables.lut[(((m24 >> 4) & 0xFC) ^ (h2 >> 24)) & 255]);
    const d = lutPair(tables.lut[(((m24 << 2) & 0xFC) ^ (h3 >> 24)) & 255]);
    const q = [8]f16{
        @mulAdd(f16, a[0], c0[0], c0[2]), @mulAdd(f16, a[1], c0[1], c0[3]),
        @mulAdd(f16, b[0], c0[0], c0[2]), @mulAdd(f16, b[1], c0[1], c0[3]),
        @mulAdd(f16, c[0], c2[0], c2[2]), @mulAdd(f16, c[1], c2[1], c2[3]),
        @mulAdd(f16, d[0], c2[0], c2[2]), @mulAdd(f16, d[1], c2[1], c2[3]),
    };
    for (q, 0..) |v, i| out[i] = @bitCast(v);
    advance(st, m24);
}

fn decodeRange(words: []const u32, tables: *const Tables, strip: usize, lane: usize, bc0: usize, bc1: usize, out: []u16) usize {
    const base = strip * 8 * 6 * 32;
    var st = initialState(words, base, bc0, lane);
    var at: usize = 0;
    for (bc0..bc1) |bc| for (0..2) |h| {
        const word_at = base + (bc * 6 + h * 3) * 32 + lane;
        const a0 = words[word_at];
        const a1 = words[word_at + 32];
        const a2 = words[word_at + 64];
        const m24s = [4]u32{
            a0 >> 8,
            ((a0 << 16) | (a1 >> 16)) & 0xFFFFFF,
            ((a1 << 8) | (a2 >> 24)) & 0xFFFFFF,
            a2 & 0xFFFFFF,
        };
        for (m24s) |m24| {
            decode(&st, m24, tables, out[at..][0..8]);
            at += 8;
        }
    };
    return at;
}

test "qwen27 tfq3 dense: 3-bit split-K replays continuous decoded bits at n256 k1024" {
    const a = std.testing.allocator;
    const words = try a.alloc(u32, 16 * 8 * 6 * 32);
    defer a.free(words);
    for (words, 0..) |*word, i| word.* = @as(u32, @truncate((i + 1) *% multiplier)) ^ @as(u32, @truncate(i >> 3));
    const tables = makeTables();
    const decoded_len = 16 * 32 * 8 * 2 * 4 * 8;
    const want = try a.alloc(u16, decoded_len);
    defer a.free(want);
    const got = try a.alloc(u16, decoded_len);
    defer a.free(got);
    var at: usize = 0;
    for (0..16) |strip| for (0..32) |lane| {
        at += decodeRange(words, &tables, strip, lane, 0, 8, want[at..]);
    };
    try std.testing.expectEqual(decoded_len, at);
    at = 0;
    for (0..16) |strip| for (0..32) |lane| for (0..8) |kp| {
        at += decodeRange(words, &tables, strip, lane, kp, kp + 1, got[at..]);
    };
    try std.testing.expectEqual(decoded_len, at);
    try std.testing.expectEqualSlices(u16, want, got);
}
