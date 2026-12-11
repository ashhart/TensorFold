//! The 8-bit MUL1 row format used by EXL3 n-gram tables. Matrix tiles use a different layout.
const std = @import("std");
const format = @import("exl3_format.zig");

/// Decode a little-endian FP16 scale and a ring of byte symbols.
pub fn decode8(packed_row: []const u8, head_bias: []const u8, out: []f16) !void {
    if (out.len == 0 or packed_row.len < 2 or packed_row.len - 2 != out.len or
        head_bias.len % 2 != 0 or head_bias.len / 2 != out.len) return error.BadExl3NgramRow;
    const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, packed_row[0..2], .little))));
    const symbols = packed_row[2..];
    var previous: u16 = symbols[symbols.len - 1];
    for (out, symbols, 0..) |*value, symbol, i| {
        const state = (previous << 8) | @as(u16, symbol);
        const decoded: f32 = @floatCast(format.codebookValue(.mul1, state));
        const bias: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, head_bias[i * 2 ..][0..2], .little))));
        value.* = @floatCast(@mulAdd(f32, decoded, scale, bias));
        previous = symbol;
    }
}

/// Decode a little-endian FP16 scale and a ring of K-bit symbols for any K in 1..8.
///
/// Stream bits [i*K, (i+1)*K) are the low K bits of position i's 16-bit trellis state; the
/// state's upper bits are the symbols of the preceding positions, K bits each, tail-biting
/// (mod dim). This is the exl3_ngram_trellis format written by exllamav3's util/convert_ngram.py
/// for every supported quantization width, not just K = 8.
pub fn decodeK(packed_row: []const u8, head_bias: []const u8, out: []f16, k: u8) !void {
    const dim = out.len;
    if (dim == 0 or k == 0 or k > 8) return error.BadExl3NgramRow;
    const total_bits = dim * @as(usize, k);
    if (total_bits % 16 != 0) return error.BadExl3NgramRow;
    const words_len = 1 + total_bits / 16;
    if (packed_row.len != words_len * 2) return error.BadExl3NgramRow;
    if (head_bias.len != dim * 2) return error.BadExl3NgramRow;
    const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, packed_row[0..2], .little))));
    const stream_words = words_len - 1;
    const jcount: u8 = (15 + k) / k;
    for (out, 0..) |*value, i| {
        var state: u32 = 0;
        var j: u8 = 0;
        while (j < jcount) : (j += 1) {
            const pos = (i + dim - (@as(usize, j) % dim)) % dim;
            const bit = pos * @as(usize, k);
            const w0: u32 = std.mem.readInt(u16, packed_row[2 + (bit >> 4) * 2 ..][0..2], .little);
            const w1i = ((bit >> 4) + 1) % stream_words;
            const w1: u32 = std.mem.readInt(u16, packed_row[2 + w1i * 2 ..][0..2], .little);
            const window = w0 | (w1 << 16);
            const symbol = (window >> @intCast(bit & 15)) & ((@as(u32, 1) << @intCast(k)) - 1);
            state |= symbol << @intCast(@as(u32, j) * k);
        }
        const decoded: f32 = @floatCast(format.codebookValue(.mul1, @truncate(state)));
        const bias: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, head_bias[i * 2 ..][0..2], .little))));
        value.* = @floatCast(@mulAdd(f32, decoded, scale, bias));
    }
}

test "EXL3 n-gram rows use their last symbol at the first output and apply the head bias" {
    const row = [_]u8{ 0, 0x38, 0, 1, 2, 0, 0xff };
    const bias = [_]u8{ 0, 0x34, 0, 0x34, 0, 0x34, 0, 0x34, 0, 0x34 };
    var out: [5]f16 = undefined;
    try decode8(&row, &bias, &out);
    const bits: [5]u16 = @bitCast(out);
    try std.testing.expectEqualSlices(u16, &.{ 0x35ef, 0x3890, 0x3a22, 0x1840, 0x395a }, &bits);
    try std.testing.expectError(error.BadExl3NgramRow, decode8(row[0..6], &bias, &out));
    try std.testing.expectError(error.BadExl3NgramRow, decode8(&row, bias[0..9], &out));
}

test "EXL3 n-gram K4 rows decode bit-exactly against the reference golden vectors" {
    const golden = @import("exl3_ngram_k4_golden.zig");
    const rows = [_][]const u8{ &golden.row0, &golden.row1, &golden.row2, &golden.row3 };
    const expects = [_][]const u16{ &golden.expect0, &golden.expect1, &golden.expect2, &golden.expect3 };
    for (rows, expects) |row, expect| {
        var out: [128]f16 = undefined;
        try decodeK(row, &golden.bias, &out, 4);
        const bits: [128]u16 = @bitCast(out);
        try std.testing.expectEqualSlices(u16, expect, &bits);
    }
    var out: [128]f16 = undefined;
    try std.testing.expectError(error.BadExl3NgramRow, decodeK(golden.row0[0..65], &golden.bias, &out, 4));
    try std.testing.expectError(error.BadExl3NgramRow, decodeK(&golden.row0, golden.bias[0..254], &out, 4));
    try std.testing.expectError(error.BadExl3NgramRow, decodeK(&golden.row0, &golden.bias, &out, 0));
    try std.testing.expectError(error.BadExl3NgramRow, decodeK(&golden.row0, &golden.bias, &out, 9));
}

test "decodeK at K8 matches decode8 exactly" {
    // 16 rows of pseudo-random K8 bytes; scale word non-zero
    var prng = std.Random.DefaultPrng.init(0x4C4A);
    const rand = prng.random();
    var packed_row: [130]u8 = undefined;
    var bias: [256]u8 = undefined;
    for (0..16) |_| {
        rand.bytes(&packed_row);
        rand.bytes(&bias);
        var out8: [128]f16 = undefined;
        var outk: [128]f16 = undefined;
        try decode8(&packed_row, &bias, &out8);
        try decodeK(&packed_row, &bias, &outk, 8);
        try std.testing.expectEqualSlices(u16, &@as([128]u16, @bitCast(out8)), &@as([128]u16, @bitCast(outk)));
    }
}
