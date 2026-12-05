//! The 8-bit MUL1 row format used by EXL3 n-gram tables. Matrix tiles use a different layout.
const std = @import("std");
const format = @import("exl3_format.zig");

/// A little-endian FP16 scale followed by one byte per value. The previous byte,
/// wrapping at the beginning of the row, supplies the high bits of the trellis state.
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
