//! Paired shader outputs compare raw bytes, including NaN payloads and zero signs.
const std = @import("std");
pub fn exact(want: []const u8, got: []const u8) !void {
    if (!std.mem.eql(u8, want, got)) return error.NormPairBits;
}
test "norm paired bytes: every changed bit remains visible, including exceptional payloads" {
    const words = [_]u32{ 0x80000000, 0x7fc10000, 0xffc50000, 0x7f800000, 0xff800000, 0x3f800000 };
    const original = std.mem.asBytes(&words);
    try exact(original, original);
    var changed = original.*;
    for (0..changed.len) |at| for (0..8) |shift| {
        const mask = @as(u8, 1) << @as(u3, @intCast(shift));
        changed[at] ^= mask;
        try std.testing.expectError(error.NormPairBits, exact(original, &changed));
        changed[at] ^= mask;
    };
    try std.testing.expectError(error.NormPairBits, exact(original, original[0 .. original.len - 1]));
}
