//! A publisher reference's frozen FP32 rotary frequencies, stored as IEEE words, read at compile time.
const std = @import("std");

/// Parse the publisher reference's frozen FP32 rotary frequencies.
pub fn referenceWords(comptime n: usize, comptime words: []const u8) [n]f32 {
    @setEvalBranchQuota(20_000);
    var out: [n]f32 = undefined;
    var it = std.mem.tokenizeAny(u8, words, ", \n");
    for (&out) |*v| v.* = @bitCast(std.fmt.parseInt(u32, it.next().?, 0) catch unreachable);
    if (it.next() != null) @compileError("too many rotary frequencies");
    return out;
}

test "rotary words: the frozen words read back as the f32 values they spell" {
    const got = comptime referenceWords(2, "0x3f800000\n0x3f3f6d43\n");
    try std.testing.expectEqual(@as(f32, 1.0), got[0]);
    try std.testing.expectEqual(@as(u32, 0x3f3f6d43), @as(u32, @bitCast(got[1])));
}
