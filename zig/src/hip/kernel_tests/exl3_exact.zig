//! The serial replacement gate compares raw bytes, without a numerical tolerance.
const std = @import("std");
pub fn require(want: []const u8, got: []const u8) error{SerialMismatch}!void {
    if (!std.mem.eql(u8, want, got)) return error.SerialMismatch;
}
test "EXL3 exact gate rejects a deliberately wrong one-BF16-ULP output" {
    const want = [_]u16{ 0x3f80, 0x4000 };
    const bad = [_]u16{ 0x3f81, 0x4000 };
    try require(std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&want));
    try std.testing.expectError(error.SerialMismatch, require(std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&bad)));
    try std.testing.expectError(error.SerialMismatch, require(std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&bad)[0..2]));
}
