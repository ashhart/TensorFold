//! Exact comparisons retain all floating-point bits, including signed zero and NaN payloads.
const std = @import("std");

pub fn rowsEqual(x: []const []const f32, y: []const []const f32) bool {
    if (x.len != y.len) return false;
    for (x, y) |a, b| if (!std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b))) return false;
    return true;
}

pub fn runsEqual(x: anytype, y: anytype) bool {
    return std.mem.eql(u32, x.tokens, y.tokens) and std.mem.eql(u32, x.positions, y.positions) and rowsEqual(x.rows, y.rows);
}

pub fn require(equal: bool) !void {
    if (!equal) return error.HandoffNotExact;
}

test "handoff comparison: signed zero, NaN payloads, row lengths, positions and final tokens" {
    const nan: f32 = @bitCast(@as(u32, 0x7fc00001));
    const other_nan: f32 = @bitCast(@as(u32, 0x7fc00002));
    const row = [_]f32{ 3, 0, nan };
    const same = [_][]const f32{&row};
    try std.testing.expect(rowsEqual(&same, &same));
    for ([_][]const f32{ &.{ 3, -0.0, nan }, &.{ 3, 0, other_nan }, &.{ 3, 0 } }) |changed| {
        try std.testing.expectError(error.HandoffNotExact, require(rowsEqual(&same, &.{changed})));
    }
    const Sample = struct { tokens: []const u32, positions: []const u32, rows: []const []const f32 };
    const base: Sample = .{ .tokens = @as([]const u32, &.{ 1, 2 }), .positions = @as([]const u32, &.{ 10, 11 }), .rows = &same };
    try require(runsEqual(base, base));
    var changed = base;
    changed.tokens = &.{ 1, 3 };
    try std.testing.expectError(error.HandoffNotExact, require(runsEqual(base, changed)));
    changed = base;
    changed.positions = &.{ 10, 12 };
    try std.testing.expectError(error.HandoffNotExact, require(runsEqual(base, changed)));
}
