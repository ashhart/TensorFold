//! Host ABI checks for the one-token six-projection launch.
const std = @import("std");
const plan = @import("decode_projection_plan.zig");

test "six-way decode projection preserves the six scalar grids and arguments" {
    const ns = [6]u32{ 384, 128, 128, 48, 3, 384 };
    const a = plan.makeArgs(ns, @splat(2304));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(plan.Args, "mv"));
    try std.testing.expectEqual(@as(usize, 124), @sizeOf(plan.Args));
    try std.testing.expectEqual([7]u32{ 0, 48, 64, 80, 86, 87, 135 }, a.group_starts);
    for (a.mv, ns, 0..) |mv, n, i| {
        try std.testing.expectEqual(@as(u32, 1), mv.rows);
        try std.testing.expectEqual(n, mv.n);
        try std.testing.expectEqual(@as(u32, 2304), mv.k);
        try std.testing.expectEqual(n, mv.ldy);
        const groups = a.group_starts[i + 1] - a.group_starts[i];
        try std.testing.expectEqual((n + 7) / 8, groups);
    }
    const rows = 384 + 128 + 128 + 48 + 3 + 384;
    try std.testing.expectEqual(@as(u32, 1075), rows);
}
