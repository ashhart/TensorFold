//! Host-side ABI and launch-budget tests for high-grid decode loop controllers.
const std = @import("std");
const loop_w8 = @import("metal_exl3/decode_loop_w8.zig");

test "inkling2 decode loop: loop controller ABI and grid bounds" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(loop_w8.LoopArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(loop_w8.NormArgs));
    try std.testing.expectEqual(@as(u32, 64), loop_w8.max_rows);
    try std.testing.expectEqual(@as(u32, 2304), loop_w8.hidden);
    try std.testing.expectEqual(@as(u32, 64), loop_w8.rank);
}
