//! Retained Spark buffers belong in the fixed budget shared by live caches and prompt states.
const std = @import("std");
const budget = @import("../families/spark25/metal_budget.zig");

pub fn retainedBytes(checkpoint: u64, stacked: anytype, inverse: anytype) u64 {
    var bytes = checkpoint;
    for (stacked) |buffer| bytes += buffer.length();
    for (inverse) |buffer| bytes += buffer.length();
    return bytes;
}

test "Metal capabilities: Spark retained copies and inverse tables reduce all cache room" {
    const Buffer = struct {
        bytes: usize,
        fn length(b: @This()) usize {
            return b.bytes;
        }
    };
    const copies = [_]Buffer{ .{ .bytes = 3 << 30 }, .{ .bytes = 2 << 30 } };
    const inverse = [_]Buffer{ .{ .bytes = 256 }, .{ .bytes = 256 } };
    const resident = retainedBytes(4 << 30, copies, inverse);
    try std.testing.expectEqual(@as(u64, (9 << 30) + 512), resident);
    const room = try budget.caches(32 << 30, 32 << 30, null, resident + 1024);
    try std.testing.expectEqual(@as(u64, (13 << 30) - 1536), room);
}
