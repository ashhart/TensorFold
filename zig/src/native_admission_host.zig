//! The production Metal admission helpers executed without device opens.
test {
    _ = @import("native/spark25_admission.zig");
    _ = @import("native/inkling2_admission.zig");
}

const std = @import("std");
test "Metal capabilities: Spark retained bytes leave the same room for streams and prompt state" {
    const Buffer = struct {
        bytes: usize,
        pub fn length(b: @This()) usize {
            return b.bytes;
        }
    };
    const copies = [_]Buffer{ .{ .bytes = 3 << 30 }, .{ .bytes = 2 << 30 } };
    const inverse = [_]Buffer{ .{ .bytes = 256 }, .{ .bytes = 256 } };
    const resident = @import("native/spark25_admission.zig").retainedBytes(4 << 30, copies, inverse);
    const room = try @import("families/spark25/metal_budget.zig").caches(32 << 30, 32 << 30, null, resident + 1024);
    try std.testing.expectEqual(@as(u64, (13 << 30) - 1536), room);
}
