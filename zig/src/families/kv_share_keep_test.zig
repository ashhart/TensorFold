const std = @import("std");

const callers = [_]struct { name: []const u8, source: []const u8 }{
    .{ .name = "spark25", .source = @embedFile("spark25/backend.zig") },
    .{ .name = "kolibri1", .source = @embedFile("kolibri1/backend.zig") },
    .{ .name = "dory", .source = @embedFile("dory/cuda_backend.zig") },
};

test "TF_KV_SHARE callers fail a pass whose prompt pages are not kept" {
    for (callers) |c| {
        try std.testing.expect(std.mem.indexOf(u8, c.source, "try x.keepPages(pr, s, l, end)") != null);
        try std.testing.expect(std.mem.indexOf(u8, c.source, "prompt pages not kept") == null);
    }
}
