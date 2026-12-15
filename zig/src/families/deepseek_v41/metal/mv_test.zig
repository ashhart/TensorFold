//! mv.zig's loader on a counting Metal stand-in: std.testing.allocator holds every pipeline it makes.
const std = @import("std");
const mv = @import("mv");
const mtl = @import("metal");

test "DeepSeek-V4.1 Metal mv pipelines: a failure at any pipeline releases the ones made before it, once each" {
    for (0..mv.names.len + 1) |k| {
        mtl.made = 0;
        mtl.fail_at = if (k < mv.names.len) k else null;
        if (mv.Pipelines.loadSource(.{}, "")) |loaded| {
            var p = loaded;
            try std.testing.expectEqual(mv.names.len, mtl.made);
            p.deinit();
        } else |err| {
            try std.testing.expectEqual(error.PipelineFailed, err);
            try std.testing.expectEqual(k, mtl.made);
        }
        try std.testing.expectEqual(@as(usize, 0), mtl.libraries);
    }
}
