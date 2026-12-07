//! Repetition sampling launches with nvcc 13.0.88 compiled usage receipts across sm_80/86/89/120/121.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "sample tf_draw_repetition", .symbol = "tf_draw_repetition", .image = "sample", .threads = 1024 }, .usage = .{ .{ .regs = 64, .static = 9752, .bound = 1024 }, .{ .regs = 64, .static = 9752, .bound = 1024 }, .{ .regs = 64, .static = 9752, .bound = 1024 }, .{ .regs = 64, .static = 9752, .bound = 1024 }, .{ .regs = 64, .static = 9752, .bound = 1024 } }, .later_pending = true },
    .{ .launch = .{ .name = "sample tf_greedy_repetition", .symbol = "tf_greedy_repetition", .image = "sample", .threads = 1024 }, .usage = .{ .{ .regs = 25, .static = 9752, .bound = 1024 }, .{ .regs = 26, .static = 9752, .bound = 1024 }, .{ .regs = 26, .static = 9752, .bound = 1024 }, .{ .regs = 36, .static = 9752, .bound = 1024 }, .{ .regs = 36, .static = 9752, .bound = 1024 } }, .later_pending = true },
};

test "repetition launch resources are recorded for nvcc 13.0 and later releases remain pending" {
    for (records) |r| {
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, false));
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCudaAt(std.testing.allocator, &.{r}, .{ .major = 13, .minor = 0 }, false));
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |release|
            try std.testing.expectEqualDeep(registry.none, registry.usageFor(r, release));
        var found: usize = 0;
        for (registry.all_cuda) |entry| if (std.mem.eql(u8, entry.launch.name, r.launch.name)) {
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}
