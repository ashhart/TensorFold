//! Every registered Semi-AR BF16 Metal launch resolves to inkling2_semiar and reserves its threads.
const std = @import("std");
const registry = @import("contract").registry;
const launches = @import("metal_limits.zig");

test "Metal launch map: every Semi-AR BF16 launch resolves to inkling2_semiar and reserves its threads" {
    var count: usize = 0;
    const a = std.testing.allocator;
    const text = @import("inkling2_metal").inkling2_semiar;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "metal inkling2 semiar ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(d.threads, d.reserved);
        const fun = d.name[std.mem.lastIndexOfScalar(u8, d.name, ' ').? + 1 ..];
        const declaration = try std.fmt.allocPrint(a, "max_total_threads_per_threadgroup({d})]] void {s}(", .{ d.threads, fun });
        defer a.free(declaration);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, declaration));
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 19), count);
}
