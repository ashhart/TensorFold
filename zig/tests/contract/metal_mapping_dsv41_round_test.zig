//! TF_DSV41_EXL3_ROUND's launches walk the launch resolver; metal_mapping_test.zig runs this file.
const std = @import("std");
const registry = @import("contract").registry;
const launches = @import("metal_limits.zig");

test "Metal launch map: the opt-in TF_DSV41_EXL3_ROUND launches are mapped, the tensor-unit ten M5-only" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "dsv41 exl3 round ")) continue;
        count += 1;
        try launches.requireMapped(d);
        try std.testing.expectEqual(d.threads, d.reserved);
        const units = std.mem.startsWith(u8, d.name, "dsv41 exl3 round units ");
        try std.testing.expectEqual(!units, d.offline);
        try std.testing.expectEqual(!units, launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
    }
    try std.testing.expectEqual(@as(usize, 12), count);
}
