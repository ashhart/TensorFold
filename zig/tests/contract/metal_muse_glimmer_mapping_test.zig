//! Metal launch-map registration tests for Muse Glimmer 1.5 EXL3 attention kernels.
const std = @import("std");
const registry = @import("contract").registry;
const launches = @import("metal_limits.zig");

test "Metal launch map: Muse Glimmer 0-ULP GQA=16 Split-K attention launches fit M1-M5 and resolve" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "muse_glimmer exl3 gqa16 ")) continue;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 4096), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "Metal launch map: Muse Glimmer opt-in NAX GQA=16 Split-K attention launches require tensor units and resolve" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "muse_glimmer exl3 tree_nax ")) continue;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 64), d.threads);
        try std.testing.expectEqual(@as(u32, 0), d.tg_memory);
        try std.testing.expectEqual(@as(u32, 64), d.reserved);
        try std.testing.expect(!d.offline);
        try std.testing.expect(!launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "Metal launch map: Muse Glimmer 0-ULP 1-pass GQA-4 sliding tree launch fits M1-M5 and resolves" {
    var count: usize = 0;
    for (registry.all_metal) |d| {
        if (!std.mem.startsWith(u8, d.name, "muse_glimmer exl3 tree_gqa_block ")) continue;
        try launches.requireMapped(d);
        try std.testing.expectEqual(@as(u32, 128), d.threads);
        try std.testing.expectEqual(@as(u32, 8320), d.tg_memory);
        try std.testing.expect(d.offline);
        try std.testing.expect(launches.supported(.{ .units = false }, d, false));
        try std.testing.expect(launches.supported(.{ .units = true }, d, false));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), count);
}
