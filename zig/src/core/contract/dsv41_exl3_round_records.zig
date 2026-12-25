//! DeepSeek-V4.1's opt-in TF_DSV41_EXL3_ROUND launches: the lane loads on tensor units alone (M5 and later).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

const base = "dsv41 exl3 round ";

/// A sums kernel: 8 simdgroups a 32-column tile, their 16 KiB of trellis words then of 64-bit partial sums.
fn sums(comptime name: []const u8) M {
    return .{ .name = base ++ "units " ++ name, .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false };
}

pub const records = [_]M{
    .{ .name = base ++ "units tf_dsv41_x3r_clear", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = base ++ "units tf_dsv41_x3r_prep", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    sums("tf_dsv41_x3r_12_1"),
    sums("tf_dsv41_x3r_12_2"),
    sums("tf_dsv41_x3r_12_3"),
    sums("tf_dsv41_x3r_12_4"),
    sums("tf_dsv41_x3r_16_1"),
    sums("tf_dsv41_x3r_16_2"),
    sums("tf_dsv41_x3r_16_3"),
    sums("tf_dsv41_x3r_16_4"),
    // plain Metal after core's walk source; the source reserves its threads
    .{ .name = base ++ "wide tf_dsv41_x3r_wide", .threads = 32, .tg_memory = 640, .reserved = 32 },
    // 16 simdgroups a 16-column tile: the rotated row, then each slice's 64-bit sums and its flags
    .{ .name = base ++ "row tf_dsv41_x3r_row", .threads = 512, .tg_memory = 21648, .reserved = 512 },
};

test "DeepSeek-V4.1's TF_DSV41_EXL3_ROUND launches fit every Apple GPU family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
