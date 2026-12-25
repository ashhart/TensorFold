//! DeepSeek-V4.1's opt-in TF_DSV41_EXL3_EXACT launches: the lane loads on tensor units alone (M5 and later).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

const base = "dsv41 exl3 exact ";

/// A sums kernel: 8 simdgroups a 32-column tile, their 16 KiB of trellis words then of 64-bit partial sums.
fn sums(comptime name: []const u8) M {
    return .{ .name = base ++ "units " ++ name, .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false };
}

pub const records = [_]M{
    .{ .name = base ++ "units tf_dsv41_x3x_prep", .threads = 32, .tg_memory = 2560, .reserved = 32, .offline = false },
    sums("tf_dsv41_x3x_12_1"),
    sums("tf_dsv41_x3x_12_2"),
    sums("tf_dsv41_x3x_12_3"),
    sums("tf_dsv41_x3x_12_4"),
    sums("tf_dsv41_x3x_16_1"),
    sums("tf_dsv41_x3x_16_2"),
    sums("tf_dsv41_x3x_16_3"),
    sums("tf_dsv41_x3x_16_4"),
    // plain Metal after core's walk source; the source reserves their threads
    .{ .name = base ++ "walk tf_dsv41_x3x_colnorm", .threads = 32, .tg_memory = 640, .reserved = 32 },
    .{ .name = base ++ "walk tf_dsv41_x3x_redo", .threads = 128, .tg_memory = 256, .reserved = 128 },
};

test "DeepSeek-V4.1's TF_DSV41_EXL3_EXACT launches fit every Apple GPU family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
