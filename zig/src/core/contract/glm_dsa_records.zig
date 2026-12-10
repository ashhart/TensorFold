//! GLM-5.3's single-Mac Metal launches (tests/contract/metal_glm_dsa.zig): their threads and threadgroup bytes.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    // the M5 NAX kernels reserve the threads they launch and build only on a Mac with tensor units
    .{ .name = "glm dsa m5 glm_dense_m5_1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "glm dsa m5 glm_exl3_matmul_gu2_m5", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "glm dsa m5 glm_mla_attend_m5", .threads = 256, .tg_memory = 19840, .reserved = 256, .offline = false },
    // the DFlash2 library builds on every Mac
    .{ .name = "glm dsa df2 glm_df2_tap_capture", .threads = 256, .tg_memory = 0, .reserved = 256 },
};

test "the GLM-5.3 single-Mac launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
