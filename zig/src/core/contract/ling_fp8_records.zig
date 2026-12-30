//! Ling Metal 4.1 native FP8 NAX MoE launches (moe_fp8_nax41.metal): 128 threads, 64 B slot_ids TGSM.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "metal ling moe_fp8_nax tf_ling_fp8_moe_gu_nax41", .threads = 128, .tg_memory = 64, .reserved = 128, .offline = false },
    .{ .name = "metal ling moe_fp8_nax tf_ling_fp8_moe_down_nax41", .threads = 128, .tg_memory = 64, .reserved = 128, .offline = false },
};

test "Ling Metal 4.1 FP8 NAX MoE launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
