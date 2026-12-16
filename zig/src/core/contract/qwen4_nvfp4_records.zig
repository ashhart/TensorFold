//! Qwen4's indexed NVFP4 expert launches (metal_nvfp4_experts.zig); each source reserves its threads.
const limits = @import("limits.zig");
pub const metal = [_]limits.MetalLaunch{
    .{ .name = "qwen4-native nvfp4 qwen4_nvfp4_experts", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native nvfp4 qwen4_nvfp4_experts_fast", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native nvfp4 qwen4_nvfp4_group_slots", .threads = 256, .reserved = 256, .tg_memory = 512 * 4 + 512 * 2 },
    .{ .name = "qwen4-native nvfp4 qwen4_nvfp4_experts_grouped", .threads = 128, .reserved = 128, .tg_memory = 0 },
};
