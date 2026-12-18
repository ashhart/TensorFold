//! FITQ scalar file-tile launches; compiler reflection and device exactness remain separate gates.
const M = @import("limits.zig").MetalLaunch;
pub const metal = [_]M{
    .{ .name = "Metal FITQ tf_metal_fitq_dequant", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ tf_metal_fitq_rot_128", .threads = 128, .reserved = 128, .tg_memory = 512 },
    .{ .name = "Metal FITQ tf_metal_fitq_rot_256", .threads = 128, .reserved = 128, .tg_memory = 1024 },
    .{ .name = "Metal FITQ tf_metal_fitq_rot_512", .threads = 128, .reserved = 128, .tg_memory = 2048 },
    .{ .name = "Metal FITQ tf_metal_fitq_gemv_bf16", .threads = 128, .reserved = 128, .tg_memory = 4096 },
    .{ .name = "Metal FITQ tf_metal_fitq_moe_gemv_bf16", .threads = 128, .reserved = 128, .tg_memory = 4096 },
};
