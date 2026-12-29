//! FITQ 2.0 scalar file-tile launches; M1/M2 ceilings measured via metal-tt offline limits.
const M = @import("limits.zig").MetalLaunch;
pub const metal = [_]M{
    .{ .name = "Metal FITQ2 tf_metal_fitq2_dequant", .threads = 128, .reserved = 128, .m1 = 128, .m2 = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_metal_fitq2_rot_in_bf16", .threads = 128, .reserved = 128, .m1 = 128, .m2 = 128, .tg_memory = 2048 },
    .{ .name = "Metal FITQ2 tf_metal_fitq2_dense_bf16", .threads = 128, .reserved = 128, .m1 = 128, .m2 = 128, .tg_memory = 4096 },
    .{ .name = "Metal FITQ2 tf_metal_fitq2_moe_bf16", .threads = 128, .reserved = 128, .m1 = 128, .m2 = 128, .tg_memory = 2048 },
    .{ .name = "Metal FITQ2 tf_metal_fitq2_moe_gu_swiglu_bf16", .threads = 128, .reserved = 128, .m1 = 128, .m2 = 128, .tg_memory = 4096 },
    .{ .name = "Metal FITQ2 tf_metal_fitq2_moe_mix_bf16", .threads = 128, .reserved = 128, .m1 = 128, .m2 = 128, .tg_memory = 0 },
};
