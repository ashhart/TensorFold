//! FITQ 2.0 grouped MoE Metal launches; compiler reflection and device exactness remain separate gates.
const M = @import("limits.zig").MetalLaunch;

pub const metal = [_]M{
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_fq3p5_ns_sg1", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_fq3p5_ns_sg2", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_fq3p5_ns_sg4", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_fq3p5_4r_sg1", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_fq3p5_grp_b2", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_fq3p5_grp_b4", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_fq5_ns_sg2", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_fq6_ns_sg2", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_gemv_plain8", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_mid_clamped_relu2", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_mid_swiglu", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_reduce_sk_rot128", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 tf_fitq2_moe_weighted_combine", .threads = 128, .reserved = 128, .tg_memory = 0 },
};
