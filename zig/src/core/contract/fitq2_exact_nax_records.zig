//! Gate 5 launch records for exact-rounded FITQ 2.0 Metal 3.2 decode and Metal 4.0 NAX prefill.
const M = @import("limits.zig").MetalLaunch;

pub const metal = [_]M{
    .{ .name = "Metal FITQ2 EXACT tf_fq2_exact_encode_rows", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 EXACT tf_fq2_exact_dec_fq5", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 EXACT tf_fq2_exact_dec_fq6", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 EXACT tf_fq2_exact_dec_gen", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 EXACT tf_fq2_exact_reduce_sk", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 EXACT tf_fq2_exact_kulisch_fb", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 EXACT MOE tf_fq2_exact_moe_dec_fq3p5", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 EXACT MOE tf_fq2_exact_moe_reduce_sk", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 EXACT MOE tf_fq2_exact_moe_kulisch_fb", .threads = 64, .reserved = 64, .tg_memory = 0 },
    .{ .name = "Metal FITQ2 NAX tf_fq2_nax_fq5_s3_8sg", .threads = 256, .reserved = 256, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX tf_fq2_nax_fq5_s4_8sg", .threads = 256, .reserved = 256, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX tf_fq2_nax_fq6_s3_8sg", .threads = 256, .reserved = 256, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX tf_fq2_nax_fq6_s4_8sg", .threads = 256, .reserved = 256, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX tf_fq2_nax_gen_s3_4sg", .threads = 128, .reserved = 128, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX tf_fq2_nax_gen_s4_4sg", .threads = 128, .reserved = 128, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX MOE tf_fq2_nax_moe_32x64_s3", .threads = 128, .reserved = 128, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX MOE tf_fq2_nax_moe_32x64_s4", .threads = 128, .reserved = 128, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX MOE tf_fq2_nax_moe_64x64_s3", .threads = 128, .reserved = 128, .tg_memory = 8192 },
    .{ .name = "Metal FITQ2 NAX MOE tf_fq2_nax_moe_64x64_s4", .threads = 128, .reserved = 128, .tg_memory = 8192 },
};
