//! NemoChonk Metal EXL3 & FITQ 2.0 launches: 10 Metal 3 helpers (M1-M5) + 73 Metal 4 NAX launches (M5+).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    // Metal 3 rotations & MoE bucketing/gather/epilogue/combine (M1-M5, offline checked).
    .{ .name = "nemochonk exl3 dense nc_exl3_rot_in", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "nemochonk exl3 dense nc_exl3_rot_out", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "nemochonk exl3 dense nc_exl3_rot_out_relu2_rot_in", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "nemochonk exl3 moe_plan nc_xp_exl3_bucket", .threads = 256, .tg_memory = 4160, .reserved = 256 },
    .{ .name = "nemochonk exl3 moe_plan nc_xp_exl3_gather_x", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "nemochonk exl3 moe_plan nc_xp_exl3_w2_out", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "nemochonk exl3 moe_plan nc_xp_exl3_combine_norm_bf16", .threads = 128, .tg_memory = 16, .reserved = 128 },
    .{ .name = "nemochonk exl3 fq2_dense nc_fq2_rot_out", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "nemochonk exl3 fq2_dense nc_fq2_rot_out_relu2_rot_in", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "nemochonk exl3 fq2_moe_dec nc_xp_fq2_w2_out", .threads = 32, .tg_memory = 0, .reserved = 32 },

    // Metal 4 NAX EXL3 dense matmul + dequantizer (Apple10/M5+ tensor units only).
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_m2", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_m4", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_sk4_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_sk4_m2", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_sk4_m4", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_sk4_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_sk4_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_sk4_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_m2", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_m4", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_sk4_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_sk4_m2", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_sk4_m4", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_sk4_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_sk4_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_sk4_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k4_deq_f16", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "nemochonk exl3 nax dense nc_exl3_k3_deq_f16", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },

    // Metal 4 NAX EXL3 dense prefill fused GEMM (64x128 tile, bit-exact K-split).
    .{ .name = "nemochonk exl3 nax dense_prefill nc_exl3_fp16_gemm_out", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax dense_prefill nc_exl3_fp16_gemm_relu2_rot", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },

    // Metal 4 NAX EXL3 pruned MoE decode/verify (fused W1 act_rot_in + W2).
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_w1_act_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_w1_act_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_w1_act_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_w1_act_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_k3_w1_act_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_k3_w1_act_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_k3_w1_act_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_k3_w1_act_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_w2_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_w2_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_w2_m16", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_w2_m32", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_k3_w2_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_k3_w2_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_k3_w2_m16", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_dec nc_xp_exl3_k3_w2_m32", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },

    // Metal 4 NAX EXL3 pruned MoE p128 prefill (bit-exact K-split).
    .{ .name = "nemochonk exl3 nax moe_prefill nc_xp_exl3_w1_p128_act", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_prefill nc_xp_exl3_k3_w1_p128_act", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_prefill nc_xp_exl3_w2_p128_out", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax moe_prefill nc_xp_exl3_k3_w2_p128_out", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },

    // Metal 4 NAX FITQ 2.0 Fq3 dense matmul, dequantizer, and prefill GEMM (Apple10/M5+ tensor units only).
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_m2", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_m4", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_sk4_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_sk4_m2", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_sk4_m4", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_sk4_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_sk4_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_sk4_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_k3_deq_f16", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_fp16_gemm_out", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_dense nc_fq2_fp16_gemm_relu2_rot", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },

    // Metal 4 NAX FITQ 2.0 Fq2p5 pruned MoE decode/verify and p128 prefill (bit-exact K-split).
    .{ .name = "nemochonk exl3 nax fq2_moe_dec nc_xp_fq2_k2p5_w1_act_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_dec nc_xp_fq2_k2p5_w1_act_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_dec nc_xp_fq2_k2p5_w1_act_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_dec nc_xp_fq2_k2p5_w1_act_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_dec nc_xp_fq2_k2p5_w2_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_dec nc_xp_fq2_k2p5_w2_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_dec nc_xp_fq2_k2p5_w2_m16", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_dec nc_xp_fq2_k2p5_w2_m32", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_prefill nc_xp_fq2_k2p5_w1_p128_act", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "nemochonk exl3 nax fq2_moe_prefill nc_xp_fq2_k2p5_w2_p128_out", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
};

test "the NemoChonk Metal EXL3 launches fit every supported Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
