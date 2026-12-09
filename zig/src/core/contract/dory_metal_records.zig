//! Dory 1.0 Metal launches: 41 Metal 4 NAX tensor-op records + 46 Metal 3 pre-M5 (<= 8 KiB TG) records.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    // Metal 4 NAX tensor-op kernels (strictly guarded by device.tensorUnits())
    .{ .name = "metal dory exl3_nax tf_dory_exl3_rot_in", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_m2", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_m4", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_pf", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_sk4_m1", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_sk4_m2", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_sk4_m4", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_sk4_m8", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_sk4_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_sk4_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_sk4_pf", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_gu_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_gu_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_gu_pf", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_qkvg_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_qkvg_m32", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_qkvg_pf", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_exl3_k4_deq_f16", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = "metal dory exl3_nax tf_dory_fp16_gemm_f32", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_nvfp4_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_nvfp4_pf", .threads = 128, .tg_memory = 4608, .reserved = 128, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_nvfp4_pair_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_nvfp4_pair_pf", .threads = 128, .tg_memory = 4608, .reserved = 128, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_nvfp4_qkv_m16", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_nvfp4_qkv_pf", .threads = 128, .tg_memory = 4608, .reserved = 128, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_nvfp4_sk4_m16", .threads = 128, .tg_memory = 4096, .reserved = 128, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_nvfp4_sk4_pf", .threads = 128, .tg_memory = 4608, .reserved = 128, .offline = false },
    .{ .name = "metal dory nvfp4_nax tf_dory_df_attn_nax_split", .threads = 128, .tg_memory = 4864, .reserved = 128, .offline = false },
    .{ .name = "metal dory prompt_nax dory_prompt_attention", .threads = 256, .tg_memory = 18432, .reserved = 256, .offline = false },
    .{ .name = "metal dory prompt_nax dory_prompt_attention_split", .threads = 256, .tg_memory = 18432, .reserved = 256, .offline = false },
    .{ .name = "metal dory prompt_nax dory_prompt_attention_merge", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = "metal dory prompt_nax dory_prompt_attention_merge_gate_l2_rot", .threads = 512, .tg_memory = 128, .reserved = 512, .offline = false },
    .{ .name = "metal dory fp8_head_nax tf_dory_fp8_head_nax_r8", .threads = 192, .tg_memory = 5120, .reserved = 192, .offline = false },
    .{ .name = "metal dory fp8_head_nax tf_dory_fp8_head_nax_r16", .threads = 128, .tg_memory = 6144, .reserved = 128, .offline = false },
    .{ .name = "metal dory fp8_head_nax tf_dory_fp8_head_nax_r32", .threads = 192, .tg_memory = 8192, .reserved = 192, .offline = false },
    .{ .name = "metal dory fp8_head_nax tf_dory_fp8_head_nax_r64", .threads = 128, .tg_memory = 4608, .reserved = 128, .offline = false },
    .{ .name = "metal dory fp8_head_nax tf_dory_fp8_head_reduce_argmax", .threads = 1024, .tg_memory = 256, .reserved = 1024, .offline = false },
    // Pre-M5 Metal 3 EXL3 (4-SG Apple7/8 + 8-SG Apple9, all <= 8 KB TG mem)
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k4_m1", .threads = 128, .tg_memory = 1024, .reserved = 128 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k4_m4", .threads = 128, .tg_memory = 1024, .reserved = 128 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k4_m8", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k4_m16", .threads = 128, .tg_memory = 8192, .reserved = 128 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k4_m32", .threads = 128, .tg_memory = 8192, .reserved = 128 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k3_m16", .threads = 128, .tg_memory = 8192, .reserved = 128 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k5_m16", .threads = 128, .tg_memory = 8192, .reserved = 128 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k5_head_m1_argmax", .threads = 512, .tg_memory = 4096, .reserved = 512 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k5_head_m1_raw", .threads = 512, .tg_memory = 4096, .reserved = 512 },
    .{ .name = "dory exl3_m3_4sg tf_dory_exl3_m3_k5_head_m16_argmax", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    .{ .name = "dory exl3_m3_8sg tf_dory_exl3_m3_k4_m16", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    // Pre-M5 Metal 3 Block-FP8 LM head (all <= 8 KB TG mem)
    .{ .name = "dory fp8_m3 tf_dory_fp8_m3_r8", .threads = 128, .tg_memory = 6528, .reserved = 128 },
    .{ .name = "dory fp8_m3 tf_dory_fp8_m3_r16", .threads = 128, .tg_memory = 6912, .reserved = 128 },
    .{ .name = "dory fp8_m3 tf_dory_fp8_m3_r32", .threads = 256, .tg_memory = 6912, .reserved = 256 },
    .{ .name = "dory fp8_m3 tf_dory_fp8_m3_m1_argmax", .threads = 128, .tg_memory = 32, .reserved = 128 },
    .{ .name = "dory fp8_m3 tf_dory_fp8_m3_r16_argmax", .threads = 128, .tg_memory = 6912, .reserved = 128 },
    .{ .name = "dory fp8_m3 tf_dory_fp8_m3_r32_argmax", .threads = 256, .tg_memory = 6912, .reserved = 256 },
    .{ .name = "dory fp8_m3 tf_dory_fp8_m3_r64_argmax", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    // Pre-M5 Metal 3 2DSD-DFlash NVFP4 (all <= 8 KB TG mem)
    .{ .name = "dory nvfp4_m3 tf_dory_nvfp4_m3_m4", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory nvfp4_m3 tf_dory_nvfp4_m3_m16", .threads = 128, .tg_memory = 5632, .reserved = 128 },
    .{ .name = "dory nvfp4_m3 tf_dory_nvfp4_m3_pf", .threads = 128, .tg_memory = 6656, .reserved = 128 },
    .{ .name = "dory nvfp4_m3 tf_dory_nvfp4_m3_pf64", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    .{ .name = "dory nvfp4_m3 tf_dory_nvfp4_m3_qkv_pf", .threads = 128, .tg_memory = 6656, .reserved = 128 },
    .{ .name = "dory nvfp4_m3 tf_dory_nvfp4_m3_sk_pf32", .threads = 128, .tg_memory = 6656, .reserved = 128 },
    // Pre-M5 Metal 3 compact prompt attention (<= 6.0 KB TG mem <= 8 KB + 0 B Split-KV merge)
    .{ .name = "dory prompt_m3 dory_prompt_attention", .threads = 256, .tg_memory = 5120, .reserved = 256 },
    .{ .name = "dory prompt_m3 dory_prompt_attention_split", .threads = 256, .tg_memory = 5120, .reserved = 256 },
    .{ .name = "dory prompt_m3 dory_prompt_attention_gqa4", .threads = 512, .tg_memory = 6144, .reserved = 512 },
    .{ .name = "dory prompt_m3 dory_prompt_attention_gqa4_split", .threads = 512, .tg_memory = 6144, .reserved = 512 },
    .{ .name = "dory prompt_m3 dory_prompt_attention_merge", .threads = 32, .tg_memory = 0, .reserved = 32 },
    // Pre-M5 Metal 3 glue and compact GPU sampler (<= 4.6 KB TG mem <= 8 KB)
    .{ .name = "dory glue tf_dory_exl3_rot_swiglu_p1", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dory glue tf_dory_exl3_rot_swiglu_p2", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dory glue tf_dory_exl3_rot_qkvg_rope_l2", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dory glue tf_dory_exl3_rot_qkvg_rope_l2_batch", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dory glue tf_dory_exl3_rot_gate_l2_rot", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dory glue tf_dory_exl3_attn_gate_rot", .threads = 512, .tg_memory = 8192, .reserved = 512 },
    .{ .name = "dory glue tf_dory_decode_vec_gqa_gate", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory glue tf_dory_decode_vec_gqa_r2_gate", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory glue tf_dory_decode_vec_gqa_r4", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory glue tf_dory_decode_vec_gqa_r4_gate", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory glue tf_dory_decode_vec_gqa_batch_gate", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory glue tf_dory_decode_vec_gqa_batch_r2_gate", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory glue tf_dory_decode_vec_gqa_batch_r4", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory glue tf_dory_decode_vec_gqa_batch_r4_gate", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dory glue tf_dory_merge_vec_gate", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dory glue tf_dory_merge_vec_batch_gate", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dory glue tf_dory_exl3_rot_slerp_rot_tap", .threads = 640, .tg_memory = 384, .reserved = 1024 },
    .{ .name = "dory glue tf_dory_enter0_l2_rot", .threads = 640, .tg_memory = 128, .reserved = 1024 },
    .{ .name = "dory glue tf_dory_leave_enter_rot", .threads = 640, .tg_memory = 256, .reserved = 1024 },
    .{ .name = "dory glue tf_dory_leave_l2_rot", .threads = 640, .tg_memory = 128, .reserved = 1024 },
    .{ .name = "dory glue tf_dory_sample_full", .threads = 1024, .tg_memory = 4640, .reserved = 1024 },
};

test "Dory Metal launches reserve their threads and enforce the <=8 KiB decode/verify and Metal 3 TG ceilings" {
    for (records) |r| {
        try std.testing.expect(r.reserved >= r.threads);
        if (std.mem.startsWith(u8, r.name, "metal dory ")) {
            try std.testing.expect(!r.offline);
            if (!std.mem.startsWith(u8, r.name, "metal dory prompt_nax ")) {
                try std.testing.expect(r.tg_memory <= 8192);
            }
        } else {
            try std.testing.expect(r.tg_memory <= 8192);
        }
    }
}
