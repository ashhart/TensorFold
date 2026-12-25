//! DeepSeek-V4.1 Ozaki-II launches: 24 dense (M5), 26 small (M3.2), 14 MoE B2 (M5), and 9 MoE small (M3.2).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

const dense = "dsv41 exl3 ozaki dense ";
const small = "dsv41 exl3 ozaki small ";
const moe = "dsv41 exl3 ozaki moe ";
const moe_small = "dsv41 exl3 ozaki moe small ";

pub const records = [_]M{
    // 24 dense V2 S=6/7/8 CRT + batch + zero-sync fixup (M5-only, offline = false)
    .{ .name = dense ++ "tf_ozaki_tile_need", .threads = 256, .tg_memory = 32, .reserved = 256, .offline = false },
    .{ .name = dense ++ "tf_ozaki_tile_need_b", .threads = 256, .tg_memory = 32, .reserved = 256, .offline = false },
    .{ .name = dense ++ "tf_on_mm_128x64x128_4_n", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_mm_64x128x128_4_n", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_mm_128x64x128_4_n_b", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_mm_64x128x128_4_n_b", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_unpack_encode_h10_n_s8", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_unpack_encode_h12_n_s8", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_unpack_encode_h10_n_s8_b", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_unpack_encode_h12_n_s8_b", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_col_norm_h10", .threads = 128, .tg_memory = 10256, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_col_norm_h12", .threads = 128, .tg_memory = 10256, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_rot_enc_x_s8_v2", .threads = 128, .tg_memory = 10304, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_rot_enc_x_s8_v2_k8192", .threads = 128, .tg_memory = 16448, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_rot_enc_x_s8_v2_b", .threads = 128, .tg_memory = 10304, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_rot_enc_x_s8_v2_k8192_b", .threads = 128, .tg_memory = 16448, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_crt_ulong_rotate_out_s8", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = dense ++ "tf_ozaki_crt_ulong_vec_s8", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = dense ++ "tf_ozaki_crt_ulong_vec_s8_b", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = dense ++ "tf_ozaki_crt_ulong_rotate_out_s8_b", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = dense ++ "tf_ozaki_fixup_s8", .threads = 128, .tg_memory = 10768, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_fixup_s8_k8192", .threads = 128, .tg_memory = 16912, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_fixup_s8_b", .threads = 128, .tg_memory = 10768, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_fixup_s8_k8192_b", .threads = 128, .tg_memory = 16912, .reserved = 128, .offline = false },
    // 16 dense/shared exact small-row (pure Metal 3.2, offline = true)
    .{ .name = small ++ "tf_ozaki_small_r1_h10", .threads = 512, .tg_memory = 18560, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_r2_h10", .threads = 256, .tg_memory = 8320, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_r4_h10", .threads = 256, .tg_memory = 16640, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_r1_h12", .threads = 512, .tg_memory = 18560, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_r2_h12", .threads = 256, .tg_memory = 8320, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_r4_h12", .threads = 256, .tg_memory = 16640, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_out_r1_h10", .threads = 512, .tg_memory = 8736, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_out_r2_h10", .threads = 512, .tg_memory = 16928, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_out_r4_h10", .threads = 512, .tg_memory = 16928, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_out_r1_h12", .threads = 512, .tg_memory = 8736, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_out_r2_h12", .threads = 512, .tg_memory = 16928, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_out_r4_h12", .threads = 512, .tg_memory = 16928, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_fixup", .threads = 32, .tg_memory = 256, .reserved = 32, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_out_fixup", .threads = 32, .tg_memory = 256, .reserved = 32, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_rot_out", .threads = 32, .tg_memory = 256, .reserved = 32, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_swiglu", .threads = 32, .tg_memory = 256, .reserved = 32, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_batch_r1_h10", .threads = 512, .tg_memory = 12416, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_batch_r2_h10", .threads = 256, .tg_memory = 8320, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_batch_r4_h10", .threads = 256, .tg_memory = 16640, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_batch_r1_h12", .threads = 512, .tg_memory = 12416, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_batch_r2_h12", .threads = 256, .tg_memory = 8320, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_batch_r4_h12", .threads = 256, .tg_memory = 16640, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_batch_rot_out", .threads = 32, .tg_memory = 256, .reserved = 32, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_rot_enc_r1", .threads = 512, .tg_memory = 128, .reserved = 512, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_pre32_h10", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = true },
    .{ .name = small ++ "tf_ozaki_small_pre32_h12", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = true },
    // 14 MoE B2 radix-2048 + fused epilogues + zero-sync fixup (M5-only, offline = false)
    .{ .name = moe ++ "tf_ozaki_moe_plan", .threads = 512, .tg_memory = 2048, .reserved = 512, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_rot_enc_x_5120", .threads = 128, .tg_memory = 10336, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_tile_need", .threads = 256, .tg_memory = 1536, .reserved = 256, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_fixup_b2", .threads = 128, .tg_memory = 10256, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_gemm_h5_bm32_b2_high", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_gemm_h5_bm16_b2_high", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_gemm_h6_bm32_b2_high", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_gemm_h6_bm16_b2_high", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_gemm_h5_bm32_b2", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_gemm_h5_bm16_b2", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_gemm_h6_bm32_b2", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_gemm_h6_bm16_b2", .threads = 128, .tg_memory = 16384, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_act_rot_enc_2304", .threads = 128, .tg_memory = 4704, .reserved = 128, .offline = false },
    .{ .name = moe ++ "tf_ozaki_moe_rot_combine", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    // 9 MoE exact small-row & decode (pure Metal 3.2, offline = true)
    .{ .name = moe_small ++ "tf_oz_moe_s_plan", .threads = 32, .tg_memory = 5648, .reserved = 32, .offline = true },
    .{ .name = moe_small ++ "tf_oz_moe_s_rot_enc", .threads = 640, .tg_memory = 160, .reserved = 640, .offline = true },
    .{ .name = moe_small ++ "tf_oz_moe_s_r1_h6", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = true },
    .{ .name = moe_small ++ "tf_oz_moe_s_r1_h5", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = true },
    .{ .name = moe_small ++ "tf_oz_moe_s_multi_h6", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = true },
    .{ .name = moe_small ++ "tf_oz_moe_s_multi_h5", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = true },
    .{ .name = moe_small ++ "tf_oz_moe_s_swiglu_enc", .threads = 576, .tg_memory = 144, .reserved = 576, .offline = true },
    .{ .name = moe_small ++ "tf_oz_moe_s_combine", .threads = 256, .tg_memory = 4128, .reserved = 256, .offline = true },
    .{ .name = moe_small ++ "tf_oz_moe_s_combpost", .threads = 256, .tg_memory = 4128, .reserved = 256, .offline = true },
};

test "DeepSeek-V4.1 Ozaki launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 73), records.len);
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
