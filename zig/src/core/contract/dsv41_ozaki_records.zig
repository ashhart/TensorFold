//! DeepSeek-V4.1 Ozaki-II exact-rounded launches: nine dense/fixup (M5) and sixteen small-row (Metal 3.2) kernels.
const M = @import("limits.zig").MetalLaunch;

const dense = "dsv41 exl3 ozaki dense ";
const small = "dsv41 exl3 ozaki small ";

pub const records = [_]M{
    .{ .name = dense ++ "tf_ozaki_rot_enc_x_s8", .threads = 128, .tg_memory = 10256, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_rot_enc_x_s8_k8192", .threads = 128, .tg_memory = 16400, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_crt_ulong_rotate_out_s8", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = false },
    .{ .name = dense ++ "tf_ozaki_fixup_s8", .threads = 128, .tg_memory = 10768, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_ozaki_fixup_s8_k8192", .threads = 128, .tg_memory = 16912, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_unpack_encode_h10_n_s8", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_unpack_encode_h12_n_s8", .threads = 128, .tg_memory = 8192, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_mm_128x64x128_4_n", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
    .{ .name = dense ++ "tf_on_mm_64x128x128_4_n", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = false },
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
};
