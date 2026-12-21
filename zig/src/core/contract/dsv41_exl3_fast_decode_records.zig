//! DeepSeek-V4.1's mul1 SWAR decode launches (M1-M5): 6 compensated-TwoSum and 8 opt-in plain-FP32 kernels.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_r1", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = true },
    .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_r2", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = true },
    .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_r4", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = true },
    .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_out_r1", .threads = 512, .tg_memory = 4096, .reserved = 512, .offline = true },
    .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_out_r2", .threads = 512, .tg_memory = 8192, .reserved = 512, .offline = true },
    .{ .name = "dsv41 exl3 fast decode tf_exl3_fast_decode_out_r4", .threads = 512, .tg_memory = 16384, .reserved = 512, .offline = true },
    .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_r1", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = true },
    .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_r2", .threads = 256, .tg_memory = 4096, .reserved = 256, .offline = true },
    .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_r4", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = true },
    .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_r8", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = true },
    .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_out_r1", .threads = 512, .tg_memory = 4096, .reserved = 512, .offline = true },
    .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_out_r2", .threads = 512, .tg_memory = 8192, .reserved = 512, .offline = true },
    .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_out_r4", .threads = 512, .tg_memory = 16384, .reserved = 512, .offline = true },
    .{ .name = "dsv41 exl3 fast decode plain_fp32 tf_exl3_fast_decode_out_r8", .threads = 512, .tg_memory = 16384, .reserved = 512, .offline = true },
};

test "DeepSeek-V4.1's fast decode launches fit every Apple GPU family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
