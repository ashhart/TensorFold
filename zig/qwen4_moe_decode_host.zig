//! The actual one-row expert bodies run under CPU block/warp collectives on Linux.
const std = @import("std");
extern fn tf_q4_moe_decode_host() c_int;
test {
    _ = @import("src/families/qwen4/cuda_tfq6_decode.zig");
    _ = @import("tests/qwen4/moe_decode_launch.zig");
    _ = @import("tests/qwen4/moe_decode_layers.zig");
}
test "Qwen4 MoE decode: registered switch rejects all values except batched" {
    const e = @import("sys").environment;
    try std.testing.expectEqual(@as(?u64, null), try e.parse("TF_QWEN4_CUDA_MOE_DECODE", null));
    try std.testing.expectEqual(@as(?u64, 0), try e.parse("TF_QWEN4_CUDA_MOE_DECODE", "batched"));
    for ([_][]const u8{ "", "0", "1", "direct", "BATCHED", "batched " }) |s|
        try std.testing.expectError(error.InvalidEnvironment, e.parse("TF_QWEN4_CUDA_MOE_DECODE", s));
}
test "Qwen4 MoE decode: actual old A8 MMA and direct DP4A bodies preserve every byte" {
    try std.testing.expectEqual(@as(c_int, 0), tf_q4_moe_decode_host());
}
