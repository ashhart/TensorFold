pub fn cases(comptime Case: type) [1]Case {
    return .{
        .{ .name = "TF_QWEN4_CUDA_MOE_DECODE", .raw = "batched", .n = 0 },
    };
}
