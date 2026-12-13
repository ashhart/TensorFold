pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN35_CUDA_ANCHOR", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN35_CUDA_ANCHOR", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN35_CUDA_INLINE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN35_CUDA_INLINE", .raw = "1", .n = 1 },
    };
}
