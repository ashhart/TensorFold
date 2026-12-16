pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN35_CUDA_TAIL", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN35_CUDA_TAIL", .raw = "1", .n = 1 },
    };
}
