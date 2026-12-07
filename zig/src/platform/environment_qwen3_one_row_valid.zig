pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN3_CUDA_ONE_ROW", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN3_CUDA_ONE_ROW", .raw = "1", .n = 1 },
    };
}
