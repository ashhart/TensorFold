pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN35_CUDA_TAIL", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN35_CUDA_TAIL", .raw = "1", .n = 1 },
        .{ .name = "TF_Q35_DFLASH_DIRECT_ABSORB", .raw = "0", .n = 0 },
        .{ .name = "TF_Q35_DFLASH_DIRECT_ABSORB", .raw = "1", .n = 1 },
    };
}
