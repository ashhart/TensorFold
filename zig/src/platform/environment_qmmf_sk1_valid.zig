pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_QWEN_NVFP4_SK1", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN_NVFP4_SK1", .raw = "1", .n = 1 },
    };
}
