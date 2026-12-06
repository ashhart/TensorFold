//! Valid parse cases for Qwen4 EXL3 environment settings.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_QWEN4_CUDA_EXL3", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_CUDA_EXL3", .raw = "1", .n = 1 },
    };
}
