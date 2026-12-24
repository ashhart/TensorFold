//! Valid parse cases for Qwen4 SiOQ v0.9.8 environment settings.
pub fn cases(comptime Case: type) []const Case {
    return comptime &[_]Case{
        .{ .name = "TF_QWEN4_PLE_DIR", .raw = "cache/ple tables", .n = 0 },
        .{ .name = "TF_SIOQ_RESET_NVFP4", .raw = "0", .n = 0 },
        .{ .name = "TF_SIOQ_RESET_NVFP4", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_CUDA_MOE_PROMPT", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_CUDA_MOE_PROMPT", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_SIOQ_HI_LM_HEAD", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_SIOQ_HI_LM_HEAD", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_SIOQ_NAX_MIN_ROWS", .raw = "16", .n = 16 },
        .{ .name = "TF_QWEN4_HSQ4_COAL", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_HSQ4_COAL", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_HSQ4_COAL_MIN", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_HI6_COAL", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_HI6_COAL", .raw = "1", .n = 1 },
    };
}
