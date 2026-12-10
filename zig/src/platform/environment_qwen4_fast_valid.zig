//! Valid-value rows for TF_QWEN4_FAST_PROJ and TF_QWEN4_FUSED_ARGMAX, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_TFQ6_MR", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_TFQ6_MR", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_TARGET_NAX_Q8", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_TARGET_NAX_Q8", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_FAST_PROJ", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_FAST_PROJ", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_FUSED_ARGMAX", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_FUSED_ARGMAX", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_Q8_BACKBONE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_Q8_BACKBONE", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_TFP6_TIGHT_TILES", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_TFP6_TIGHT_TILES", .raw = "1", .n = 1 },
    };
}
