//! Valid-value rows for the Qwen4 exact-1 switches, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_DFLASH_SHARED_2", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_DFLASH_SHARED_2", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_PREFILL_INVARIANT", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_PREFILL_INVARIANT", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_SSD_SPARSE_STATE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_SSD_SPARSE_STATE", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_FAST_PROJ", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_FAST_PROJ", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_FUSED_ARGMAX", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_FUSED_ARGMAX", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_METAL_GPU_SAMPLE_VERIFY", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_METAL_GPU_SAMPLE_VERIFY", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_Q8_BACKBONE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_Q8_BACKBONE", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_NAX_HC_PAIR", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_NAX_HC_PAIR", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_NAX_OPROJ_HC", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_NAX_OPROJ_HC", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_TFP6_TIGHT_TILES", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_TFP6_TIGHT_TILES", .raw = "1", .n = 1 },
        .{ .name = "TF_X_DECODE_FEEDBACK", .raw = "0", .n = 0 },
        .{ .name = "TF_X_DECODE_FEEDBACK", .raw = "1", .n = 1 },
        .{ .name = "TF_Q4_ROWPAR_QKN", .raw = "0", .n = 0 },
        .{ .name = "TF_Q4_ROWPAR_QKN", .raw = "1", .n = 1 },
    };
}
