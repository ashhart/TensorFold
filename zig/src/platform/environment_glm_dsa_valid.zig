//! Valid-value test cases for GLM-DSA Metal TP/PP and pair-mesh environment rules.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_PAIR_Q8_MIN_ROWS", .raw = "0", .n = 0 },
        .{ .name = "TF_PAIR_Q8_MIN_ROWS", .raw = "32", .n = 32 },
        .{ .name = "TF_PAIR_FUSED_WAIT", .raw = "0", .n = 0 },
        .{ .name = "TF_PAIR_FUSED_WAIT", .raw = "1", .n = 1 },
        .{ .name = "TF_PAIR_INLINE_TX_MAX", .raw = "0", .n = 0 },
        .{ .name = "TF_PAIR_INLINE_TX_MAX", .raw = "65536", .n = 65536 },
        .{ .name = "TF_GLM_CONCURRENT", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_CONCURRENT", .raw = "1", .n = 1 },
        .{ .name = "TF_GLM_PROMPT_PROFILE", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_PROMPT_PROFILE", .raw = "1", .n = 1 },
        .{ .name = "TF_GLM_DRAFT_PROBS", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_DRAFT_PROBS", .raw = "1", .n = 1 },
        .{ .name = "TF_GLM_DFLASH2", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_DFLASH2_ANE", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_DFLASH2_ANE", .raw = "1", .n = 1 },
        .{ .name = "TF_GLM_LM_Q8", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_LM_Q8", .raw = "1", .n = 1 },
    };
}
