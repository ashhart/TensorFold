//! Valid forms for the opt-in Qwen3.5 ModelOpt fused up activation.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_Q35_MLP_ACT_FUSED", .raw = "0", .n = 0 },
        .{ .name = "TF_Q35_MLP_ACT_FUSED", .raw = "1", .n = 1 },
    };
}
