//! Valid-value rows for TF_CUDA_ROUND_* attribution and TF_VERIFY_SINK_AUDIT, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_CUDA_ROUND_TRACE", .raw = "0", .n = 0 },
        .{ .name = "TF_CUDA_ROUND_TRACE", .raw = "1", .n = 1 },
        .{ .name = "TF_CUDA_ROUND_POLICY_RECORD", .raw = "0", .n = 0 },
        .{ .name = "TF_CUDA_ROUND_POLICY_RECORD", .raw = "1", .n = 1 },
        .{ .name = "TF_CUDA_ROUND_POLICY_REPLAY", .raw = "/tmp/policy-tape.jsonl", .n = 0 },
        .{ .name = "TF_VERIFY_SINK_AUDIT", .raw = "0", .n = 0 },
        .{ .name = "TF_VERIFY_SINK_AUDIT", .raw = "1", .n = 1 },
    };
}
