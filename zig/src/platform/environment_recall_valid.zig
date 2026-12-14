//! Valid-value rows for TF_RECALL_* short-match settings, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_RECALL_MIN_MATCH", .raw = "8", .n = 8 },
        .{ .name = "TF_RECALL_MIN_MATCH", .raw = "16", .n = 16 },
        .{ .name = "TF_RECALL_MIN_MATCH", .raw = "64", .n = 64 },
        .{ .name = "TF_RECALL_SHORT_MAX", .raw = "2", .n = 2 },
        .{ .name = "TF_RECALL_SHORT_MAX", .raw = "8", .n = 8 },
        .{ .name = "TF_RECALL_SHORT_MAX", .raw = "15", .n = 15 },
    };
}
