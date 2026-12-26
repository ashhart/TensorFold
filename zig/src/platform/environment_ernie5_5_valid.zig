//! Valid-value rows for ERNIE 5.5's switches, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_ERNIE55_BATCH_FFN", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_BATCH_FFN", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_CONFIDENCE", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_CONFIDENCE", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_L2PF", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_L2PF", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_PDL", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_PDL", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_HEAD_HALVES", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_HEAD_HALVES", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_DRAFT_HALVES", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_DRAFT_HALVES", .raw = "1", .n = 1 },
    };
}
