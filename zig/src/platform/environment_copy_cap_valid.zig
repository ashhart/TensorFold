//! Valid-value rows for TF_X3_COPY_CAP, kept outside environment_valid_cases.zig to stay under the lean line cap.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_X3_COPY_CAP", .raw = "0", .n = 0 },
        .{ .name = "TF_X3_COPY_CAP", .raw = "8", .n = 8 },
    };
}
