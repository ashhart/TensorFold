//! Valid-value rows for TF_Q27_STACK_ROWS and TF_Q27_FIVE_BYTES, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_Q27_STACK_ROWS", .raw = "0", .n = 0 },
        .{ .name = "TF_Q27_STACK_ROWS", .raw = "1", .n = 1 },
        .{ .name = "TF_Q27_FIVE_BYTES", .raw = "0", .n = 0 },
        .{ .name = "TF_Q27_FIVE_BYTES", .raw = "1", .n = 1 },
    };
}
