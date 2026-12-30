//! Valid-value rows for TF_PASS_UNOFFERED_TOOLS, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_PASS_UNOFFERED_TOOLS", .raw = "0", .n = 0 },
        .{ .name = "TF_PASS_UNOFFERED_TOOLS", .raw = "1", .n = 1 },
    };
}
