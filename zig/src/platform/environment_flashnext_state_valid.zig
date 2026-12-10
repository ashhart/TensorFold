//! Valid-value rows for TF_FLASHNEXT_STATE_PAGES, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_FLASHNEXT_STATE_PAGES", .raw = "0", .n = 0 },
        .{ .name = "TF_FLASHNEXT_STATE_PAGES", .raw = "1", .n = 1 },
    };
}
