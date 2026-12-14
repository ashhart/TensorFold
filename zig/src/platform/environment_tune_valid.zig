//! Valid-value rows for the `tensorfold tune` recipe settings, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_TUNE_RECIPE", .raw = "0", .n = 0 },
        .{ .name = "TF_TUNE_RECIPE", .raw = "1", .n = 1 },
        .{ .name = "TF_TUNE_RECIPE_DIR", .raw = "/tmp/tf-recipes", .n = 0 },
    };
}
