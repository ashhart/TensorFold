//! Valid forms for GLM Metal boundary tracing, concatenated into environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "GLM_BOUNDARY_TRACE", .raw = "0", .n = 0 },
        .{ .name = "GLM_BOUNDARY_TRACE", .raw = "1", .n = 1 },
    };
}
