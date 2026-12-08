//! Valid-value rows for GLM-5.3-Flash's Metal window log and profile settings.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "GLM_WINDOWS", .raw = "0", .n = 0 },
        .{ .name = "GLM_WINDOWS", .raw = "1", .n = 1 },
        .{ .name = "GLM_PROFILE_ROWS", .raw = "1", .n = 1 },
        .{ .name = "GLM_PROFILE_ROWS", .raw = "16, 4,16", .n = 0x8008 },
        .{ .name = "GLM_PROFILE_AT", .raw = "0", .n = 0 },
        .{ .name = "GLM_PROFILE_AT", .raw = "4294967295", .n = 4294967295 },
        .{ .name = "GLM_PROFILE_TAPE", .raw = "0", .n = 0 },
        .{ .name = "GLM_PROFILE_TAPE", .raw = "1", .n = 1 },
    };
}
