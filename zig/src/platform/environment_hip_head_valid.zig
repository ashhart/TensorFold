//! Accepted raw forms of the strict default-off HIP head-screen selector.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_HIP_HEAD_SCREEN", .raw = "0", .n = 0 },
        .{ .name = "TF_HIP_HEAD_SCREEN", .raw = "1", .n = 1 },
    };
}
