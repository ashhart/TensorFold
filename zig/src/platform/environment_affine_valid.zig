//! Valid parse cases for the Metal shared affine 6-bit shifted unpack setting.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_AFFINE_6BIT_SHIFTED", .raw = "0", .n = 0 },
        .{ .name = "TF_AFFINE_6BIT_SHIFTED", .raw = "1", .n = 1 },
    };
}
