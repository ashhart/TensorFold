pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_BF16_MATVEC_OUTPUTS", .raw = "4", .n = 4 },
    };
}
