//! Valid environment-variable cases for XPU_TP_SPIN and XPU_TP_HC_FUSE.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "XPU_TP_SPIN", .raw = "0", .n = 0 },
        .{ .name = "XPU_TP_SPIN", .raw = "1", .n = 1 },
        .{ .name = "XPU_TP_HC_FUSE", .raw = "0", .n = 0 },
        .{ .name = "XPU_TP_HC_FUSE", .raw = "1", .n = 1 },
    };
}
