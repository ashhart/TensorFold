//! Valid parse cases for XPU Flash Next control-fast rules.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "XPU_CTRL_FAST", .raw = "0", .n = 0 },
        .{ .name = "XPU_CTRL_FAST", .raw = "1", .n = 1 },
    };
}
