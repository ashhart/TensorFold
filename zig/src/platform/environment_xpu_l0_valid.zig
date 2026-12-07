//! Valid parse cases for XPU Flash Next Level Zero replay rules.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "XPU_L0_REPLAY", .raw = "0", .n = 0 },
        .{ .name = "XPU_L0_REPLAY", .raw = "1", .n = 1 },
    };
}
