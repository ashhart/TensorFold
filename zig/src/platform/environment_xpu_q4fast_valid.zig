//! Valid parse cases for XPU Flash Next fast Q4 decode rules.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_XPU_FAST_Q4", .raw = "0", .n = 0 },
        .{ .name = "TF_XPU_FAST_Q4", .raw = "1", .n = 1 },
    };
}
