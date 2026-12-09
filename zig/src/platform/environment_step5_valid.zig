//! Valid parse cases for Step-5 Metal shared verify environment setting.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_STEP5_VERIFY_SHARED", .raw = "0", .n = 0 },
        .{ .name = "TF_STEP5_VERIFY_SHARED", .raw = "1", .n = 1 },
    };
}
