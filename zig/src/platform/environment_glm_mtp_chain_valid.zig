//! Valid parse cases for GLM MTP device-chain environment setting.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_GLM_MTP_CHAIN", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_MTP_CHAIN", .raw = "1", .n = 1 },
    };
}
