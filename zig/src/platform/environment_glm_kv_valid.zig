//! Valid parse cases for GLM KV split environment setting.
pub fn cases(comptime Case: type) [6]Case {
    return .{
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "off", .n = 1 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "1", .n = 2 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "on", .n = 3 },
        .{ .name = "TF_GLM_HC_ROWS", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_HC_ROWS", .raw = "1", .n = 1 },
    };
}
