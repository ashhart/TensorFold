//! Valid parse cases for GLM KV split environment setting.
pub fn cases(comptime Case: type) [5]Case {
    return .{
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "off", .n = 1 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "1", .n = 2 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "on", .n = 3 },
        .{ .name = "TF_GLM_PREFILL_TRACE", .raw = "receipts/cold", .n = 0 },
    };
}
