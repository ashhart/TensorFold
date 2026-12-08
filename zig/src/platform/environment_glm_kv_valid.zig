//! Valid parse cases for GLM KV split and early-draft environment settings.
pub fn cases(comptime Case: type) [6]Case {
    return .{
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "off", .n = 1 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "1", .n = 2 },
        .{ .name = "TF_GLM_KV_SPLIT", .raw = "on", .n = 3 },
        .{ .name = "TF_GLM_METAL_EARLY_DRAFT", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_METAL_EARLY_DRAFT", .raw = "1", .n = 1 },
    };
}
