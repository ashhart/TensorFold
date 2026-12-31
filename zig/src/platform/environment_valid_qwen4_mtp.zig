pub fn cases(comptime Case: type) [4]Case {
    return .{
        .{ .name = "TF_QWEN4_MTP_QSA_REUSE", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_MTP_QSA_REUSE", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_MTP_QSA_REUSE_OVERLAP", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_MTP_QSA_REUSE_OVERLAP", .raw = "1", .n = 1 },
    };
}
