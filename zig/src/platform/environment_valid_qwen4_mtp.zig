pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QWEN4_MTP_QSA_REUSE", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN4_MTP_QSA_REUSE", .raw = "1", .n = 1 },
            .{ .name = "TF_QWEN4_MTP_QSA_REUSE_OVERLAP", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN4_MTP_QSA_REUSE_OVERLAP", .raw = "1", .n = 1 },
        };
    };
}
