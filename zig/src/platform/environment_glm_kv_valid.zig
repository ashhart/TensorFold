//! Valid parse cases for GLM KV split, early-draft, DSA-columns, KV-ranks and prefill-trace environment settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_GLM_KV_SPLIT", .raw = "0", .n = 0 },
            .{ .name = "TF_GLM_KV_SPLIT", .raw = "off", .n = 1 },
            .{ .name = "TF_GLM_KV_SPLIT", .raw = "1", .n = 2 },
            .{ .name = "TF_GLM_KV_SPLIT", .raw = "on", .n = 3 },
            .{ .name = "TF_GLM_METAL_EARLY_DRAFT", .raw = "0", .n = 0 },
            .{ .name = "TF_GLM_METAL_EARLY_DRAFT", .raw = "1", .n = 1 },
            .{ .name = "TF_GLM_DSA_COLUMNS", .raw = "0", .n = 0 },
            .{ .name = "TF_GLM_DSA_COLUMNS", .raw = "1", .n = 1 },
            .{ .name = "TF_GLM_EMBED_FILE", .raw = "0", .n = 0 },
            .{ .name = "TF_GLM_EMBED_FILE", .raw = "1", .n = 1 },
            .{ .name = "TF_GLM_KV_RANKS", .raw = "0", .n = 0 },
            .{ .name = "TF_GLM_KV_RANKS", .raw = "1", .n = 1 },
            .{ .name = "TF_GLM_PREFILL_TRACE", .raw = "receipts/cold", .n = 0 },
        };
    };
}
