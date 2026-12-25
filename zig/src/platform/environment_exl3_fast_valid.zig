//! Valid-value rows for the Metal EXL3 lane switches, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_EXL3_FAST", .raw = "0", .n = 0 },
            .{ .name = "TF_EXL3_FAST_DECODE", .raw = "0", .n = 0 },
            .{ .name = "TF_EXL3_FAST_DECODE", .raw = "1", .n = 1 },
            .{ .name = "TF_EXL3_FAST", .raw = "1", .n = 1 },
            .{ .name = "TF_EXL3_FAST_MOE128", .raw = "0", .n = 0 },
            .{ .name = "TF_EXL3_FAST_MOE128", .raw = "1", .n = 1 },
            .{ .name = "TF_EXL3_ROW_SPLIT_K", .raw = "0", .n = 0 },
            .{ .name = "TF_EXL3_ROW_SPLIT_K", .raw = "1", .n = 1 },
            .{ .name = "TF_EXL3_ROW_SPLIT_K", .raw = "16", .n = 16 },
            .{ .name = "TF_EXL3_ROW_SPLIT_K", .raw = "32", .n = 32 },
            .{ .name = "TF_EXL3_PREFILL_TENSOROPS", .raw = "0", .n = 0 },
            .{ .name = "TF_EXL3_PREFILL_TENSOROPS", .raw = "1", .n = 1 },
            .{ .name = "TF_EXL3_PREFILL_TENSOROPS", .raw = "twosum", .n = 1 },
            .{ .name = "TF_EXL3_PREFILL_TENSOROPS", .raw = "turbo", .n = 2 },
            .{ .name = "TF_DSV41_EXL3_REGLEAN", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_REGLEAN", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_EXL3_EXACT", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_EXACT", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_EXL3_ROUND", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_ROUND", .raw = "1", .n = 1 },
        };
    };
}
