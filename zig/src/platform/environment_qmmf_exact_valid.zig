pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QMMF_EXACT_TILE", .raw = "0", .n = 0 },
            .{ .name = "TF_QMMF_EXACT_TILE", .raw = "1", .n = 1 },
            .{ .name = "TF_QMMF_PROMPT_FP8_TC", .raw = "0", .n = 0 },
            .{ .name = "TF_QMMF_PROMPT_FP8_TC", .raw = "1", .n = 1 },
        };
    };
}
