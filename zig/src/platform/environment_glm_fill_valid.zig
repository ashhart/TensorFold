//! Valid parse cases for GLM's batched prompt pass switches.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_GLM_PROMPT_MANY", .raw = "0", .n = 0 },
            .{ .name = "TF_GLM_PROMPT_MANY", .raw = "1", .n = 1 },
            .{ .name = "TF_GLM_MULTI_FILL", .raw = "0", .n = 0 },
            .{ .name = "TF_GLM_MULTI_FILL", .raw = "1", .n = 1 },
        };
    };
}
