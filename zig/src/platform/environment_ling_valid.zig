//! Valid-value rows for Ling's CUDA switches, concatenated into environment_valid_cases.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_LING_MLA_FAST", .raw = "1", .n = 1 },
            .{ .name = "TF_LING_RANK", .raw = "1", .n = 1 },
            .{ .name = "TF_LING_WORLD", .raw = "2", .n = 2 },
        };
    };
}
