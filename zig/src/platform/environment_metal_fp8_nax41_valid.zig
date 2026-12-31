//! Valid-value rows for TF_METAL_FP8_NAX41, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_METAL_FP8_NAX41", .raw = "0", .n = 0 },
            .{ .name = "TF_METAL_FP8_NAX41", .raw = "1", .n = 1 },
        };
    };
}
