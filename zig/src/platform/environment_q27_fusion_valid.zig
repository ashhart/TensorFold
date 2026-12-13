//! Valid parse cases for the Qwen 2.7 fused-dispatch rollback switches.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_Q27_GLU", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_GLU", .raw = "1", .n = 1 },
            .{ .name = "TF_Q27_NRM", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_NRM", .raw = "1", .n = 1 },
            .{ .name = "TF_Q27_SWIGLU", .raw = "0", .n = 0 },
            .{ .name = "TF_Q27_SWIGLU", .raw = "1", .n = 1 },
        };
    };
}
