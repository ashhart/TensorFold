//! Valid parse cases for TF_FLASHNEXT_HEAD_SCREEN.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_FLASHNEXT_HEAD_SCREEN", .raw = "0", .n = 0 },
            .{ .name = "TF_FLASHNEXT_HEAD_SCREEN", .raw = "1", .n = 1 },
        };
    };
}
