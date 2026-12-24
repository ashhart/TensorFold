//! Valid parse cases for XPU Flash Next Level Zero replay rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "XPU_L0_REPLAY", .raw = "0", .n = 0 },
            .{ .name = "XPU_L0_REPLAY", .raw = "1", .n = 1 },
        };
    };
}
