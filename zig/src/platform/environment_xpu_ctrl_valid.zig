//! Valid parse cases for XPU Flash Next control-fast rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "XPU_CTRL_FAST", .raw = "0", .n = 0 },
            .{ .name = "XPU_CTRL_FAST", .raw = "1", .n = 1 },
        };
    };
}
