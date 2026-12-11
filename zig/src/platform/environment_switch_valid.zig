//! Valid parse cases for model switch drain timeout setting.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S", .raw = " 120\t", .n = 120 },
            .{ .name = "TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S", .raw = "1", .n = 1 },
            .{ .name = "TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S", .raw = "600", .n = 600 },
        };
    };
}
