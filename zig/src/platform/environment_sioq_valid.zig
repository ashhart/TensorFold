//! Valid parse cases for opt-in SiOQ-Switch environment rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_SIOQ_SWITCH", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_SWITCH", .raw = "1", .n = 1 },
        };
    };
}
