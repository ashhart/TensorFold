//! Valid-value rows for TF_METAL4_SPIN_US, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_METAL4_SPIN_US", .raw = "0", .n = 0 },
            .{ .name = "TF_METAL4_SPIN_US", .raw = "1", .n = 1 },
            .{ .name = "TF_METAL4_SPIN_US", .raw = "15000", .n = 15000 },
            .{ .name = "TF_METAL4_SPIN_US", .raw = "50000", .n = 50000 },
        };
    };
}
