//! Valid-value rows for TF_METAL_IDLE_RESIDENCY_HOLD, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_METAL_IDLE_RESIDENCY_HOLD", .raw = "0", .n = 0 },
            .{ .name = "TF_METAL_IDLE_RESIDENCY_HOLD", .raw = "1", .n = 1 },
            .{ .name = "TF_METAL_IDLE_RESIDENCY_HOLD", .raw = "1500", .n = 1500 },
            .{ .name = "TF_METAL_IDLE_RESIDENCY_HOLD", .raw = "600000", .n = 600000 },
        } ++ @import("environment_metal4_spin_valid.zig").cases(Case);
    };
}
