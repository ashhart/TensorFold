pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "1", .n = 1 },
        } ++ @import("environment_dsv41_turbo_valid.zig").cases(Case);
    };
}
