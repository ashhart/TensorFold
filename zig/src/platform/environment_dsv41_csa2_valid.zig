pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_CSA2_NAX", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CSA2_NAX", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_IX_NAX", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_IX_NAX", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_NAX_TURBO", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_NAX_TURBO", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_LBF11", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_LBF11", .raw = "1", .n = 1 },
        } ++ @import("environment_dsv41_valid.zig").cases(Case);
    };
}
