pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_CACHE_PREFIX", .raw = " 20000 ", .n = 20000 },
        };
    };
}
