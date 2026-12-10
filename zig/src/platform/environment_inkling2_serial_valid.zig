pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_INKLING2_METAL_SERIAL", .raw = "0", .n = 0 },
            .{ .name = "TF_INKLING2_METAL_SERIAL", .raw = "1", .n = 1 },
        };
    };
}
