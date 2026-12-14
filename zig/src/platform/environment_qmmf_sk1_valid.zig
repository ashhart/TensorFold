pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QWEN_NVFP4_SK1", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN_NVFP4_SK1", .raw = "1", .n = 1 },
        };
    };
}
