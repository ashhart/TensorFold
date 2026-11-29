pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_INKLING2_METAL_SERIAL", .raw = "0", .n = 0 },
        .{ .name = "TF_INKLING2_METAL_SERIAL", .raw = "1", .n = 1 },
    };
}
