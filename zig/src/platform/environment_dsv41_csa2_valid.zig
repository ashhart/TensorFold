pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "0", .n = 0 },
        .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "1", .n = 1 },
    };
}
