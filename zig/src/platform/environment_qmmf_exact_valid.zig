pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_QMMF_EXACT_TILE", .raw = "0", .n = 0 },
        .{ .name = "TF_QMMF_EXACT_TILE", .raw = "1", .n = 1 },
    };
}
