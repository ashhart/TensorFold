pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_GEMMA4_PDL", .raw = "0", .n = 0 },
        .{ .name = "TF_GEMMA4_PDL", .raw = "1", .n = 1 },
    };
}
