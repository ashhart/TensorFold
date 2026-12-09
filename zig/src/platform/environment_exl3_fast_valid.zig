//! Valid-value rows for TF_EXL3_FAST and TF_EXL3_FAST_MOE128, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) [4]Case {
    return .{
        .{ .name = "TF_EXL3_FAST", .raw = "0", .n = 0 },
        .{ .name = "TF_EXL3_FAST", .raw = "1", .n = 1 },
        .{ .name = "TF_EXL3_FAST_MOE128", .raw = "0", .n = 0 },
        .{ .name = "TF_EXL3_FAST_MOE128", .raw = "1", .n = 1 },
    };
}
