//! Valid-value rows for the Qwen4 Metal diagnostic switches, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_GPU_STAGES", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_GPU_STAGES", .raw = "3", .n = 3 },
        .{ .name = "TF_QWEN4_GPU_STAGES_ROWS", .raw = "16", .n = 16 },
        .{ .name = "TF_QWEN4_HEAD_REPEAT", .raw = "8", .n = 8 },
        .{ .name = "TF_QWEN4_LAT", .raw = "2", .n = 2 },
        .{ .name = "TF_QWEN4_GPU_BW_PROBE", .raw = "256,1024", .n = 2 },
        .{ .name = "TF_QWEN4_GPU_BW_STATE", .raw = "abdae", .n = 0 },
    };
}
