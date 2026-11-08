//! Valid-form coverage for Qwen3.8-27B pair diagnostic and trace settings.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_DIAG_SUBMIT", .raw = "1", .n = 1 },
        .{ .name = "TF_DIAG_SUBMIT", .raw = "off", .n = 0 },
        .{ .name = "TF_Q27_KERNEL_WAIT", .raw = "on", .n = 1 },
        .{ .name = "TF_Q27_KERNEL_WAIT", .raw = "0", .n = 0 },
        .{ .name = "TF_Q27_PAIR_TRACE", .raw = "true", .n = 1 },
        .{ .name = "TF_Q27_PAIR_TRACE", .raw = "0", .n = 0 },
        .{ .name = "TF_Q27_PAIR_TRACE_EVERY", .raw = "256", .n = 256 },
    };
}
