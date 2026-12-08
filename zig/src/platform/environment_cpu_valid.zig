//! Valid parse cases for CPU engine environment settings.
pub fn cases(comptime Case: type) [4]Case {
    return .{
        .{ .name = "TF_QWEN35_CPU_THREADS", .raw = "4", .n = 4 },
        .{ .name = "TF_QWEN35_CPU_THREADS", .raw = "255", .n = 255 },
        .{ .name = "TF_QWEN35_CPU_WINDOWS", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN35_CPU_TRACE", .raw = "0", .n = 0 },
    };
}
