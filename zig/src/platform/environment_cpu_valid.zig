//! Valid parse cases for CPU engine environment settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_CPU_AARCH64_SME2", .raw = "0", .n = 0 },
            .{ .name = "TF_CPU_AARCH64_SME2", .raw = "1", .n = 1 },
            .{ .name = "TF_QWEN35_CPU_THREADS", .raw = "4", .n = 4 },
            .{ .name = "TF_QWEN35_CPU_THREADS", .raw = "255", .n = 255 },
            .{ .name = "TF_QWEN35_CPU_WINDOWS", .raw = "1", .n = 1 },
            .{ .name = "TF_QWEN35_CPU_TRACE", .raw = "0", .n = 0 },
            .{ .name = "TF_LING_AVX2", .raw = "0", .n = 0 },
            .{ .name = "TF_LING_AVX2", .raw = "1", .n = 1 },
            .{ .name = "TF_LING_SME2", .raw = "0", .n = 0 },
            .{ .name = "TF_LING_SME2", .raw = "1", .n = 1 },
        };
    };
}
