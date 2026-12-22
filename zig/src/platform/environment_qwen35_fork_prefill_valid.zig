//! Valid parse cases for the Qwen 3.5 raw prompt fork-prefill switches.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QWEN35_FORK_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN35_FORK_PREFILL", .raw = "1", .n = 1 },
            .{ .name = "TF_QWEN35_CUDA_FORK_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN35_CUDA_FORK_PREFILL", .raw = "1", .n = 1 },
        };
    };
}
