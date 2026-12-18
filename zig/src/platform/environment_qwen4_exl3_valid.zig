//! Valid parse cases for Qwen4 EXL3 environment settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all ++ @import("environment_nemotron_decision.zig").cases(Case)) {
    return Cases(Case).all ++ @import("environment_nemotron_decision.zig").cases(Case);
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QWEN4_CUDA_EXL3", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN4_CUDA_EXL3", .raw = "1", .n = 1 },
            .{ .name = "TF_QWEN4_CUDA_EXL3_ITEMS", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN4_CUDA_EXL3_ITEMS", .raw = "16", .n = 16 },
            .{ .name = "TF_QWEN4_CUDA_EXL3_OVERLAP", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN4_CUDA_EXL3_OVERLAP", .raw = "1", .n = 1 },
        };
    };
}
