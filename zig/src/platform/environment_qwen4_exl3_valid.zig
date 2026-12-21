//! Valid parse cases for Qwen4 EXL3 environment settings, then Clef-2's fast-tier cases.
pub fn cases(comptime Case: type) []const Case {
    const clef = @import("environment_clef_fast.zig").cases(Case);
    const sioq = @import("environment_qwen4_sioq_valid.zig").cases(Case);
    return comptime &(Cases(Case).all ++ clef[0..clef.len].* ++ sioq[0..sioq.len].*);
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
