//! Valid parse cases for XPU Flash Next fast prefill GEMM rules.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_XPU_FAST_PREFILL", .raw = "0", .n = 0 },
        .{ .name = "TF_XPU_FAST_PREFILL", .raw = "1", .n = 1 },
    };
}
