//! Valid-value rows for GLM-5.3 EXL3 opt-in switches, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_GLM_DSA_KV_FP8", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_DSA_KV_FP8", .raw = "1", .n = 1 },
        .{ .name = "TF_GLM_DSA_CORE_QUANT", .raw = "bf16", .n = 0 },
        .{ .name = "TF_GLM_DSA_CORE_QUANT", .raw = "fp8", .n = 1 },
        .{ .name = "TF_GLM_DSA_CORE_QUANT", .raw = "int4", .n = 2 },
        .{ .name = "TF_GLM_DSA_M5", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_DSA_M5", .raw = "1", .n = 1 },
        .{ .name = "TF_GLM_DSA_INDEX_COVERAGE", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_DSA_INDEX_COVERAGE", .raw = "1", .n = 1 },
    };
}
