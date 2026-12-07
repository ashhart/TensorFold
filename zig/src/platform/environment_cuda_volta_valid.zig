/// Valid environment cases for Volta sm_70 FP16 opt-in, kept beside environment_valid_cases.zig.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_CUDA_VOLTA_FP16", .raw = "0", .n = 0 },
        .{ .name = "TF_CUDA_VOLTA_FP16", .raw = "1", .n = 1 },
    };
}
