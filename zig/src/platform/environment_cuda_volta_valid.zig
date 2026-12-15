/// Valid environment cases for Volta sm_70 FP16 opt-in, kept beside environment_valid_cases.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_CUDA_VOLTA_FP16", .raw = "0", .n = 0 },
            .{ .name = "TF_CUDA_VOLTA_FP16", .raw = "1", .n = 1 },
        } ++ @import("environment_cuda_vmm_sleep_valid.zig").cases(Case) ++ @import("environment_ep_overlap_valid.zig").cases(Case);
    };
}
