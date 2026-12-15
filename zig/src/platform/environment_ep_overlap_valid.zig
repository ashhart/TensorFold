//! Valid-value rows for TF_CUDA_EP_SHARED_OVERLAP, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_CUDA_EP_SHARED_OVERLAP", .raw = "0", .n = 0 },
            .{ .name = "TF_CUDA_EP_SHARED_OVERLAP", .raw = "1", .n = 1 },
        };
    };
}
