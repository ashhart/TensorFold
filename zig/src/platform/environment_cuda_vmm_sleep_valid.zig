//! Valid parse cases for the CUDA VMM sleep/wake switch: both parse; CUDA startup still refuses 1 by name.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_CUDA_VMM_SLEEP_WAKE", .raw = "0", .n = 0 },
            .{ .name = "TF_CUDA_VMM_SLEEP_WAKE", .raw = "1", .n = 1 },
            .{ .name = "TF_PEER_SHADOW_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_PEER_SHADOW_PREFILL", .raw = "1", .n = 1 },
        };
    };
}
