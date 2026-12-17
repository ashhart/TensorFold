//! Valid forms of the mandatory CUDA fabric admission policy.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}
fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_CUDA_PEER_FORCE_HOST", .raw = "0", .n = 0 },
            .{ .name = "TF_CUDA_PEER_FORCE_HOST", .raw = "1", .n = 1 },
            .{ .name = "TF_CUDA_PEER_RING", .raw = "0", .n = 0 },
            .{ .name = "TF_CUDA_PEER_RING", .raw = "1", .n = 1 },
            .{ .name = "TF_CUDA_PEER_TIMEOUT_MS", .raw = "1000", .n = 1000 },
            .{ .name = "TF_CUDA_PEER_TIMEOUT_MS", .raw = "120000", .n = 120000 },
            .{ .name = "TF_CUDA_PEER_TIMEOUT_MS", .raw = "300000", .n = 300000 },
            .{ .name = "TF_DRAMA_DENSE_FP8", .raw = "0", .n = 0 },
            .{ .name = "TF_DRAMA_DENSE_FP8", .raw = "tower", .n = 1 },
            .{ .name = "TF_DRAMA_DENSE_FP8", .raw = "all", .n = 2 },
            .{ .name = "TF_DRAMA_DENSE_FP8", .raw = "1", .n = 2 },
        };
    };
}
