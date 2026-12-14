//! Valid parse cases for the opt-in fused Gemma 4 per-layer gather switch (TF_CUDA_GEMMA4_FUSED_PLE_GATHER).
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_CUDA_GEMMA4_FUSED_PLE_GATHER", .raw = "0", .n = 0 },
            .{ .name = "TF_CUDA_GEMMA4_FUSED_PLE_GATHER", .raw = "1", .n = 1 },
        };
    };
}
