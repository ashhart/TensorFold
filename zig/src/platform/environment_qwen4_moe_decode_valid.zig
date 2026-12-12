//! Valid parse case for TF_QWEN4_CUDA_MOE_DECODE: its one word, batched.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QWEN4_CUDA_MOE_DECODE", .raw = "batched", .n = 0 },
        };
    };
}
