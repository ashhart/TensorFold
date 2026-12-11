//! Valid parse cases for Qwen4 EXL3 environment settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QWEN4_CUDA_EXL3", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN4_CUDA_EXL3", .raw = "1", .n = 1 },
        };
    };
}
