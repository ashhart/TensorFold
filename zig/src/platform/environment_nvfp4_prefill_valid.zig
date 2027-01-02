pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QWEN35_CUDA_NVFP4_PREFILL_V2", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN35_CUDA_NVFP4_PREFILL_V2", .raw = "1", .n = 1 },
            .{ .name = "TF_QWEN35_CUDA_THOR_W4A16", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN35_CUDA_THOR_W4A16", .raw = "1", .n = 1 },
            .{ .name = "TF_THOR_QSA_SELECT", .raw = "0", .n = 0 },
            .{ .name = "TF_THOR_QSA_SELECT", .raw = "1", .n = 1 },
            .{ .name = "TF_THOR_UNION", .raw = "0", .n = 0 },
            .{ .name = "TF_THOR_UNION", .raw = "1", .n = 1 },
            .{ .name = "TF_THOR_VL1_MASK", .raw = "0", .n = 0 },
            .{ .name = "TF_THOR_VL1_MASK", .raw = "1", .n = 1 },
            .{ .name = "TF_HY4_DFLY_FP8_LAYERS", .raw = "0", .n = 0 },
            .{ .name = "TF_HY4_DFLY_FP8_LAYERS", .raw = "1", .n = 1 },
        };
    };
}
