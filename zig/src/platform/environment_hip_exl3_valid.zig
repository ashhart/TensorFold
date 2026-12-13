//! Valid values for registered native settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}
fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_FLASHNEXT_HIP_EXL3", .raw = "0", .n = 0 },
            .{ .name = "TF_FLASHNEXT_HIP_EXL3", .raw = "1", .n = 1 },
            .{ .name = "TF_HIP_PREFILL_WMMA", .raw = "0", .n = 0 },
            .{ .name = "TF_HIP_PREFILL_WMMA", .raw = "1", .n = 1 },
            .{ .name = "TF_HIP_QSA_FP8", .raw = "0", .n = 0 },
            .{ .name = "TF_HIP_QSA_FP8", .raw = "1", .n = 1 },
            .{ .name = "TF_HIP_EXL3_INT8", .raw = "0", .n = 0 },
            .{ .name = "TF_HIP_EXL3_INT8", .raw = "off", .n = 1 },
            .{ .name = "TF_HIP_EXL3_INT8", .raw = "moe", .n = 2 },
            .{ .name = "TF_HIP_EXL3_INT8", .raw = "on", .n = 3 },
            .{ .name = "TF_HIP_EXL3_FP8", .raw = "0", .n = 0 },
            .{ .name = "TF_HIP_EXL3_FP8", .raw = "off", .n = 1 },
            .{ .name = "TF_HIP_EXL3_FP8", .raw = "dense", .n = 2 },
            .{ .name = "TF_HIP_EXL3_FP8", .raw = "on", .n = 3 },
        };
    };
}
