//! Valid values for registered native settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}
fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_FLASHNEXT_HIP_EXL3", .raw = "0", .n = 0 },
            .{ .name = "TF_FLASHNEXT_HIP_EXL3", .raw = "1", .n = 1 },
            .{ .name = "TF_HIP_ASYNC_PLE", .raw = "0", .n = 0 },
            .{ .name = "TF_HIP_ASYNC_PLE", .raw = "1", .n = 1 },
            .{ .name = "TF_HIP_DRAFT_WMMA", .raw = "0", .n = 0 },
            .{ .name = "TF_HIP_DRAFT_WMMA", .raw = "1", .n = 1 },
        };
    };
}
