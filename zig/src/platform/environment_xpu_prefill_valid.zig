//! Valid parse cases for XPU Flash Next fast prefill GEMM rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_XPU_FAST_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_XPU_FAST_PREFILL", .raw = "1", .n = 1 },
        };
    };
}
