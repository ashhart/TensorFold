//! Valid parse cases for XPU Flash Next DFlash2 shortlist, TP top-16, and async rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "XPU_DF2_SHORTLIST", .raw = "0", .n = 0 },
            .{ .name = "XPU_DF2_SHORTLIST", .raw = "1", .n = 1 },
            .{ .name = "XPU_DF2_TP_TOPK", .raw = "0", .n = 0 },
            .{ .name = "XPU_DF2_TP_TOPK", .raw = "1", .n = 1 },
            .{ .name = "XPU_DF2_ASYNC", .raw = "0", .n = 0 },
            .{ .name = "XPU_DF2_ASYNC", .raw = "1", .n = 1 },
        };
    };
}
