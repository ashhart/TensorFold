//! Valid parse cases for XPU Flash Next DFlash2 shortlist and TP top-16 rules.
pub fn cases(comptime Case: type) [4]Case {
    return .{
        .{ .name = "XPU_DF2_SHORTLIST", .raw = "0", .n = 0 },
        .{ .name = "XPU_DF2_SHORTLIST", .raw = "1", .n = 1 },
        .{ .name = "XPU_DF2_TP_TOPK", .raw = "0", .n = 0 },
        .{ .name = "XPU_DF2_TP_TOPK", .raw = "1", .n = 1 },
    };
}
