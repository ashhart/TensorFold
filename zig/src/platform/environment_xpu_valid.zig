//! Valid parse cases for XPU Flash Next DFlash2 rules.
pub fn cases(comptime Case: type) [3]Case {
    return .{
        .{ .name = "XPU_DRAFTER", .raw = "/models/Qwen4-35B-A3B-Dflash2", .n = 0 },
        .{ .name = "XPU_DFLASH2_TAP_MODE", .raw = "mean", .n = 0 },
        .{ .name = "XPU_DFLASH2_TAP_MODE", .raw = "mixed", .n = 1 },
    };
}
