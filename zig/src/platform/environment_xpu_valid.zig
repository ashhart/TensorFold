//! Valid parse cases for XPU Flash Next DFlash2 rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "XPU_DRAFTER", .raw = "/models/Qwen4-35B-A3B-Dflash2", .n = 0 },
            .{ .name = "XPU_DFLASH2_TAP_MODE", .raw = "mean", .n = 0 },
            .{ .name = "XPU_DFLASH2_TAP_MODE", .raw = "mixed", .n = 1 },
        };
    };
}
