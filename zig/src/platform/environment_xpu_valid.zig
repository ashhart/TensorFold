//! Valid parse cases for XPU Flash Next rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_XPU_LFM3_KV_GROW", .raw = "0", .n = 0 },
            .{ .name = "TF_XPU_LFM3_KV_GROW", .raw = "1", .n = 1 },
            .{ .name = "TF_XPU_ASR_LAZY_LOAD", .raw = "0", .n = 0 },
            .{ .name = "TF_XPU_ASR_LAZY_LOAD", .raw = "1", .n = 1 },
            .{ .name = "TF_XPU_B70_FLASH_ATTN", .raw = "0", .n = 0 },
            .{ .name = "TF_XPU_B70_FLASH_ATTN", .raw = "1", .n = 1 },
            .{ .name = "XPU_DRAFTER", .raw = "/models/Qwen4-35B-A3B-Dflash2", .n = 0 },
            .{ .name = "XPU_DFLASH2_TAP_MODE", .raw = "mean", .n = 0 },
            .{ .name = "XPU_DFLASH2_TAP_MODE", .raw = "mixed", .n = 1 },
            .{ .name = "XPU_GDN_CHUNK", .raw = "0", .n = 0 },
            .{ .name = "XPU_GDN_CHUNK", .raw = "1", .n = 1 },
            .{ .name = "XPU_TP_SP_HC", .raw = "0", .n = 0 },
            .{ .name = "XPU_TP_SP_HC", .raw = "1", .n = 1 },
            .{ .name = "XPU_PLE_ASYNC", .raw = "0", .n = 0 },
            .{ .name = "XPU_PLE_ASYNC", .raw = "1", .n = 1 },
            .{ .name = "XPU_HOST_CACHE_FAST", .raw = "0", .n = 0 },
            .{ .name = "XPU_HOST_CACHE_FAST", .raw = "1", .n = 1 },
        };
    };
}
