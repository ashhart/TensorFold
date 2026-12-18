//! Valid parse cases for Nemotron LiLiCorr drafter environment settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DRAFT_STATS", .raw = "0", .n = 0 },
            .{ .name = "TF_DRAFT_STATS", .raw = "1", .n = 1 },
            .{ .name = "TF_DRAFT_DEBUG", .raw = "0", .n = 0 },
            .{ .name = "TF_DRAFT_DEBUG", .raw = "1", .n = 1 },
            .{ .name = "TF_ROUND_PROFILE", .raw = "0", .n = 0 },
            .{ .name = "TF_ROUND_PROFILE", .raw = "1", .n = 1 },
            .{ .name = "TF_HOLD_PROFILE", .raw = "0", .n = 0 },
            .{ .name = "TF_HOLD_PROFILE", .raw = "1", .n = 1 },
            .{ .name = "TF_TAP_DEBUG", .raw = "0", .n = 0 },
            .{ .name = "TF_TAP_DEBUG", .raw = "1", .n = 1 },
            .{ .name = "TF_TAP_DIAG", .raw = "0", .n = 0 },
            .{ .name = "TF_TAP_DIAG", .raw = "1", .n = 1 },
            .{ .name = "TF_STAGE_DUMP", .raw = "0", .n = 0 },
            .{ .name = "TF_STAGE_DUMP", .raw = "1", .n = 1 },
            .{ .name = "TF_SURGERY_DUMP", .raw = "0", .n = 0 },
            .{ .name = "TF_SURGERY_DUMP", .raw = "1", .n = 1 },
            .{ .name = "TF_BODY_GATE_DUMP", .raw = "0", .n = 0 },
            .{ .name = "TF_BODY_GATE_DUMP", .raw = "1", .n = 1 },
            .{ .name = "TF_RING_POISON", .raw = "0", .n = 0 },
            .{ .name = "TF_RING_POISON", .raw = "1", .n = 1 },
            .{ .name = "TF_WORDS_DUMP", .raw = "0", .n = 0 },
            .{ .name = "TF_WORDS_DUMP", .raw = "1", .n = 1 },
            .{ .name = "TF_DRAFT_F32ACC", .raw = "0", .n = 0 },
            .{ .name = "TF_DRAFT_F32ACC", .raw = "1", .n = 1 },
            .{ .name = "TF_LILICORR_DEVICE", .raw = "0", .n = 0 },
            .{ .name = "TF_LILICORR_DEVICE", .raw = "1", .n = 1 },
            .{ .name = "TF_LILICORR_FIXTURE", .raw = "/fixture/lilicorr golden", .n = 0 },
            .{ .name = "TF_BODY_FIXTURE", .raw = "/fixture/body golden", .n = 0 },
            .{ .name = "TF_LILICORR_DRAFTER", .raw = "/fixture/lilicorr drafter", .n = 0 },
        };
    };
}
