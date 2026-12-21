//! Valid parse cases for Inkling 2 Mini Metal EXL3 rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_EXL3_DISP", .raw = "0", .n = 0 },
            .{ .name = "TF_EXL3_DISP", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_AUTO_DRAFTER", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_AUTO_DRAFTER", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_DF2_CHANCES", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_DF2_CHANCES", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_DF2_CONF_LOG", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_DF2_CONF_LOG", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_DF2_FLOOR", .raw = "0.5", .n = @bitCast(@as(f64, 0.5)) },
            .{ .name = "TF_INK_DF2_GUMBEL_ALPHA", .raw = "0.5", .n = @bitCast(@as(f64, 0.5)) },
            .{ .name = "TF_INK_DF2_GUMBEL_COUPLE", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_DF2_GUMBEL_COUPLE", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_DF2_TREE", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_DF2_TREE", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_DF2_TREE_BUDGET", .raw = "8", .n = 8 },
            .{ .name = "TF_INK_DF2_TREE_SLOPE", .raw = "0.5", .n = @bitCast(@as(f64, 0.5)) },
            .{ .name = "TF_INK_DF2_VOCAB", .raw = "/tmp/test.bin", .n = 0 },
            .{ .name = "TF_INK_DRAFTER", .raw = "dspark", .n = 0 },
            .{ .name = "TF_INK_DRAFTER", .raw = "dflash2", .n = 1 },
            .{ .name = "TF_INK_DRAFT_CONF", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_DRAFT_CONF", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_DRAFT_CONF_LOG", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_DRAFT_CONF_LOG", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_DRAFT_FLOOR", .raw = "0.5", .n = @bitCast(@as(f64, 0.5)) },
            .{ .name = "TF_INK_DRAFT_MAX_LANES", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_FAST_PROFILE", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_FAST_PROFILE", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_PROMPT_ROWS", .raw = "128", .n = 128 },
            .{ .name = "TF_INK_PROMPT_ROWS", .raw = "4096", .n = 4096 },
            .{ .name = "TF_INK_SHARED_DRAFTS", .raw = "3", .n = 3 },
            .{ .name = "TF_INK_STAGE_MS", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_STAGE_MS", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_STAGE_MS_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_STAGE_MS_PREFILL", .raw = "1", .n = 1 },
            .{ .name = "TF_INK_TAIL_HASH", .raw = "0", .n = 0 },
            .{ .name = "TF_INK_TAIL_HASH", .raw = "1", .n = 1 },
            .{ .name = "TF_INKLING2_PROMPT_ROWS", .raw = "4096", .n = 4096 },
            .{ .name = "TF_INKLING2_PROMPT_ROWS", .raw = "8192", .n = 8192 },
            .{ .name = "TF_INKLING2_Q8_DENSE", .raw = "0", .n = 0 },
            .{ .name = "TF_INKLING2_Q8_DENSE", .raw = "1", .n = 1 },
            .{ .name = "TF_INKLING2_SLIDING_V2", .raw = "0", .n = 0 },
            .{ .name = "TF_INKLING2_SLIDING_V2", .raw = "1", .n = 1 },
            .{ .name = "TF_INKLING2_SLIDING_V2", .raw = "2", .n = 2 },
            .{ .name = "TF_INKLING2_SMALL_NAX", .raw = "0", .n = 0 },
            .{ .name = "TF_INKLING2_SMALL_NAX", .raw = "1", .n = 1 },
            .{ .name = "TF_INKLING2_UNIT_SUMS", .raw = "0", .n = 0 },
            .{ .name = "TF_INKLING2_UNIT_SUMS", .raw = "1", .n = 1 },
        };
    };
}
