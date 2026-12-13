//! The TF_WO_SPLIT and TF_QWEN4_WIDE_PROMPT rules and their valid-value rows, separate from the main environment table.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_QWEN4_WIDE_PROMPT", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 lets Qwen4 TFP6 packs read prompts 128 tokens a pass on Metal, GDN keeping only its last state with the same step kernels)" },
            .{ .name = "TF_WO_SPLIT", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 routes 1-128 row group-64 weight-only projections through the byte-identical split, tile and parts kernels on Metal)" },
        };
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_WIDE_PROMPT", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_WIDE_PROMPT", .raw = "1", .n = 1 },
        .{ .name = "TF_WO_SPLIT", .raw = "0", .n = 0 },
        .{ .name = "TF_WO_SPLIT", .raw = "1", .n = 1 },
    };
}
