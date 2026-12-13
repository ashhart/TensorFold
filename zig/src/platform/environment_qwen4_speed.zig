//! The TF_QWEN4_WIDE_PROMPT rule and its valid-value rows, separate from the main environment table.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_QWEN4_WIDE_PROMPT", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 lets Qwen4 TFP6 packs read prompts 128 tokens a pass on Metal, GDN keeping only its last state with the same step kernels)" },
        };
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_WIDE_PROMPT", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_WIDE_PROMPT", .raw = "1", .n = 1 },
    };
}
