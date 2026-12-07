//! Metal mesh transport and GLM DSA precision settings.
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_GLM_DRAFT_QUANT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (runtime draft-weight quantization; default 0)" },
    .{ .name = "TF_GLM_DSA_FAST_PROMPT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_GLM_LM_Q8", .scope = .metal, .kind = .flag, .forms = "0 or 1 (draft-only INT8 g64 lm_head instead of INT4 g64; default 0)" },
    .{ .name = "TF_PAIR_WIRE", .scope = .metal, .kind = .word, .words = &.{ "fp32", "bf16", "int8" }, .forms = "fp32 (default), bf16 or int8; reduced precision requires an explicit opt-in" },
    .{ .name = "TF_PAIR_Q8_MIN_ROWS", .scope = .metal, .kind = .u32, .forms = "a whole row count from 0 to 4294967295 (default 32)" },
    .{ .name = "TF_PAIR_FUSED_WAIT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_PAIR_INLINE_TX_MAX", .scope = .metal, .kind = .u32, .forms = "a whole byte threshold from 0 to 4294967295 (default 65536)" },
};
