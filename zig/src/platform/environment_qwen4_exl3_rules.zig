//! Qwen4 EXL3 dispatch experiments default to off; Clef-2's opt-in fast-tier rows join from environment_clef_fast.zig.
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_QWEN4_CUDA_EXL3_ITEMS", .scope = .cuda, .kind = .u64, .only = &.{ 0, 16 }, .forms = "0 (default) or 16: group selected Qwen4 EXL3 expert pairs in tiles of 16 for passes of at least 16 rows" },
    .{ .name = "TF_QWEN4_CUDA_EXL3_OVERLAP", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 1): overlap routed slots with grouped shared projections in Qwen4 EXL3 decode" },
} ++ @import("environment_clef_fast.zig").rules ++ @import("environment_qwen4_sioq_rules.zig").rules;
