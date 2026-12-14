//! Environment settings for standalone HC-Cascade v4.0 Qwen4-MoE adapters.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_HC_CASCADE_ADAPTER", .scope = .common, .kind = .path, .forms = "an HC-Cascade v4.0 adapter .safetensors file or folder path without control characters, off/none, or blank for auto" },
    .{ .name = "TF_HC_CASCADE_PHASE_GATED", .scope = .common, .kind = .toggle, .forms = "0/false/off/no (uniform cascade) or 1/true/on/yes (phase-gated decode inside <think>, default 1)" },
};
