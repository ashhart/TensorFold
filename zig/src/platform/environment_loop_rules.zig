//! The Looped Qwen3.8-27B adapter's setting.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_LOOP_ADAPTER", .scope = .cuda, .kind = .path, .forms = "a Looped Qwen3.8-27B adapter's .safetensors path without control characters, or blank for none" },
} ++ @import("environment_hc_cascade_rules.zig").rules;
