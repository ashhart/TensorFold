//! Path B's strict Qwen 4B decode options on Metal, each off by default and refused off its target.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_Q27_PATH_BOUND", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 bounds a lone unmasked row's top-k by spans)" },
    .{ .name = "TF_Q27_PATH_ROWS", .scope = .metal, .kind = .u32, .max = 3, .blank_default = false, .forms = "0 to 3 (default 0; bit 0 compact one-row qk sums, bit 1 constant qk groups)" },
};
