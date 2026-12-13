//! Explicit default-off opt-in for the exact HIP target head screen.
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_HIP_HEAD_SCREEN", .scope = .hip, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 enables exact HIP head screening)" },
};
