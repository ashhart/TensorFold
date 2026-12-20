//! Opt-in SiOQ-Switch server environment rules (default off).
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_SIOQ_SWITCH", .scope = .model_switch, .kind = .flag, .forms = "0 or 1 (1 enables the opt-in SiOQ-Switch multi-model scheduler under --allow-switch; default 0)" },
};
