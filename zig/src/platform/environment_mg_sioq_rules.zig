//! Muse Glimmer 1.5 Metal SiOQ v0.9.8 fusion switch registered in environment.zig.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_MG_SIOQ_FUSE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables fused Metal SiOQ QKVG and gate_up SwiGLU kernels)" },
};
