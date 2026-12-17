//! MiniCPM5 MoE (minicpm5_moe) host foundation: admission, layouts, fit and the CPU reference; no kernels.
pub const serve = @import("serve.zig");
pub const config = serve.config;
pub const names = serve.names;
pub const checkpoint = serve.checkpoint;
pub const sidecars = serve.sidecars;
pub const fit = serve.fit;
pub const model = @import("model.zig");
pub const ops = @import("ops.zig");
pub const reference = @import("reference.zig");
pub const oracle = @import("oracle.zig");
pub const synthetic = @import("synthetic.zig");

test {
    _ = @import("config_test.zig");
    _ = @import("layout_test.zig");
    _ = @import("checkpoint_test.zig");
    _ = @import("fit_test.zig");
    _ = @import("sidecar_bind_test.zig");
    _ = @import("forward_test.zig");
}
