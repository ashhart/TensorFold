//! Wider lanes only after real-weight window rows and committed caches match one-row execution on this GPU.
const mtl = @import("metal");
const c = @import("config.zig");

const Impl = mtl.lfm.Qualify(.{
    .Model = @import("model.zig").Model,
    .st = @import("state.zig"),
    .fwd = @import("forward.zig"),
    .c = c,
    .kindsOf = struct {
        fn f(cfg: *const c.Config) *const [c.layers]bool {
            return &cfg.attention;
        }
    }.f,
});

pub const equal = Impl.equal;
pub const check = Impl.check;
