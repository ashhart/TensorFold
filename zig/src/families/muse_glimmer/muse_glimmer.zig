//! Muse Glimmer 1.5 (muse_glimmer) CUDA family root.
pub const config = @import("config.zig");
pub const kernels = @import("kernels.zig");
pub const weights = @import("weights.zig");
pub const model = @import("model.zig");
pub const forward = @import("forward.zig");
pub const snap = @import("snap.zig");
pub const backend = @import("backend.zig");
pub const tp = @import("tp.zig");
pub const dflash2_config = @import("dflash2_config.zig");
pub const dflash2 = @import("dflash2.zig");
pub const dflash2_run = @import("dflash2_run.zig");
pub const native = @import("native.zig");

test {
    _ = config;
    _ = kernels;
    _ = model;
    _ = snap;
    _ = tp;
    _ = dflash2_config;
    _ = dflash2;
    _ = native;
}

test "compile-check all runtime entrypoints" {
    _ = &native.open;
    _ = &native.openDrafter;
    _ = &native.attach;
    _ = &native.snap_save;
    _ = &native.snap_restore;
    _ = &native.snap_drop;
    _ = &dflash2.Drafter.open;
    _ = &dflash2.Drafter.calibrate;
    _ = &dflash2.Drafter.workerAbsorb;
    _ = &dflash2.Drafter.workerBlock;
}
