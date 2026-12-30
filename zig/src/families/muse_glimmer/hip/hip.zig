//! Muse Glimmer 1.5's HIP text family: ModelOpt NVFP4 W4A16 weights, verbatim BF16 paged KV, and native registration.
pub const config = @import("muse_glimmer_config");
pub const ops = @import("ops.zig");
pub const kv = @import("kv.zig");
pub const snap = @import("snap.zig");
pub const disk = @import("disk.zig");
pub const weights = @import("weights.zig");
pub const engine = @import("engine.zig");
pub const lanes = @import("lanes.zig");
pub const draft = @import("draft.zig");
pub const native = @import("native.zig");

test {
    _ = config;
    _ = ops;
    _ = kv;
    _ = snap;
    _ = disk;
    _ = weights;
    _ = engine;
    _ = @import("plan.zig");
    _ = native;
    _ = draft;
    _ = @import("draft_calibrate.zig");
    _ = @import("resume_test.zig");
    _ = @import("error_paths_test.zig");
    _ = @import("engine_test.zig");
    _ = @import("vision_clear_test.zig");
    @import("std").testing.refAllDecls(lanes.Hip);
}
