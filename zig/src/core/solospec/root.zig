//! Clean-room SoloSpec self-speculative diffusion-LoRA adapter, schedule, sideband, and tree-head contracts.
pub const pattern = @import("pattern.zig");
pub const config = @import("config.zig");
pub const weights = @import("weights.zig");
pub const sideband = @import("sideband.zig");
pub const schedule = @import("schedule.zig");
pub const tree_head = @import("tree_head.zig");

test {
    _ = @import("solospec_test.zig");
    _ = @import("tree_head_test.zig");
}
