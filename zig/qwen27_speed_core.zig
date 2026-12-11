//! Shared host planning and profiling used by the recording Metal fixture.
pub const tree_slots = @import("src/core/tree_slots.zig");
pub const recurrent_workspace = @import("src/core/recurrent_workspace.zig");
pub const gpu_profile = @import("src/core/gpu_profile.zig");
pub const checkpoint_host = @import("src/core/checkpoint.zig");
pub const dflash_checkpoint = @import("src/core/dflash_checkpoint.zig");
pub const dflash_affine = @import("src/core/dflash_affine.zig");
pub const dflash_projection = @import("src/core/dflash_projection.zig");
pub const quant = struct {
    pub const keys = @import("src/core/quant/keys.zig");
};
pub const Checkpoint = checkpoint_host.Checkpoint;
pub const safetensors = @import("src/core/safetensors.zig");
pub const qwen35_stages = @import("src/families/qwen3_5/stages.zig");

pub const draft_ops = struct {
    pub const Ref = struct { buf: @import("metal").Buffer, off: usize = 0 };
};
