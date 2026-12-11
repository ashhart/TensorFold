//! The real tree-round contract and encoder, bound to recording Metal by the build.
pub const tree_round = @import("tree_round");
pub const tree_round_gpu = @import("tree_round_gpu");
pub const dflash_checkpoint = @import("src/core/dflash_checkpoint.zig");
pub const dflash_affine = @import("src/core/dflash_affine.zig");
pub const dflash_projection = @import("src/core/dflash_projection.zig");
pub const quant = struct {
    pub const keys = @import("src/core/quant/keys.zig");
};
pub const checkpoint_host = @import("src/core/checkpoint.zig");
pub const Checkpoint = checkpoint_host.Checkpoint;
pub const safetensors = @import("src/core/safetensors.zig");
