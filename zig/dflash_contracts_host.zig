//! The shared dflash contracts: checkpoint layout, affine formats and the projection splits, on the host.
pub const safetensors = @import("src/core/safetensors.zig"); // checkpoint_metal reads it from core
pub const checkpoint_file_cache = @import("src/core/checkpoint_file_cache.zig"); // checkpoint_metal reads it from core
test {
    _ = @import("src/core/dflash_checkpoint.zig");
    _ = @import("src/core/dflash_affine.zig");
}
