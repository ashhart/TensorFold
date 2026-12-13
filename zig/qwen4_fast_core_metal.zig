//! The real primitives needed to compile the optional draft head without a device or SDK link.
pub const bf16_topk = @import("src/core/bf16_topk.zig");
pub const weight_only = @import("src/core/weight_only.zig");
pub const affine4 = @import("src/core/affine4.zig");
pub const lane_projection = @import("src/core/lane_projection.zig");
pub const dflash_projection = @import("src/core/dflash_projection.zig");
