//! The control plane of a GPU-resident decode burst; README.md states the contract a backend must keep.
pub const control_block = @import("control_block.zig");
pub const host = @import("host.zig");
pub const ring = @import("ring.zig");
pub const round = @import("round.zig");
