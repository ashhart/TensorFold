//! Kolibri-1 and 1.1 on Metal: config and names shared with CUDA, the forward wired from core Metal blocks.
pub const Config = @import("config.zig").Config;
pub const config = @import("config.zig");
pub const names = @import("names.zig");
pub const fixture = @import("fixture.zig");
pub const bound = @import("bound.zig");
pub const ref = @import("ref.zig");
pub const weights = @import("metal_weights.zig");
pub const forward = @import("metal_forward.zig");
pub const nvfp4 = @import("metal_blocks").nvfp4_round_metal;
pub const sparse_rows = @import("metal_blocks").sparse_rows_metal;
pub const sel = @import("metal_sel.zig");
pub const sparse = @import("sparse.zig");

test {
    _ = @import("metal_forward.zig");
}
