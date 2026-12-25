//! Runtime-shaped Metal blocks a family wires together: products, sigmoid MoE, row glue, attention, NVFP4, selection.
pub const block_rows = @import("block_rows.zig");
pub const moe_sigmoid = @import("moe_sigmoid.zig");
pub const row_glue = @import("row_glue.zig");
pub const nvfp4_round_metal = @import("nvfp4_round_metal.zig");
pub const sparse_rows_metal = @import("sparse_rows_metal.zig");
pub const shared_attention = @import("shared_attention.zig");
pub const page_skip_metal = @import("page_skip_metal.zig");

test {
    _ = block_rows;
    _ = moe_sigmoid;
    _ = row_glue;
    _ = nvfp4_round_metal;
    _ = sparse_rows_metal;
    _ = page_skip_metal;
}
