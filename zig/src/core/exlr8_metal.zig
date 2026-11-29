//! EXLR8 on Metal as one module: the reader and decoder, the trellis projections and the row-stored dense kernels.

pub const ex = @import("exlr8.zig");
pub const projection = @import("exlr8_projection.zig");
pub const prompt = @import("exlr8_prompt.zig");
pub const dense_gpu = @import("exlr8_dense_gpu.zig");
pub const tfq5 = @import("tfq5_metal.zig");
pub const tfq5_store = @import("tfq5_metal_store.zig");

test {
    _ = projection;
    _ = dense_gpu;
    _ = tfq5;
}
