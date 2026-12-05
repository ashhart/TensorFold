//! The shared EXLR8 backend operators needed by their compile-only contract roots.
pub const exlr8 = @import("exlr8.zig");
pub const exlr8_projection = @import("exlr8_projection.zig");
pub const exlr8_dense_gpu = @import("exlr8_dense_gpu.zig");
pub const projection = exlr8_projection;
pub const exlr8_prompt = @import("exlr8_prompt.zig");
