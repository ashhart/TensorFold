//! Real Qwen forward and model declarations as an imported module, excluding their local device tests.
pub const fwd = @import("src/families/qwen3_5/forward.zig");
pub const st = @import("src/families/qwen3_5/state.zig");
pub const wts = @import("src/families/qwen3_5/weights.zig");
pub const Model = @import("src/families/qwen3_5/model.zig").Model;
pub const kernels = @import("src/families/qwen3_5/kernels.zig");
pub const twin = @import("src/families/qwen3_5/twin.zig");
pub const c = @import("src/families/qwen3_5/config.zig");
