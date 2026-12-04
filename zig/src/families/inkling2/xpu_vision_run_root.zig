//! tf-xpu-vision-run in one module: the tower plan and its host code both import image.zig.
pub const plan = @import("xpu_attention.zig");
pub const host = @import("xpu_vision_host.zig");
