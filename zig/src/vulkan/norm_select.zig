//! Which image each of the six norm pipelines runs; pure, so host-tested without Vulkan headers or a driver.

/// The four ordinary norm sites (norm_mlp.zig); each fold image is the optional `<name>_sg` field.
pub const ordinary = [_][]const u8{ "norm_bf16", "norm_f32", "norm_f32_in", "norm_bf16_in" };
/// The two gated norm sites (gdn.zig), with the same `<name>_sg` fold field.
pub const gated = [_][]const u8{ "fast_norm_gated_bf16", "fast_norm_gated_f32" };

/// The fold only when `sg` (opted in and capable) and its image is present; otherwise the tree image.
pub fn pick(shaders: anytype, comptime tree: []const u8, sg: bool) []align(4) const u8 {
    if (!sg) return @field(shaders, tree);
    return @field(shaders, tree ++ "_sg") orelse @field(shaders, tree);
}
