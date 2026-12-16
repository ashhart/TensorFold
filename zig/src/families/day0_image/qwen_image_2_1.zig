//! Qwen-Image-2.1 Day-0 contract: any well-formed transformer geometry, parsed and validated; dormant, not served.
const std = @import("std");
const f = @import("fields.zig");
const dt = @import("dtype.zig");
const geo = @import("geometry.zig");

pub const pipeline_class = "QwenImage21Pipeline";
pub const transformer_class = "QwenImage21Transformer2DModel";

/// A QwenImage21Transformer2DModel geometry: one stack of joint blocks with three rotary axes (frame, height, width).
pub const Geometry = struct {
    layers: u32,
    heads: u32,
    head_dim: u32,
    hidden: u32,
    mlp_width: u32,
    in_channels: u32,
    out_channels: u32,
    patch: u32,
    context: u32,
    mlp_ratio: u32,
    axes: [3]u32,
    causal: bool,
    eps: f64,
    dtype: ?dt.Dtype,

    /// The latent grid of a width x height image; the widest per-row buffer is the MLP's.
    pub fn grid(g: *const Geometry, width: usize, height: usize) !geo.Grid {
        return geo.grid(width, height, g.mlp_width);
    }
};

/// The released checkpoint's geometry, which the existing qwen_image family serves.
pub const released: Geometry = .{
    .layers = 32,
    .heads = 32,
    .head_dim = 128,
    .hidden = 4096,
    .mlp_width = 3 * 4096,
    .in_channels = 64,
    .out_channels = 64,
    .patch = 1,
    .context = 4096,
    .mlp_ratio = 3,
    .axes = .{ 16, 56, 56 },
    .causal = true,
    .eps = 1e-6,
    .dtype = null,
};

/// Whether `g` is the released geometry, its declared dtype aside.
pub fn isReleased(g: *const Geometry) bool {
    var bare = g.*;
    bare.dtype = null;
    return std.meta.eql(bare, released);
}

/// Reads transformer/config.json: exact types, bounds and cross-field rules; any violation is a named error.
pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Geometry {
    const doc = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch |e| return if (e == error.OutOfMemory) e else error.BadConfig;
    defer doc.deinit();
    const o = try f.object(doc.value);
    try f.class(o, transformer_class, error.NotQwenImage21);
    var axes: [3]u32 = @splat(0);
    if ((try f.ints(o, "axes_dims_rope", &axes, 1, 512)).len != 3) return error.RopeMismatch;
    var g: Geometry = .{
        .layers = try f.int(o, "num_layers", 1, 256),
        .heads = try f.int(o, "num_attention_heads", 1, 256),
        .head_dim = try f.int(o, "attention_head_dim", 2, 512),
        .hidden = 0,
        .mlp_width = 0,
        .in_channels = try f.int(o, "in_channels", 1, 4096),
        .out_channels = 0,
        .patch = try f.int(o, "patch_size", 1, geo.max_patch),
        .context = try f.int(o, "context_in_dim", 1, 1 << 16),
        .mlp_ratio = try f.int(o, "mlp_ratio", 1, 16),
        .axes = axes,
        .causal = try f.flag(o, "causal_condition"),
        .eps = try f.number(o, "eps", 0, 1e-2),
        .dtype = try dt.ofConfig(o),
    };
    g.out_channels = try f.intOr(o, "out_channels", g.in_channels, 1, 4096);
    g.hidden = try geo.hidden(g.heads, g.head_dim);
    g.mlp_width = try geo.mlp(g.hidden, @floatFromInt(g.mlp_ratio));
    try validate(&g);
    return g;
}

/// The cross-field rules a parsed or hand-built geometry must meet.
pub fn validate(g: *const Geometry) !void {
    if (g.layers == 0) return error.NoLayers;
    if (g.hidden != try geo.hidden(g.heads, g.head_dim)) return error.WidthMismatch;
    try geo.rope(&g.axes, g.head_dim);
    if (g.out_channels != g.in_channels) return error.ChannelMismatch;
    try geo.patch(g.patch, g.in_channels);
    if (g.mlp_width != try geo.mlp(g.hidden, @floatFromInt(g.mlp_ratio))) return error.MlpNotWhole;
    if (!std.math.isFinite(g.eps) or !(g.eps > 0)) return error.BadField;
}
