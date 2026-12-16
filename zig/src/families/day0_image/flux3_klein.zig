//! FLUX.3 [klein] Day-0 contract: its transformer config parsed and validated before any weights; dormant, not served.
const std = @import("std");
const f = @import("fields.zig");
const dt = @import("dtype.zig");
const geo = @import("geometry.zig");

pub const pipeline_class = "Flux3KleinPipeline";
pub const transformer_class = "Flux3Transformer2DModel";
pub const max_axes = 4;
/// The most double-stream, and the most single-stream, blocks the contract admits.
pub const max_layers: u32 = 256;

/// A Flux3Transformer2DModel geometry: double-stream then single-stream blocks over packed latents and text rows.
pub const Geometry = struct {
    double_layers: u32,
    single_layers: u32,
    heads: u32,
    head_dim: u32,
    hidden: u32,
    mlp_width: u32,
    in_channels: u32,
    out_channels: u32,
    patch: u32,
    context: u32,
    time_dim: u32,
    axes: [max_axes]u32 = @splat(0),
    axes_len: u32,
    theta: f64,
    eps: f64,
    guidance: bool,
    dtype: ?dt.Dtype,

    pub fn rope(g: *const Geometry) []const u32 {
        return g.axes[0..g.axes_len];
    }

    /// The latent grid of a width x height image; the widest per-row buffer is the fused single-block input.
    pub fn grid(g: *const Geometry, width: usize, height: usize) !geo.Grid {
        const two_mlp = std.math.mul(u32, 2, g.mlp_width) catch return error.ImageTooLarge;
        const widest = std.math.add(u32, g.hidden, two_mlp) catch return error.ImageTooLarge;
        return geo.grid(width, height, widest);
    }
};

/// Reads transformer/config.json: exact types, bounds and cross-field rules; any violation is a named error.
pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Geometry {
    const doc = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch |e| return if (e == error.OutOfMemory) e else error.BadConfig;
    defer doc.deinit();
    const o = try f.object(doc.value);
    try f.class(o, transformer_class, error.NotFlux3Klein);
    var axes: [max_axes]u32 = @splat(0);
    const rope = try f.ints(o, "axes_dims_rope", &axes, 1, 512);
    var g: Geometry = .{
        .double_layers = try f.int(o, "num_layers", 0, max_layers),
        .single_layers = try f.int(o, "num_single_layers", 0, max_layers),
        .heads = try f.int(o, "num_attention_heads", 1, 256),
        .head_dim = try f.int(o, "attention_head_dim", 2, 512),
        .hidden = 0,
        .mlp_width = 0,
        .in_channels = try f.int(o, "in_channels", 1, 4096),
        .out_channels = 0,
        .patch = try f.intOr(o, "patch_size", 1, 1, geo.max_patch),
        .context = try f.int(o, "joint_attention_dim", 1, 1 << 16),
        .time_dim = try f.intOr(o, "timestep_guidance_channels", 256, 2, 4096),
        .axes = axes,
        .axes_len = @intCast(rope.len),
        .theta = try f.number(o, "rope_theta", 0, 1e9),
        .eps = try f.numberOr(o, "eps", 1e-6, 0, 1e-2),
        .guidance = try f.flagOr(o, "guidance_embeds", false),
        .dtype = try dt.ofConfig(o),
    };
    g.out_channels = try f.intOr(o, "out_channels", g.in_channels, 1, 4096);
    g.hidden = try geo.hidden(g.heads, g.head_dim);
    g.mlp_width = try geo.mlp(g.hidden, try f.numberOr(o, "mlp_ratio", 3, 0, 16));
    try validate(&g);
    return g;
}

/// The cross-field rules a parsed or hand-built geometry must meet.
pub fn validate(g: *const Geometry) !void {
    if (g.double_layers > max_layers or g.single_layers > max_layers) return error.TooManyLayers;
    if (g.double_layers + g.single_layers == 0) return error.NoLayers;
    if (g.hidden != try geo.hidden(g.heads, g.head_dim)) return error.WidthMismatch;
    if (g.axes_len == 0 or g.axes_len > max_axes) return error.RopeMismatch;
    try geo.rope(g.rope(), g.head_dim);
    if (g.out_channels != g.in_channels) return error.ChannelMismatch;
    try geo.patch(g.patch, g.in_channels);
    if (g.time_dim % 2 != 0) return error.OddTimeDim;
    if (g.mlp_width == 0 or g.mlp_width > geo.max_mlp_width) return error.MlpNotWhole;
    if (!std.math.isFinite(g.theta) or !(g.theta > 0) or !std.math.isFinite(g.eps) or !(g.eps > 0)) return error.BadField;
}
