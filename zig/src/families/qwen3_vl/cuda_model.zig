//! Qwen3-VL CUDA model state: embeds cuda_dense.model.Model plus 3D mRoPE pos3 and DeepStack src staging buffers.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const cfg = @import("config.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Geometry = dense.recipe.Geometry;

pub fn geometryOf(c: cfg.Config) Geometry {
    return .{
        .hidden = c.hidden,
        .layers = c.layers,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .vocab = c.vocab,
        .eps = c.eps,
        .context = c.context,
        .acc = c.qWidth() + 2 * c.kvWidth(),
        .wide = 2 * c.intermediate,
        .mid = c.intermediate,
        .theta = c.theta,
    };
}

pub const prompt_rows = dense.model.prompt_rows;
pub const round_rows = dense.model.round_rows;

pub const Model = struct {
    base: dense.model.Model,
    config: cfg.Config,
    pos3: DeviceBuffer,
    src: DeviceBuffer,

    /// Device bytes allocated at open for dense scratch, RoPE table, and mRoPE/DeepStack staging.
    pub fn openBytes(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, g: Geometry, context: usize, lane: *const cuda.qmmf.Lane) !usize {
        const dense_bytes = try dense.model.Model.openBytes(gpa, d, s, g, context, lane);
        return dense_bytes + aligned(3 * prompt_rows * 4) + aligned(prompt_rows * 4);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, c: cfg.Config, context: usize, lane: *const cuda.qmmf.Lane) !Model {
        const g = geometryOf(c);
        var base = try dense.model.Model.init(gpa, d, s, g, context, lane);
        errdefer base.deinit();
        var pos3 = try DeviceBuffer.alloc(d, 3 * prompt_rows * 4);
        errdefer pos3.free();
        const src = try DeviceBuffer.alloc(d, prompt_rows * 4);
        return .{ .base = base, .config = c, .pos3 = pos3, .src = src };
    }

    pub fn deinit(m: *Model) void {
        m.src.free();
        m.pos3.free();
        m.base.deinit();
    }

    pub fn attach(m: *Model, s: cuda.Stream, extra: usize, pool: usize) !void {
        try m.base.attach(s, extra, pool);
    }
};

fn aligned(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}
