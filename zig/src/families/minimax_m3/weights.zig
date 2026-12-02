//! The converted MiniMax-M3.1-Flash checkpoint as row-projection matrices: stacked projections, fp32 routers.
const std = @import("std");
const ck = @import("../../core/checkpoint_metal.zig");
const rows = @import("../../core/row_projection.zig");
const mlx_affine = @import("../../core/quant/mlx_affine.zig");
const cfg = @import("config.zig");
const names = @import("names.zig");

pub const Tensor = ck.Tensor;
pub const Linear = rows.Weights;

/// q | k | v | index q | index k stacked by rows (one launch), o; the four head norms (Gemma's: scaled by 1 + w).
pub const Attention = struct { qkv: Linear, o: Linear, q_norm: Tensor, k_norm: Tensor, iq_norm: Tensor, ik_norm: Tensor };
/// gate | up stacked by rows.
pub const Mlp = struct { gu: Linear, down: Linear };
/// The fp32 router [experts, hidden] and its score bias, the experts (gate | up rows each) and the shared expert.
pub const Moe = struct { router: Tensor, bias: Tensor, gu: rows.Experts, down: rows.Experts, shared: Mlp };
pub const Layer = struct { input_norm: Tensor, post_norm: Tensor, attn: Attention, ffn: union(enum) { dense: Mlp, moe: Moe } };

pub const Weights = struct {
    embed: Linear,
    head: Linear,
    norm: Tensor,
    layers: []Layer,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        gpa.free(w.layers);
    }
};

fn tensor(c: *const ck.Checkpoint, name: []const u8, dtype: ck.DType, dims: []const usize) !Tensor {
    const t = try c.get(name);
    mlx_affine.require(t, dtype, dims) catch {
        std.log.err("minimax_m3: {s} is not {s}{any}", .{ name, @tagName(dtype), dims });
        return error.UnexpectedMiniMaxTensor;
    };
    return t;
}

/// The affine module named `base` (core/quant/mlx_affine.zig) as a row-kernel matrix.
pub fn module(c: *const ck.Checkpoint, base: []const u8, stack: usize, n: usize, k: usize) !Linear {
    return rows.affine(try mlx_affine.read(c, base, .{ .stack = stack, .n = n, .k = k }));
}

/// The MLX loader's side of `names.layer`'s calls: each name lands in its layer's field.
const Sink = struct {
    c: *const ck.Checkpoint,
    f: *const cfg.Config,
    h: usize,
    qn: usize,
    d: usize,
    w: *Weights = undefined,
    l: Layer = undefined,
    dense: Mlp = undefined,
    moe: Moe = undefined,
    shared: Mlp = undefined,

    pub fn put(s: *Sink, name: []const u8, role: names.Role, kind: names.Kind) !void {
        _ = kind; // the role decides how the name is read
        const f = s.f;
        switch (role) {
            .embed => s.w.embed = try module(s.c, name, 1, f.vocab, s.h),
            .head => s.w.head = try module(s.c, name, 1, f.vocab, s.h),
            .final_norm => s.w.norm = try tensor(s.c, name, .bf16, &.{s.h}),
            .in_norm => s.l.input_norm = try tensor(s.c, name, .bf16, &.{s.h}),
            .post_norm => s.l.post_norm = try tensor(s.c, name, .bf16, &.{s.h}),
            .qkv_proj => s.l.attn.qkv = try module(s.c, name, 1, f.qkvRows(), s.h),
            .o_proj => s.l.attn.o = try module(s.c, name, 1, s.h, s.qn),
            .q_norm => s.l.attn.q_norm = try tensor(s.c, name, .bf16, &.{s.d}),
            .k_norm => s.l.attn.k_norm = try tensor(s.c, name, .bf16, &.{s.d}),
            .index_q_norm => s.l.attn.iq_norm = try tensor(s.c, name, .bf16, &.{f.index_dim}),
            .index_k_norm => s.l.attn.ik_norm = try tensor(s.c, name, .bf16, &.{f.index_dim}),
            .dense_gate_up => s.dense.gu = try module(s.c, name, 1, 2 * @as(usize, f.dense_intermediate), s.h),
            .dense_down => s.dense.down = try module(s.c, name, 1, s.h, f.dense_intermediate),
            .router => s.moe.router = try tensor(s.c, name, .f32, &.{ f.experts, s.h }),
            .router_bias => s.moe.bias = try tensor(s.c, name, .f32, &.{f.experts}),
            .switch_gate_up => s.moe.gu = .{ .one = try module(s.c, name, f.experts, 2 * @as(usize, f.moe_intermediate), s.h), .experts = f.experts, .repeat = 1 },
            .switch_down => s.moe.down = .{ .one = try module(s.c, name, f.experts, s.h, f.moe_intermediate), .experts = f.experts, .repeat = 1 },
            .shared_gate_up => s.shared.gu = try module(s.c, name, 1, 2 * @as(usize, f.shared_intermediate), s.h),
            .shared_down => s.shared.down = try module(s.c, name, 1, s.h, f.shared_intermediate),
            else => unreachable, // the pack's own roles never come up under .mlx
        }
    }

    /// The layer as the emitted names left it.
    fn out(s: *const Sink, moe: bool) Layer {
        var l = s.l;
        if (moe) {
            var m = s.moe;
            m.shared = s.shared;
            l.ffn = .{ .moe = m };
        } else l.ffn = .{ .dense = s.dense };
        return l;
    }
};

pub fn load(gpa: std.mem.Allocator, c: *const ck.Checkpoint, f: *const cfg.Config) !Weights {
    try cfg.validate(f);
    var w: Weights = .{ .embed = undefined, .head = undefined, .norm = undefined, .layers = try gpa.alloc(Layer, f.layers) };
    errdefer gpa.free(w.layers);
    var s: Sink = .{ .c = c, .f = f, .h = f.hidden, .qn = f.heads * f.head_dim, .d = f.head_dim, .w = &w };
    try names.top(.mlx, &s);
    for (w.layers, 0..) |*l, i| {
        s.l = undefined;
        try names.layer(.mlx, f, i, &s);
        l.* = s.out(f.layer[i].moe);
    }
    return w;
}
