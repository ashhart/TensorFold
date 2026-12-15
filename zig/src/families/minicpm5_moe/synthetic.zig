//! Small deterministic MiniCPM5 MoE models for the forward tests: the release's flags at a width the host runs.
const std = @import("std");
const cfg = @import("config.zig");
const model = @import("model.zig");
const ops = @import("ops.zig");

/// The release's structure (gated, untied, one dense layer, one shared expert) at 64 wide with 8 experts, top 3.
pub fn tiny() cfg.Config {
    var c: cfg.Config = .{
        .hidden = 64,
        .intermediate = 96,
        .layers = 3,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 16,
        .vocab = 40,
        .window = 64,
        .eps = 1e-6,
        .rope_theta = 5000000,
        .tie = false,
        .gated = true,
        .experts = 8,
        .shared = 1,
        .top_k = 3,
        .moe_inter = 24,
        .dense_layers = 1,
        .routed_scale = 3.66,
    };
    c.eos[0] = 1;
    c.eos_len = 1;
    return c;
}

const Gen = struct {
    a: std.mem.Allocator,
    rng: std.Random.DefaultPrng,

    /// `n` BF16 values uniform in (-scale, scale).
    fn fill(g: *Gen, n: usize, scale: f64) ![]f64 {
        const out = try g.a.alloc(f64, n);
        for (out) |*v| v.* = ops.bf16((g.rng.random().float(f64) * 2 - 1) * scale);
        return out;
    }
    fn norm(g: *Gen, n: usize) ![]f64 {
        const out = try g.fill(n, 0.25);
        for (out) |*v| v.* = ops.bf16(1 + v.*);
        return out;
    }
    fn mlp(g: *Gen, hidden: usize, inter: usize) !model.Mlp {
        const hs = 1 / @sqrt(@as(f64, @floatFromInt(hidden)));
        const is = 1 / @sqrt(@as(f64, @floatFromInt(inter)));
        return .{ .gate = try g.fill(inter * hidden, 2 * hs), .up = try g.fill(inter * hidden, 2 * hs), .down = try g.fill(hidden * inter, 2 * is), .inter = inter };
    }
};

/// Weights for `c` from `seed`, allocated in `a` (an arena: nothing is freed piecewise).
pub fn weights(a: std.mem.Allocator, c: cfg.Config, seed: u64) !model.Weights {
    var g: Gen = .{ .a = a, .rng = .init(seed) };
    const h: usize = c.hidden;
    const hs = 1 / @sqrt(@as(f64, @floatFromInt(h)));
    const layers = try a.alloc(model.Layer, c.layers);
    for (layers, 0..) |*l, i| {
        l.* = .{
            .in_norm = try g.norm(h),
            .post_norm = try g.norm(h),
            .q = try g.fill(@as(usize, @intCast(c.qRows())) * h, 3 * hs),
            .k = try g.fill(@as(usize, @intCast(c.kvRows())) * h, 3 * hs),
            .v = try g.fill(@as(usize, @intCast(c.kvRows())) * h, 2 * hs),
            .o = try g.fill(h * @as(usize, @intCast(c.attnWidth())), hs),
            .ffn = undefined,
        };
        if (!c.isMoe(i)) {
            l.ffn = .{ .dense = try g.mlp(h, c.intermediate) };
            continue;
        }
        const experts = try a.alloc(model.Mlp, c.experts);
        for (experts) |*e| e.* = try g.mlp(h, c.moe_inter);
        const bias = try a.alloc(f64, c.experts);
        for (bias) |*b| b.* = ops.f32r((g.rng.random().float(f64) * 2 - 1) * 0.05);
        l.ffn = .{ .moe = .{
            .router = try g.fill(c.experts * h, 4 * hs),
            .bias = bias,
            .experts = experts,
            .shared = if (c.shared > 0) try g.mlp(h, c.sharedInter()) else null,
        } };
    }
    const embed = try g.fill(c.vocab * h, 1);
    return .{ .c = c, .embed = embed, .layers = layers, .norm = try g.norm(h), .head = if (c.tie) embed else try g.fill(c.vocab * h, 2 * hs) };
}
