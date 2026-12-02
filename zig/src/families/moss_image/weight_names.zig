//! MOSS-Image transformer tensor map shared across CUDA and Metal loaders without device or runtime imports.
const std = @import("std");
const cfg = @import("config.zig");
const host = @import("host.zig");

pub const index_file = "diffusion_pytorch_model.safetensors.index.json";
pub const single_file = "diffusion_pytorch_model.safetensors";

/// A joint block: attention projections, the MLP's (hidden | gate) and its down projection, then the norms.
pub fn Block(comptime Ref: type) type {
    return struct {
        q: Ref,
        k: Ref,
        v: Ref,
        o: Ref,
        up_gate: Ref,
        down: Ref,
        norm1: Ref,
        norm2: Ref,
        q_norm: Ref,
        k_norm: Ref,
    };
}

/// A prompt refiner block: q, k, v packed in one projection, every projection with a bias, no modulation.
pub fn TextBlock(comptime Ref: type) type {
    return struct {
        norm1: Ref,
        norm2: Ref,
        q_norm: Ref,
        k_norm: Ref,
        qkv: Ref,
        qkv_b: Ref,
        proj: Ref,
        proj_b: Ref,
        gate: Ref,
        gate_b: Ref,
        up: Ref,
        up_b: Ref,
        down: Ref,
        down_b: Ref,
    };
}

pub fn Loaded(comptime Ref: type) type {
    return struct {
        blocks: [cfg.layers]Block(Ref),
        text: [cfg.text_layers]TextBlock(Ref),
        text_in: Ref,
        text_in_b: Ref,
        video_in: Ref,
        video_in_b: Ref,
        final_norm: Ref,
        final_out: Ref,
        bands: [cfg.bands]f32,
        modulation: host.Weights,
    };
}

const h = cfg.hidden;
const f = cfg.ffn;
const d = cfg.head_dim;

pub const expected_tensors: usize = 10 * cfg.layers + 14 * cfg.text_layers + 6 + 1 + 8;

/// Load every MOSS-Image transformer tensor through `loader` in the checkpoint's fixed order.
pub fn load(comptime Ref: type, loader: anytype) !Loaded(Ref) {
    var out: Loaded(Ref) = undefined;
    var name: [96]u8 = undefined;
    for (&out.blocks, 0..) |*b, i| {
        const fields = .{
            .{ "proj.q.weight", &b.q, &[_]usize{ h, h } },
            .{ "proj.k.weight", &b.k, &[_]usize{ h, h } },
            .{ "proj.v.weight", &b.v, &[_]usize{ h, h } },
            .{ "proj.o.weight", &b.o, &[_]usize{ h, h } },
            .{ "proj.ffn_up_gate.weight", &b.up_gate, &[_]usize{ 2 * f, h } },
            .{ "proj.ffn_down.weight", &b.down, &[_]usize{ h, f } },
            .{ "norm1.weight", &b.norm1, &[_]usize{h} },
            .{ "norm2.weight", &b.norm2, &[_]usize{h} },
            .{ "q_norm.weight", &b.q_norm, &[_]usize{d} },
            .{ "k_norm.weight", &b.k_norm, &[_]usize{d} },
        };
        inline for (fields) |x| x[1].* = try loader.take(try std.fmt.bufPrint(&name, "layers.{d}.{s}", .{ i, x[0] }), x[2]);
    }
    for (&out.text, 0..) |*b, i| {
        const fields = .{
            .{ "norm1.weight", &b.norm1, &[_]usize{h} },
            .{ "norm2.weight", &b.norm2, &[_]usize{h} },
            .{ "q_norm.weight", &b.q_norm, &[_]usize{d} },
            .{ "k_norm.weight", &b.k_norm, &[_]usize{d} },
            .{ "qkv.weight", &b.qkv, &[_]usize{ 3 * h, h } },
            .{ "qkv.bias", &b.qkv_b, &[_]usize{3 * h} },
            .{ "proj.weight", &b.proj, &[_]usize{ h, h } },
            .{ "proj.bias", &b.proj_b, &[_]usize{h} },
            .{ "ffn_gate.weight", &b.gate, &[_]usize{ f, h } },
            .{ "ffn_gate.bias", &b.gate_b, &[_]usize{f} },
            .{ "ffn_up.weight", &b.up, &[_]usize{ f, h } },
            .{ "ffn_up.bias", &b.up_b, &[_]usize{f} },
            .{ "ffn_down.weight", &b.down, &[_]usize{ h, f } },
            .{ "ffn_down.bias", &b.down_b, &[_]usize{h} },
        };
        inline for (fields) |x| {
            const full = try std.fmt.bufPrint(&name, "text_embedder.blocks.{d}.{s}", .{ i, x[0] });
            x[1].* = try loader.take(full, x[2]);
        }
    }
    out.text_in = try loader.take("text_embedder.proj.weight", &.{ h, cfg.context });
    out.text_in_b = try loader.take("text_embedder.proj.bias", &.{h});
    out.video_in = try loader.take("video_embedder.weight", &.{ h, cfg.channels });
    out.video_in_b = try loader.take("video_embedder.bias", &.{h});
    out.final_norm = try loader.take("final_norm_video.weight", &.{h});
    out.final_out = try loader.take("final_linear_video.weight", &.{ cfg.channels, h });
    out.bands = try loader.bands("rope.bands", &.{cfg.bands});
    out.modulation = .{
        .time_1 = try loader.values("time_embedding.0.weight", &.{ h, cfg.time_dim }),
        .time_1_b = try loader.values("time_embedding.0.bias", &.{h}),
        .time_2 = try loader.values("time_embedding.2.weight", &.{ h, h }),
        .time_2_b = try loader.values("time_embedding.2.bias", &.{h}),
        .blocks = try loader.values("shared_block_modulation.weight", &.{ 6 * h, h }),
        .blocks_b = try loader.values("shared_block_modulation.bias", &.{6 * h}),
        .head = try loader.values("video_head_modulation.weight", &.{ 2 * h, h }),
        .head_b = try loader.values("video_head_modulation.bias", &.{2 * h}),
    };
    return out;
}
