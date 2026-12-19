//! Zero-copy BF16 weight resolution for Muse Glimmer 1.5 text decoder.
const std = @import("std");
const config = @import("config.zig");
const store = @import("store.zig");

const Ref = store.Ref;

pub const Layer = struct {
    input_norm: Ref,
    q_proj: Ref,
    k_proj: Ref,
    v_proj: Ref,
    gate_proj: Ref,
    o_proj: Ref,
    post_attn_norm: Ref,
    pre_ffn_norm: Ref,
    mlp_gate: Ref,
    mlp_up: Ref,
    mlp_down: Ref,
    post_ffn_norm: Ref,
};

pub const Model = struct {
    a: std.mem.Allocator,
    c: config.Config,
    embed: Ref,
    final_norm: Ref,
    lm_head: Ref,
    layers: []Layer,

    pub fn load(a: std.mem.Allocator, c: config.Config, src: store.Source) !Model {
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const V = c.vocab;

        // Detect canonical `model.language_model.` prefix vs text-only `model.` prefix.
        const has_lm_prefix = (try src.getOptional("model.language_model.embed_tokens.weight", .bf16, &.{ V, H })) != null;
        const pfx = if (has_lm_prefix) "model.language_model." else "model.";

        var name_buf: [256]u8 = undefined;
        const embed = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{pfx}), .bf16, &.{ V, H })).ref;
        const final_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{pfx}), .bf16, &.{H})).ref;
        const lm_head = (try src.get("lm_head.weight", .bf16, &.{ V, H })).ref;

        const layers = try a.alloc(Layer, c.layers);
        errdefer a.free(layers);

        for (0..c.layers) |li| {
            layers[li] = .{
                .input_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.input_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .q_proj = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ pfx, li }), .bf16, &.{ Q, H })).ref,
                .k_proj = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ pfx, li }), .bf16, &.{ KV, H })).ref,
                .v_proj = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ pfx, li }), .bf16, &.{ KV, H })).ref,
                .gate_proj = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.gate_proj.weight", .{ pfx, li }), .bf16, &.{ Q, H })).ref,
                .o_proj = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ pfx, li }), .bf16, &.{ H, Q })).ref,
                .post_attn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .pre_ffn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .mlp_gate = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ pfx, li }), .bf16, &.{ I, H })).ref,
                .mlp_up = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.up_proj.weight", .{ pfx, li }), .bf16, &.{ I, H })).ref,
                .mlp_down = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.down_proj.weight", .{ pfx, li }), .bf16, &.{ H, I })).ref,
                .post_ffn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
            };
        }

        return .{
            .a = a,
            .c = c,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
        };
    }

    pub fn deinit(m: *Model) void {
        m.a.free(m.layers);
    }
};
