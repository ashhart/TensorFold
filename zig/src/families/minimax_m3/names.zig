//! MiniMax-M3.1-Flash's checkpoint names for both trees; top and layer emit each in its loader's read order.
const std = @import("std");
const cfg = @import("config.zig");

/// Which checkpoint tree.
pub const Layout = enum { mlx, exl3 };

/// What a name names: `module` — the format owns its parts; `tensor` — the name itself, read whole.
pub const Kind = enum { module, tensor };

/// What a name is: the loader's dtype and shape checks follow the role.
pub const Role = enum {
    embed,
    head,
    final_norm,
    in_norm,
    post_norm,
    qkv_proj, // MLX: q|k|v|index q|index k stacked
    o_proj,
    q_proj,
    k_proj,
    v_proj,
    index_q_proj,
    index_k_proj,
    q_norm,
    k_norm,
    index_q_norm,
    index_k_norm,
    dense_gate_up, // MLX: gate|up stacked
    dense_gate,
    dense_up,
    dense_down,
    router,
    router_bias,
    shared_gate_up, // MLX: the shared expert's gate|up stacked
    shared_gate,
    shared_up,
    shared_down,
    switch_gate_up, // MLX: every expert's gate|up rows stacked under switch_mlp
    switch_down,
    experts, // the pack's routed experts, w1|w3|w2 each, grouped in one read
};

/// The converted MLX checkpoint's root: every tensor sits under it.
pub const mlx_root = "model.";
/// The published pack's root: the language tower sits under `language_model.model.`.
pub const exl3_root = "language_model.";

/// Layer `i`'s stem in each tree (`{d}` takes the layer index).
pub const layer_mlx = mlx_root ++ "layers.{d}.";
pub const layer_exl3 = exl3_root ++ "model.layers.{d}.";

/// The token embedding, the head and the final norm; the pack's tensor names append ".weight".
pub const embed_tokens = "embed_tokens";
pub const lm_head = "lm_head";
pub const final_norm = "norm.weight";
/// The same three as the pack's full paths.
pub const embed_exl3 = exl3_root ++ "model." ++ embed_tokens ++ ".weight";
pub const norm_exl3 = exl3_root ++ "model." ++ final_norm;
pub const head_exl3 = exl3_root ++ lm_head;

/// The per-layer modules both trees name.
pub const self_attn = "self_attn";
pub const mlp = "mlp";
pub const block_sparse_moe = "block_sparse_moe";
pub const switch_mlp = "switch_mlp"; // MLX: the routed experts' stacked module
pub const shared_experts = "shared_experts";
pub const experts_dir = "experts";

/// The layer norms either side of a block.
pub const in_norm = "input_layernorm.weight";
pub const post_norm = "post_attention_layernorm.weight";

/// Attention projections: MLX stacks q|k|v|index q|index k as qkv_proj; the pack keeps each.
pub const qkv_proj = "qkv_proj";
pub const q_proj = "q_proj";
pub const k_proj = "k_proj";
pub const v_proj = "v_proj";
pub const o_proj = "o_proj";
pub const index_q_proj = "index_q_proj";
pub const index_k_proj = "index_k_proj";
/// The four head norms (scaled by 1 + w).
pub const q_norm = "q_norm.weight";
pub const k_norm = "k_norm.weight";
pub const index_q_norm = "index_q_norm.weight";
pub const index_k_norm = "index_k_norm.weight";

/// MLP projections: MLX stacks gate|up as gate_up_proj; the pack keeps each.
pub const gate_up_proj = "gate_up_proj";
pub const gate_proj = "gate_proj";
pub const up_proj = "up_proj";
pub const down_proj = "down_proj";

/// The router's fp32 tensors under the moe module.
pub const router = "gate.weight";
pub const router_bias = "e_score_correction_bias";

fn emit(sink: anytype, buf: []u8, stem: []const u8, tail: []const u8, role: Role, kind: Kind) !void {
    try sink.put(try std.fmt.bufPrint(buf, "{s}{s}", .{ stem, tail }), role, kind);
}

/// The model's own names in `layout`'s read order: MLX before its layers, the pack after.
pub fn top(comptime layout: Layout, sink: anytype) !void {
    switch (layout) {
        .mlx => {
            try sink.put(mlx_root ++ embed_tokens, .embed, .module);
            try sink.put(lm_head, .head, .module);
            try sink.put(mlx_root ++ final_norm, .final_norm, .tensor);
        },
        .exl3 => {
            try sink.put(embed_exl3, .embed, .tensor);
            try sink.put(norm_exl3, .final_norm, .tensor);
            try sink.put(head_exl3, .head, .module);
        },
    }
}

/// Layer `i`'s names in `layout`'s read order; `c.layer[i].moe` picks the FFN.
pub fn layer(comptime layout: Layout, c: *const cfg.Config, i: usize, sink: anytype) !void {
    var pb: [96]u8 = undefined;
    const p = try std.fmt.bufPrint(&pb, if (layout == .mlx) layer_mlx else layer_exl3, .{i});
    var eb: [256]u8 = undefined;
    try emit(sink, &eb, p, in_norm, .in_norm, .tensor);
    try emit(sink, &eb, p, post_norm, .post_norm, .tensor);
    switch (layout) {
        .mlx => {
            try emit(sink, &eb, p, self_attn ++ "." ++ qkv_proj, .qkv_proj, .module);
            try emit(sink, &eb, p, self_attn ++ "." ++ o_proj, .o_proj, .module);
        },
        .exl3 => {
            try emit(sink, &eb, p, self_attn ++ "." ++ index_q_proj ++ ".weight", .index_q_proj, .tensor);
            try emit(sink, &eb, p, self_attn ++ "." ++ index_k_proj ++ ".weight", .index_k_proj, .tensor);
            try emit(sink, &eb, p, self_attn ++ "." ++ q_proj, .q_proj, .module);
            try emit(sink, &eb, p, self_attn ++ "." ++ k_proj, .k_proj, .module);
            try emit(sink, &eb, p, self_attn ++ "." ++ v_proj, .v_proj, .module);
            try emit(sink, &eb, p, self_attn ++ "." ++ o_proj, .o_proj, .module);
        },
    }
    try emit(sink, &eb, p, self_attn ++ "." ++ q_norm, .q_norm, .tensor);
    try emit(sink, &eb, p, self_attn ++ "." ++ k_norm, .k_norm, .tensor);
    try emit(sink, &eb, p, self_attn ++ "." ++ index_q_norm, .index_q_norm, .tensor);
    try emit(sink, &eb, p, self_attn ++ "." ++ index_k_norm, .index_k_norm, .tensor);
    if (!c.layer[i].moe) switch (layout) {
        .mlx => {
            try emit(sink, &eb, p, mlp ++ "." ++ gate_up_proj, .dense_gate_up, .module);
            try emit(sink, &eb, p, mlp ++ "." ++ down_proj, .dense_down, .module);
        },
        .exl3 => {
            try emit(sink, &eb, p, mlp ++ "." ++ gate_proj, .dense_gate, .module);
            try emit(sink, &eb, p, mlp ++ "." ++ up_proj, .dense_up, .module);
            try emit(sink, &eb, p, mlp ++ "." ++ down_proj, .dense_down, .module);
        },
    } else switch (layout) {
        .mlx => {
            try emit(sink, &eb, p, mlp ++ "." ++ router, .router, .tensor);
            try emit(sink, &eb, p, mlp ++ "." ++ router_bias, .router_bias, .tensor);
            try emit(sink, &eb, p, mlp ++ "." ++ switch_mlp ++ "." ++ gate_up_proj, .switch_gate_up, .module);
            try emit(sink, &eb, p, mlp ++ "." ++ switch_mlp ++ "." ++ down_proj, .switch_down, .module);
            try emit(sink, &eb, p, mlp ++ "." ++ shared_experts ++ "." ++ gate_up_proj, .shared_gate_up, .module);
            try emit(sink, &eb, p, mlp ++ "." ++ shared_experts ++ "." ++ down_proj, .shared_down, .module);
        },
        .exl3 => {
            try emit(sink, &eb, p, block_sparse_moe ++ "." ++ router, .router, .tensor);
            try emit(sink, &eb, p, block_sparse_moe ++ "." ++ router_bias, .router_bias, .tensor);
            try emit(sink, &eb, p, block_sparse_moe ++ "." ++ shared_experts ++ "." ++ gate_proj, .shared_gate, .module);
            try emit(sink, &eb, p, block_sparse_moe ++ "." ++ shared_experts ++ "." ++ up_proj, .shared_up, .module);
            try emit(sink, &eb, p, block_sparse_moe ++ "." ++ shared_experts ++ "." ++ down_proj, .shared_down, .module);
            try emit(sink, &eb, p, block_sparse_moe ++ "." ++ experts_dir, .experts, .module);
        },
    }
}

/// A routed expert `e`'s tensor `p` ("w1" gate, "w3" up, "w2" down) in the pack.
pub fn expertExl3(buf: []u8, i: usize, e: usize, p: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.{s}", .{ i, e, p });
}

test "the stems give both trees' full paths" {
    var buf: [192]u8 = undefined;
    try std.testing.expectEqualStrings("language_model.model.layers.4.block_sparse_moe.experts.9.w3", try expertExl3(&buf, 4, 9, "w3"));
}
