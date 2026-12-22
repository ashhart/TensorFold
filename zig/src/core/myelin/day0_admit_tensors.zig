//! Day-0 admission parsers for MoE, layer types, linear attention, and strict tensor verification.
const std = @import("std");
const cfg = @import("day0_admit_config.zig");
const af = @import("day0_admit_frontier.zig");
const Allocator = std.mem.Allocator;

pub fn parseMoe(a: Allocator, o: std.json.ObjectMap, intermediate: u32, why: *[]const u8) !?cfg.Moe {
    why.* = "";
    const exp_key: ?[]const u8 = if (o.get("num_experts")) |v| (if (v != .null) "num_experts" else null) else if (o.get("num_local_experts")) |v| (if (v != .null) "num_local_experts" else null) else if (o.get("n_routed_experts")) |v| (if (v != .null) "n_routed_experts" else null) else null;
    const ek = exp_key orelse return null;
    const experts = try cfg.need(a, o, ek, why) orelse return null;
    if (experts == 1) return null; // dense checkpoint declaring num_experts: 1
    const topk_key: []const u8 = if (o.get("num_experts_per_tok") != null) "num_experts_per_tok" else "num_selected_experts";
    const top_k = try cfg.need(a, o, topk_key, why) orelse return null;
    if (experts < 2 or experts > cfg.max_experts or top_k > cfg.max_top_k or top_k > experts) {
        why.* = try std.fmt.allocPrint(a, "Day-0 routes 2 to {d} experts, the top 1 to {d} (this config: {d} experts, top {d})", .{ cfg.max_experts, cfg.max_top_k, experts, top_k });
        return null;
    }

    var norm_topk = true;
    if (o.get("norm_topk_prob")) |v| {
        if (v != .null) {
            if (v != .bool) return cfg.refuse(cfg.Moe, a, "norm_topk_prob", "true or false", why);
            norm_topk = v.bool;
        }
    }

    var sigmoid_router = false;
    if (o.get("scoring_func")) |v| {
        if (v != .null) {
            if (v != .string) return cfg.refuse(cfg.Moe, a, "scoring_func", "\"softmax\" or \"sigmoid\"", why);
            if (std.mem.eql(u8, v.string, "sigmoid")) {
                sigmoid_router = true;
            } else if (!std.mem.eql(u8, v.string, "softmax")) {
                return cfg.refuse(cfg.Moe, a, "scoring_func", "\"softmax\" or \"sigmoid\"", why);
            }
        }
    }

    const routed_scale = try cfg.optPositiveF(a, o, "routed_scaling_factor", 1.0, why) orelse return null;
    const sparse_step: u32 = if (o.get("decoder_sparse_step")) |v| (if (v != .null) try cfg.need(a, o, "decoder_sparse_step", why) orelse return null else 1) else 1;
    const first_k_dense: u32 = if (o.get("first_k_dense_replace")) |v| blk: {
        if (v == .null) break :blk 0;
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return cfg.refuse(cfg.Moe, a, "first_k_dense_replace", "a non-negative integer", why);
        break :blk @intCast(v.integer);
    } else 0;

    var mlp_only: []const u32 = &.{};
    if (o.get("mlp_only_layers")) |v| {
        if (v != .null) {
            if (v != .array) return cfg.refuse(cfg.Moe, a, "mlp_only_layers", "an array of layer indices", why);
            if (v.array.items.len > 0) {
                const arr = try a.alloc(u32, v.array.items.len);
                for (v.array.items, 0..) |item, i| {
                    if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) return cfg.refuse(cfg.Moe, a, "mlp_only_layers", "non-negative integer indices", why);
                    arr[i] = @intCast(item.integer);
                }
                mlp_only = arr;
            }
        }
    }

    const width = if (o.get("moe_intermediate_size")) |v| (if (v != .null) try cfg.need(a, o, "moe_intermediate_size", why) orelse return null else intermediate) else intermediate;

    var shared_width: u32 = 0;
    if (o.get("shared_expert_intermediate_size")) |v| {
        if (v != .null and v == .integer and v.integer > 0) shared_width = @intCast(v.integer);
    } else if (o.get("shared_experts_intermediate_size")) |v| {
        if (v != .null and v == .integer and v.integer > 0) shared_width = @intCast(v.integer);
    } else if (o.get("n_shared_experts")) |v| {
        if (v != .null and v == .integer and v.integer > 0) shared_width = @as(u32, @intCast(v.integer)) * width;
    }

    return .{
        .experts = experts,
        .top_k = top_k,
        .width = width,
        .norm_topk = norm_topk,
        .sigmoid_router = sigmoid_router,
        .routed_scaling_factor = routed_scale,
        .decoder_sparse_step = sparse_step,
        .first_k_dense_replace = first_k_dense,
        .mlp_only_layers = mlp_only,
        .shared_width = shared_width,
    };
}

pub fn parseLayerTypes(
    a: Allocator,
    tc: std.json.ObjectMap,
    layers: u32,
    mtype: []const u8,
    sliding_window: u32,
    sw_pattern: u32,
    max_window_layers: u32,
    why: *[]const u8,
) !?[]const cfg.LayerKind {
    if (tc.get("layer_types")) |ltv| {
        if (ltv != .null) {
            if (ltv != .array or ltv.array.items.len != layers) {
                return cfg.refuse([]const cfg.LayerKind, a, "layer_types", "an array of length num_hidden_layers", why);
            }
            const out = try a.alloc(cfg.LayerKind, layers);
            for (ltv.array.items, 0..) |item, i| {
                if (item != .string) return cfg.refuse([]const cfg.LayerKind, a, "layer_types", "strings", why);
                if (std.mem.eql(u8, item.string, "full_attention") or std.mem.eql(u8, item.string, "attention")) {
                    out[i] = .full_attention;
                } else if (std.mem.eql(u8, item.string, "sliding_attention") or std.mem.eql(u8, item.string, "sliding_window")) {
                    out[i] = .sliding_attention;
                } else if (std.mem.eql(u8, item.string, "linear_attention")) {
                    out[i] = .linear_attention;
                } else if (std.mem.eql(u8, item.string, "mla") or std.mem.eql(u8, item.string, "mla_attention") or std.mem.eql(u8, item.string, "dsa_attention")) {
                    out[i] = .mla_attention;
                } else if (std.mem.eql(u8, item.string, "mamba") or std.mem.eql(u8, item.string, "mamba2") or std.mem.eql(u8, item.string, "ssm") or std.mem.eql(u8, item.string, "mamba_ssm")) {
                    out[i] = .mamba_ssm;
                } else {
                    why.* = try std.fmt.allocPrint(a, "Day-0 does not implement layer_types entry \"{s}\"", .{item.string});
                    return null;
                }
            }
            return out;
        }
    }
    if (sliding_window == 0) return &.{};
    const out = try a.alloc(cfg.LayerKind, layers);
    if (sw_pattern > 0) {
        // Gemma 3 pattern: every sw_pattern-th layer is global full_attention; others sliding.
        for (0..layers) |i| out[i] = if ((i + 1) % sw_pattern == 0) .full_attention else .sliding_attention;
    } else if (std.mem.eql(u8, mtype, "gemma2")) {
        // Gemma 2 alternates sliding (even) and global (odd).
        for (0..layers) |i| out[i] = if (i % 2 == 0) .sliding_attention else .full_attention;
    } else if (max_window_layers > 0 and max_window_layers < layers) {
        // Qwen2 sliding window: first max_window_layers are full, remaining are sliding.
        for (0..layers) |i| out[i] = if (i < max_window_layers) .full_attention else .sliding_attention;
    } else {
        for (0..layers) |i| out[i] = .sliding_attention;
    }
    return out;
}

pub fn parseNoRopeLayers(a: Allocator, tc: std.json.ObjectMap, layers: u32, why: *[]const u8) !?[]const bool {
    if (tc.get("no_rope_layers")) |nr| {
        if (nr != .null) {
            if (nr != .array) return cfg.refuse([]const bool, a, "no_rope_layers", "an array", why);
            const items = nr.array.items;
            if (items.len == 0) return &.{};
            const out = try a.alloc(bool, layers);
            @memset(out, false);
            var is_mask = items.len == layers;
            if (is_mask) {
                for (items) |it| {
                    if (it == .bool) continue;
                    if (it == .integer and (it.integer == 0 or it.integer == 1)) continue;
                    is_mask = false;
                    break;
                }
            }
            if (is_mask) {
                // SmolLM3 convention: 1/true = use RoPE, 0/false = NoPE (no RoPE).
                for (items, 0..) |it, i| {
                    out[i] = switch (it) {
                        .bool => |b| !b,
                        .integer => |n| n == 0,
                        else => false,
                    };
                }
            } else {
                // Index list convention: each integer is a layer index that omits RoPE.
                for (items) |it| {
                    if (it != .integer or it.integer < 0 or it.integer >= layers) return cfg.refuse([]const bool, a, "no_rope_layers", "valid layer indices", why);
                    out[@intCast(it.integer)] = true;
                }
            }
            return out;
        }
    }
    if (tc.get("no_rope_layer_indices")) |nr| {
        if (nr != .null) {
            if (nr != .array) return cfg.refuse([]const bool, a, "no_rope_layer_indices", "an array", why);
            const out = try a.alloc(bool, layers);
            @memset(out, false);
            for (nr.array.items) |it| {
                if (it != .integer or it.integer < 0 or it.integer >= layers) return cfg.refuse([]const bool, a, "no_rope_layer_indices", "valid layer indices", why);
                out[@intCast(it.integer)] = true;
            }
            return out;
        }
    }
    if (tc.get("no_rope_layer_interval")) |iv| {
        if (iv != .null and iv == .integer and iv.integer > 0) {
            const interval: usize = @intCast(iv.integer);
            const out = try a.alloc(bool, layers);
            for (0..layers) |i| out[i] = ((i + 1) % interval == 0);
            return out;
        }
    }
    return &.{};
}

pub fn parseLinearAttn(a: Allocator, tc: std.json.ObjectMap, why: *[]const u8) !?cfg.LinearAttn {
    const conv_k: u32 = if (tc.get("linear_conv_kernel_dim")) |v| (if (v != .null) try cfg.need(a, tc, "linear_conv_kernel_dim", why) orelse return null else 4) else 4;
    if (conv_k < 2 or conv_k > 8) return cfg.refuse(cfg.LinearAttn, a, "linear_conv_kernel_dim", "2 to 8", why);
    const kh = try cfg.need(a, tc, "linear_num_key_heads", why) orelse return null;
    const vh = try cfg.need(a, tc, "linear_num_value_heads", why) orelse return null;
    const kd = try cfg.need(a, tc, "linear_key_head_dim", why) orelse return null;
    const vd = try cfg.need(a, tc, "linear_value_head_dim", why) orelse return null;
    if (vh % kh != 0 or kd % 32 != 0 or kd > cfg.max_head_dim or vd % 32 != 0 or vd > cfg.max_head_dim) {
        why.* = try std.fmt.allocPrint(a, "Day-0 GatedDeltaNet requires val_heads % key_heads == 0 and key/val head dims multiples of 32 up to {d}", .{cfg.max_head_dim});
        return null;
    }
    return .{ .conv_kernel = conv_k, .key_heads = kh, .val_heads = vh, .key_dim = kd, .val_dim = vd };
}

/// Non-text or precomputed-buffer tensors that Day-0 safely skips during loading.
pub fn isIgnoredTensor(name: []const u8) bool {
    const skip_prefixes = [_][]const u8{
        "vision_tower.",
        "model.vision_tower.",
        "visual.",
        "model.visual.",
        "vision_model.",
        "model.vision_model.",
        "audio_tower.",
        "model.audio_tower.",
        "multi_modal_projector.",
        "model.multi_modal_projector.",
        "mm_projector.",
        "model.mm_projector.",
        "mtp.",
    };
    for (skip_prefixes) |p| if (std.mem.startsWith(u8, name, p)) return true;
    const skip_suffixes = [_][]const u8{
        ".rotary_emb.inv_freq",
        ".rotary_emb.cos_cached",
        ".rotary_emb.sin_cached",
    };
    for (skip_suffixes) |s| if (std.mem.endsWith(u8, name, s)) return true;
    return false;
}

/// Strips model-wrapper prefixes so loader and admission share one canonical tensor namespace.
pub fn canonicalName(name: []const u8) []const u8 {
    const prefixes = [_][]const u8{
        "language_model.model.",
        "model.language_model.",
        "language_model.",
        "model.",
        "backbone.",
    };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, name, p)) return name[p.len..];
    }
    return name;
}

/// A tensor's dims as safetensors lists them (HF linear weights are [out, in]; stacked experts lead with E).
pub const Shape = struct {
    dims: [3]usize,
    rank: u8,
    fn of(d: []const usize) Shape {
        var out: Shape = .{ .dims = .{ 0, 0, 0 }, .rank = @intCast(d.len) };
        for (d, 0..) |x, k| out.dims[k] = x;
        return out;
    }
    pub fn slice(s: *const Shape) []const usize {
        return s.dims[0..s.rank];
    }
};

fn matchLinear(c: cfg.Config, out: usize, in: usize, stack: usize, part: []const u8, d: cfg.Dtype, shape: []const usize) bool {
    const want_rank: usize = if (stack > 0) 3 else 2;
    if (shape.len != want_rank) return false;
    const base: usize = if (stack > 0) 1 else 0;
    if (stack > 0 and shape[0] != stack) return false;
    const cols = shape[base + 1];

    if (c.quant) |q| if (q.is_fp8_block and std.mem.eql(u8, part, "weight_scale_inv") and cfg.isFloat(d)) {
        const br: usize = @max(@as(usize, 1), q.block_rows);
        const bc: usize = @max(@as(usize, 1), q.group);
        return shape[base] == (out + br - 1) / br and cols == (in + bc - 1) / bc;
    };
    if (shape[base] != out) return false;

    if (std.mem.eql(u8, part, "weight") and cfg.isFloat(d)) {
        return cols == in;
    }
    const q = c.quant orelse return false;
    if (q.is_fp8_block) {
        return std.mem.eql(u8, part, "weight") and d == .f8_e4m3 and cols == in;
    }
    if (std.mem.eql(u8, part, "weight") and d == .u32) {
        if (q.has_overrides) {
            for ([_]usize{ 2, 3, 4, 6, 8 }) |bits| {
                if ((in * bits) % 32 == 0 and cols == (in * bits) / 32) return true;
            }
            return false;
        }
        return (in * q.bits) % 32 == 0 and cols == (in * q.bits) / 32;
    }
    if ((std.mem.eql(u8, part, "scales") or std.mem.eql(u8, part, "biases")) and cfg.isFloat(d)) {
        if (q.has_overrides) {
            for ([_]usize{ 32, 64, 128 }) |grp| {
                if (in % grp == 0 and cols == in / grp) return true;
            }
            return false;
        }
        return in % q.group == 0 and cols == in / q.group;
    }
    return false;
}

fn matchVec(d: cfg.Dtype, shape: []const usize, len: usize) bool {
    return cfg.isFloat(d) and shape.len == 1 and shape[0] == len;
}

fn eat(name: []const u8, prefix: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, name, prefix)) name[prefix.len..] else null;
}

/// "N.<rest>" with N a canonical index below `limit`: N and the rest.
fn index(name: []const u8, limit: usize) ?struct { usize, []const u8 } {
    const dot = std.mem.indexOfScalar(u8, name, '.') orelse return null;
    if (dot == 0 or (dot > 1 and name[0] == '0')) return null;
    const i = std.fmt.parseInt(usize, name[0..dot], 10) catch return null;
    return if (i < limit) .{ i, name[dot + 1 ..] } else null;
}

/// "<base>.<part>": the base and its part (weight, scales or biases).
fn split(name: []const u8) ?struct { []const u8, []const u8 } {
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return null;
    return .{ name[0..dot], name[dot + 1 ..] };
}

/// Null when `name` is a tensor Day-0 reads or safely ignores with valid dtype/shape; else refusal.
pub fn tensor(a: Allocator, c: cfg.Config, raw_name: []const u8, d: cfg.Dtype, shape: []const usize) !?[]const u8 {
    if (isIgnoredTensor(raw_name)) return null;
    const name = canonicalName(raw_name);
    if (matchesTensor(c, name, d, shape)) return null;
    if (d == .other) {
        return try std.fmt.allocPrint(a, "Day-0 does not read {s} as unsupported dtype", .{raw_name});
    }
    return try std.fmt.allocPrint(a, "Day-0 does not implement tensor {s} ({t} {any})", .{ raw_name, d, shape });
}

fn matchesTensor(c: cfg.Config, name: []const u8, d: cfg.Dtype, shape: []const usize) bool {
    const h: usize = c.hidden;
    const q: usize = @as(usize, c.heads) * c.head_dim;
    const kv: usize = @as(usize, c.kv_heads) * c.head_dim;
    const ff: usize = c.intermediate;

    if (std.mem.eql(u8, name, "norm.weight") or std.mem.eql(u8, name, "norm.bias")) return matchVec(d, shape, h);
    const top = split(name) orelse return false;
    if (std.mem.eql(u8, top[0], "embed_tokens")) return matchLinear(c, c.vocab, h, 0, top[1], d, shape);
    // Allow lm_head.* even when tie_word_embeddings == true (some checkpoints ship both).
    if (std.mem.eql(u8, top[0], "lm_head")) return matchLinear(c, c.vocab, h, 0, top[1], d, shape);

    const layer = index(eat(name, "layers.") orelse return false, c.layers) orelse return false;
    const li = layer[0];
    const rest = layer[1];

    // Layer norms (pre, post-attn, sandwich pre/post-ffn, and optional LayerNorm biases).
    const norm_names = [_][]const u8{
        "input_layernorm.weight",
        "input_layernorm.bias",
        "post_attention_layernorm.weight",
        "post_attention_layernorm.bias",
        "pre_feedforward_layernorm.weight",
        "pre_feedforward_layernorm.bias",
        "post_feedforward_layernorm.weight",
        "post_feedforward_layernorm.bias",
    };
    for (norm_names) |nn| if (std.mem.eql(u8, rest, nn)) return matchVec(d, shape, h);

    const lin = split(rest) orelse return false;

    // Mixer: GatedDeltaNet, MLA/DSA, Mamba-2/SSM, or standard/sliding GQA attention.
    if (c.layerKind(li) == .linear_attention) {
        const la = c.linear_attn orelse return false;
        const dk_tot: usize = @as(usize, la.key_heads) * la.key_dim;
        const dv_tot: usize = @as(usize, la.val_heads) * la.val_dim;
        const qkv_dim: usize = 2 * dk_tot + dv_tot;
        if (std.mem.eql(u8, rest, "linear_attn.A_log") or std.mem.eql(u8, rest, "linear_attn.dt_bias")) {
            return matchVec(d, shape, la.val_heads);
        }
        if (std.mem.eql(u8, rest, "linear_attn.norm.weight")) return matchVec(d, shape, la.val_dim);
        if (std.mem.eql(u8, rest, "linear_attn.conv1d.bias")) return matchVec(d, shape, qkv_dim);
        if (std.mem.eql(u8, rest, "linear_attn.conv1d.weight")) {
            if (!cfg.isFloat(d)) return false;
            if (shape.len == 3 and shape[0] == qkv_dim and ((shape[1] == 1 and shape[2] == la.conv_kernel) or (shape[1] == la.conv_kernel and shape[2] == 1))) return true;
            if (shape.len == 2 and shape[0] == qkv_dim and shape[1] == la.conv_kernel) return true;
            return false;
        }
        const la_lins = [_]struct { []const u8, usize, usize }{
            .{ "linear_attn.in_proj_qkv", qkv_dim, h },
            .{ "linear_attn.in_proj_z", dv_tot, h },
            .{ "linear_attn.in_proj_a", la.val_heads, h },
            .{ "linear_attn.in_proj_b", la.val_heads, h },
            .{ "linear_attn.in_proj_ba", 2 * la.val_heads, h },
            .{ "linear_attn.out_proj", h, dv_tot },
        };
        for (la_lins) |t| if (std.mem.eql(u8, lin[0], t[0])) return matchLinear(c, t[1], t[2], 0, lin[1], d, shape);
    } else if (c.layerKind(li) == .mla_attention) {
        if (af.matchesMla(c, rest, lin[0], lin[1], d, shape, matchLinear, matchVec)) return true;
    } else if (c.layerKind(li) == .mamba_ssm) {
        if (af.matchesSsm(c, rest, lin[0], lin[1], d, shape, matchLinear, matchVec)) return true;
    } else {
        // Self-attention biases & QK-norms (head_dim or full q_dim/kv_dim).
        if (std.mem.eql(u8, rest, "self_attn.q_proj.bias")) return matchVec(d, shape, q) or matchVec(d, shape, 2 * q);
        if (std.mem.eql(u8, rest, "self_attn.k_proj.bias") or std.mem.eql(u8, rest, "self_attn.v_proj.bias")) return matchVec(d, shape, kv);
        if (std.mem.eql(u8, rest, "self_attn.o_proj.bias")) return matchVec(d, shape, h);
        if (std.mem.eql(u8, rest, "self_attn.qkv_proj.bias")) return matchVec(d, shape, q + 2 * kv) or matchVec(d, shape, 2 * q + 2 * kv);
        if (std.mem.eql(u8, rest, "self_attn.q_norm.weight") or std.mem.eql(u8, rest, "self_attn.q_layernorm.weight")) {
            return matchVec(d, shape, c.head_dim) or matchVec(d, shape, q);
        }
        if (std.mem.eql(u8, rest, "self_attn.k_norm.weight") or std.mem.eql(u8, rest, "self_attn.k_layernorm.weight")) {
            return matchVec(d, shape, c.head_dim) or matchVec(d, shape, kv);
        }
        // Self-attention linears (including 2*q output-gated q_proj and fused qkv_proj).
        if (std.mem.eql(u8, lin[0], "self_attn.q_proj")) {
            return matchLinear(c, q, h, 0, lin[1], d, shape) or matchLinear(c, 2 * q, h, 0, lin[1], d, shape);
        }
        if (std.mem.eql(u8, lin[0], "self_attn.qkv_proj")) {
            return matchLinear(c, q + 2 * kv, h, 0, lin[1], d, shape) or matchLinear(c, 2 * q + 2 * kv, h, 0, lin[1], d, shape);
        }
        const attn = [_]struct { []const u8, usize, usize }{
            .{ "self_attn.k_proj", kv, h },
            .{ "self_attn.v_proj", kv, h },
            .{ "self_attn.o_proj", h, q },
        };
        for (attn) |t| if (std.mem.eql(u8, lin[0], t[0])) return matchLinear(c, t[1], t[2], 0, lin[1], d, shape);
    }

    // FFN: MoE layer vs Dense layer.
    if (!c.isMoeLayer(li)) {
        if (std.mem.eql(u8, rest, "mlp.gate_proj.bias") or std.mem.eql(u8, rest, "mlp.up_proj.bias")) return matchVec(d, shape, ff);
        if (std.mem.eql(u8, rest, "mlp.down_proj.bias")) return matchVec(d, shape, h);
        if (std.mem.eql(u8, rest, "mlp.gate_up_proj.bias")) return matchVec(d, shape, 2 * ff);
        const mlp = [_]struct { []const u8, usize, usize }{
            .{ "mlp.gate_proj", ff, h },
            .{ "mlp.up_proj", ff, h },
            .{ "mlp.down_proj", h, ff },
            .{ "mlp.gate_up_proj", 2 * ff, h },
        };
        for (mlp) |t| if (std.mem.eql(u8, lin[0], t[0])) return matchLinear(c, t[1], t[2], 0, lin[1], d, shape);
        return false;
    }

    const m = c.moe.?;
    const e: usize = m.experts;
    const w: usize = m.width;
    if (std.mem.eql(u8, rest, "mlp.gate.bias") or std.mem.eql(u8, rest, "block_sparse_moe.gate.bias") or std.mem.eql(u8, rest, "mlp.gate.e_score_correction_bias")) return matchVec(d, shape, e);
    if (std.mem.eql(u8, lin[0], "mlp.gate") or std.mem.eql(u8, lin[0], "block_sparse_moe.gate")) return matchLinear(c, e, h, 0, lin[1], d, shape);

    const stacked = [_]struct { []const u8, usize, usize }{
        .{ "mlp.switch_mlp.gate_proj", w, h },
        .{ "mlp.switch_mlp.up_proj", w, h },
        .{ "mlp.switch_mlp.down_proj", h, w },
    };
    for (stacked) |t| if (std.mem.eql(u8, lin[0], t[0])) return matchLinear(c, t[1], t[2], e, lin[1], d, shape);

    const banks = [_]struct { []const u8, [3][]const u8 }{
        .{ "mlp.experts.", .{ "gate_proj", "up_proj", "down_proj" } },
        .{ "block_sparse_moe.experts.", .{ "w1", "w3", "w2" } },
    };
    for (banks) |b| if (eat(lin[0], b[0])) |tail| {
        const x = index(tail, e) orelse return false;
        for (b[1], [_][2]usize{ .{ w, h }, .{ w, h }, .{ h, w } }) |nm, dims| {
            if (std.mem.eql(u8, x[1], nm)) return matchLinear(c, dims[0], dims[1], 0, lin[1], d, shape);
        }
    };

    if (m.shared_width > 0) {
        const sw: usize = m.shared_width;
        if (std.mem.eql(u8, rest, "mlp.shared_expert_gate.weight")) {
            return cfg.isFloat(d) and ((shape.len == 2 and shape[0] == 1 and shape[1] == h) or (shape.len == 1 and shape[0] == h));
        }
        const shared_prefixes = [_][]const u8{ "mlp.shared_expert.", "mlp.shared_experts." };
        for (shared_prefixes) |sp| {
            if (eat(lin[0], sp)) |proj| {
                const dims = [_]struct { []const u8, usize, usize }{
                    .{ "gate_proj", sw, h },
                    .{ "up_proj", sw, h },
                    .{ "down_proj", h, sw },
                };
                for (dims) |dm| if (std.mem.eql(u8, proj, dm[0])) return matchLinear(c, dm[1], dm[2], 0, lin[1], d, shape);
            }
        }
    }

    return false;
}

/// A layer's q, k and v biases come all together or not at all.
pub fn biases(q: bool, k: bool, v: bool) bool {
    return q == k and k == v;
}
