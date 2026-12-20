//! Day-0 CUDA tensor namespace canonicalization and fail-closed shape/dtype validation.
const std = @import("std");
const admit = @import("day0_cuda_admit.zig");
const frontier = @import("day0_cuda_frontier.zig");
const Allocator = std.mem.Allocator;

/// Non-text or precomputed-buffer tensors that Day-0 CUDA safely skips during loading.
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
    for (prefixes) |p| if (std.mem.startsWith(u8, name, p)) return name[p.len..];
    return name;
}

/// Null when `raw_name` is admitted (or ignored) with its config's dtype and shape; else refusal text.
pub fn tensor(a: Allocator, c: admit.Config, raw_name: []const u8, d: admit.Dtype, shape: []const usize) !?[]const u8 {
    if (isIgnoredTensor(raw_name)) return null;
    const name = canonicalName(raw_name);
    if (matchesTensor(c, name, d, shape)) return null;
    if (d == .other) {
        return try std.fmt.allocPrint(a, "Day-0 CUDA does not read {s} as unsupported dtype", .{raw_name});
    }
    return try std.fmt.allocPrint(a, "Day-0 CUDA does not implement tensor {s} ({s} {any})", .{ raw_name, @tagName(d), shape });
}

/// A layer's q, k and v biases arrive all together or not at all.
pub fn biases(q: bool, k: bool, v: bool) bool {
    return q == k and k == v;
}

fn matchLinear(c: admit.Config, out: usize, in: usize, stack: usize, part: []const u8, d: admit.Dtype, shape: []const usize) bool {
    const want_rank: usize = if (stack > 0) 3 else 2;
    if (shape.len != want_rank) return false;
    const base: usize = if (stack > 0) 1 else 0;
    if (stack > 0 and shape[0] != stack) return false;
    const cols = shape[base + 1];

    if (c.quant) |q| if (q.is_fp8_block and std.mem.eql(u8, part, "weight_scale_inv") and admit.isFloat(d)) {
        const br: usize = @max(@as(usize, 1), q.block_rows);
        const bc: usize = @max(@as(usize, 1), q.group);
        return shape[base] == (out + br - 1) / br and cols == (in + bc - 1) / bc;
    };
    if (shape[base] != out) return false;

    if (std.mem.eql(u8, part, "weight") and admit.isFloat(d)) return cols == in;
    const q = c.quant orelse return false;
    if (q.is_fp8_block) return std.mem.eql(u8, part, "weight") and d == .f8_e4m3 and cols == in;
    if (std.mem.eql(u8, part, "weight") and d == .u32) {
        if (q.has_overrides) {
            for ([_]usize{ 2, 3, 4, 6, 8 }) |bits| {
                if ((in * bits) % 32 == 0 and cols == (in * bits) / 32) return true;
            }
            return false;
        }
        return (in * q.bits) % 32 == 0 and cols == (in * q.bits) / 32;
    }
    if ((std.mem.eql(u8, part, "scales") or std.mem.eql(u8, part, "biases")) and admit.isFloat(d)) {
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

fn matchVec(d: admit.Dtype, shape: []const usize, len: usize) bool {
    return admit.isFloat(d) and shape.len == 1 and shape[0] == len;
}

fn eat(name: []const u8, prefix: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, name, prefix)) name[prefix.len..] else null;
}

fn index(name: []const u8, limit: usize) ?struct { usize, []const u8 } {
    const dot = std.mem.indexOfScalar(u8, name, '.') orelse return null;
    if (dot == 0 or (dot > 1 and name[0] == '0')) return null;
    const i = std.fmt.parseInt(usize, name[0..dot], 10) catch return null;
    return if (i < limit) .{ i, name[dot + 1 ..] } else null;
}

fn split(name: []const u8) ?struct { []const u8, []const u8 } {
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return null;
    return .{ name[0..dot], name[dot + 1 ..] };
}

fn matchesTensor(c: admit.Config, name: []const u8, d: admit.Dtype, shape: []const usize) bool {
    const h: usize = c.hidden;
    const q: usize = @as(usize, c.heads) * c.head_dim;
    const kv: usize = @as(usize, c.kv_heads) * c.head_dim;
    const ff: usize = c.intermediate;

    if (std.mem.eql(u8, name, "norm.weight") or std.mem.eql(u8, name, "norm.bias")) return matchVec(d, shape, h);
    const top = split(name) orelse return false;
    if (std.mem.eql(u8, top[0], "embed_tokens")) return matchLinear(c, c.vocab, h, 0, top[1], d, shape);
    if (std.mem.eql(u8, top[0], "lm_head")) return matchLinear(c, c.vocab, h, 0, top[1], d, shape);

    const layer = index(eat(name, "layers.") orelse return false, c.layers) orelse return false;
    const li = layer[0];
    const rest = layer[1];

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
    if (c.layerKind(li) == .linear_attention) {
        if (matchesLinearAttn(c, rest, lin[0], lin[1], d, shape)) return true;
    } else if (c.layerKind(li) == .mla_attention) {
        if (frontier.matchesMla(c, rest, lin[0], lin[1], d, shape, matchLinear, matchVec)) return true;
    } else if (c.layerKind(li) == .mamba_ssm) {
        if (frontier.matchesSsm(c, rest, lin[0], lin[1], d, shape, matchLinear, matchVec, admit.isFloat)) return true;
    } else {
        if (matchesSelfAttn(c, q, kv, rest, lin[0], lin[1], d, shape)) return true;
    }

    if (!c.isMoeLayer(li)) return matchesDenseMlp(c, ff, rest, lin[0], lin[1], d, shape);
    return matchesMoe(c, rest, lin[0], lin[1], d, shape);
}

fn matchesLinearAttn(c: admit.Config, rest: []const u8, base: []const u8, part: []const u8, d: admit.Dtype, shape: []const usize) bool {
    const h: usize = c.hidden;
    const la = c.linear_attn orelse return false;
    const dk_tot: usize = @as(usize, la.key_heads) * la.key_dim;
    const dv_tot: usize = @as(usize, la.val_heads) * la.val_dim;
    const qkv_dim: usize = 2 * dk_tot + dv_tot;
    if (std.mem.eql(u8, rest, "linear_attn.A_log") or std.mem.eql(u8, rest, "linear_attn.dt_bias")) return matchVec(d, shape, la.val_heads);
    if (std.mem.eql(u8, rest, "linear_attn.norm.weight")) return matchVec(d, shape, la.val_dim);
    if (std.mem.eql(u8, rest, "linear_attn.conv1d.bias")) return matchVec(d, shape, qkv_dim);
    if (std.mem.eql(u8, rest, "linear_attn.conv1d.weight")) {
        if (!admit.isFloat(d)) return false;
        if (shape.len == 3 and shape[0] == qkv_dim and ((shape[1] == 1 and shape[2] == la.conv_kernel) or (shape[1] == la.conv_kernel and shape[2] == 1))) return true;
        return shape.len == 2 and shape[0] == qkv_dim and shape[1] == la.conv_kernel;
    }
    const la_lins = [_]struct { []const u8, usize, usize }{
        .{ "linear_attn.in_proj_qkv", qkv_dim, h },
        .{ "linear_attn.in_proj_z", dv_tot, h },
        .{ "linear_attn.in_proj_a", la.val_heads, h },
        .{ "linear_attn.in_proj_b", la.val_heads, h },
        .{ "linear_attn.in_proj_ba", 2 * la.val_heads, h },
        .{ "linear_attn.out_proj", h, dv_tot },
    };
    for (la_lins) |t| if (std.mem.eql(u8, base, t[0])) return matchLinear(c, t[1], t[2], 0, part, d, shape);
    return false;
}

fn matchesSelfAttn(c: admit.Config, q: usize, kv: usize, rest: []const u8, base: []const u8, part: []const u8, d: admit.Dtype, shape: []const usize) bool {
    const h: usize = c.hidden;
    if (std.mem.eql(u8, rest, "self_attn.q_proj.bias")) return matchVec(d, shape, q) or matchVec(d, shape, 2 * q);
    if (std.mem.eql(u8, rest, "self_attn.k_proj.bias") or std.mem.eql(u8, rest, "self_attn.v_proj.bias")) return matchVec(d, shape, kv);
    if (std.mem.eql(u8, rest, "self_attn.o_proj.bias")) return matchVec(d, shape, h);
    if (std.mem.eql(u8, rest, "self_attn.gate_proj.bias")) return matchVec(d, shape, q) or matchVec(d, shape, c.heads);
    if (std.mem.eql(u8, rest, "self_attn.qkv_proj.bias")) return matchVec(d, shape, q + 2 * kv) or matchVec(d, shape, 2 * q + 2 * kv);
    if (std.mem.eql(u8, rest, "self_attn.q_norm.weight") or std.mem.eql(u8, rest, "self_attn.q_layernorm.weight")) {
        return matchVec(d, shape, c.head_dim) or matchVec(d, shape, q);
    }
    if (std.mem.eql(u8, rest, "self_attn.k_norm.weight") or std.mem.eql(u8, rest, "self_attn.k_layernorm.weight")) {
        return matchVec(d, shape, c.head_dim) or matchVec(d, shape, kv);
    }
    if (std.mem.eql(u8, base, "self_attn.q_proj")) {
        return matchLinear(c, q, h, 0, part, d, shape) or matchLinear(c, 2 * q, h, 0, part, d, shape);
    }
    if (std.mem.eql(u8, base, "self_attn.qkv_proj")) {
        return matchLinear(c, q + 2 * kv, h, 0, part, d, shape) or matchLinear(c, 2 * q + 2 * kv, h, 0, part, d, shape);
    }
    if (std.mem.eql(u8, base, "self_attn.gate_proj")) {
        return matchLinear(c, q, h, 0, part, d, shape) or matchLinear(c, c.heads, h, 0, part, d, shape);
    }
    const attn = [_]struct { []const u8, usize, usize }{
        .{ "self_attn.k_proj", kv, h },
        .{ "self_attn.v_proj", kv, h },
        .{ "self_attn.o_proj", h, q },
    };
    for (attn) |t| if (std.mem.eql(u8, base, t[0])) return matchLinear(c, t[1], t[2], 0, part, d, shape);
    return false;
}

fn matchesDenseMlp(c: admit.Config, ff: usize, rest: []const u8, base: []const u8, part: []const u8, d: admit.Dtype, shape: []const usize) bool {
    const h: usize = c.hidden;
    if (std.mem.eql(u8, rest, "mlp.gate_proj.bias") or std.mem.eql(u8, rest, "mlp.up_proj.bias")) return matchVec(d, shape, ff);
    if (std.mem.eql(u8, rest, "mlp.down_proj.bias")) return matchVec(d, shape, h);
    if (std.mem.eql(u8, rest, "mlp.gate_up_proj.bias")) return matchVec(d, shape, 2 * ff);
    const mlp = [_]struct { []const u8, usize, usize }{
        .{ "mlp.gate_proj", ff, h },
        .{ "mlp.up_proj", ff, h },
        .{ "mlp.down_proj", h, ff },
        .{ "mlp.gate_up_proj", 2 * ff, h },
    };
    for (mlp) |t| if (std.mem.eql(u8, base, t[0])) return matchLinear(c, t[1], t[2], 0, part, d, shape);
    return false;
}

fn matchesMoe(c: admit.Config, rest: []const u8, base: []const u8, part: []const u8, d: admit.Dtype, shape: []const usize) bool {
    const h: usize = c.hidden;
    const m = c.moe orelse return false;
    const e: usize = m.experts;
    const w: usize = m.width;
    if (std.mem.eql(u8, rest, "mlp.gate.bias") or std.mem.eql(u8, rest, "block_sparse_moe.gate.bias") or std.mem.eql(u8, rest, "mlp.gate.e_score_correction_bias")) return matchVec(d, shape, e);
    if (std.mem.eql(u8, base, "mlp.gate") or std.mem.eql(u8, base, "block_sparse_moe.gate")) return matchLinear(c, e, h, 0, part, d, shape);

    const stacked = [_]struct { []const u8, usize, usize }{
        .{ "mlp.switch_mlp.gate_proj", w, h },
        .{ "mlp.switch_mlp.up_proj", w, h },
        .{ "mlp.switch_mlp.down_proj", h, w },
    };
    for (stacked) |t| if (std.mem.eql(u8, base, t[0])) return matchLinear(c, t[1], t[2], e, part, d, shape);

    const banks = [_]struct { []const u8, [3][]const u8 }{
        .{ "mlp.experts.", .{ "gate_proj", "up_proj", "down_proj" } },
        .{ "block_sparse_moe.experts.", .{ "w1", "w3", "w2" } },
    };
    for (banks) |b| if (eat(base, b[0])) |tail| {
        const x = index(tail, e) orelse return false;
        for (b[1], [_][2]usize{ .{ w, h }, .{ w, h }, .{ h, w } }) |nm, dims| {
            if (std.mem.eql(u8, x[1], nm)) return matchLinear(c, dims[0], dims[1], 0, part, d, shape);
        }
    };

    if (m.shared_width > 0) {
        const sw: usize = m.shared_width;
        if (std.mem.eql(u8, rest, "mlp.shared_expert_gate.weight")) {
            return admit.isFloat(d) and ((shape.len == 2 and shape[0] == 1 and shape[1] == h) or (shape.len == 1 and shape[0] == h));
        }
        const shared_prefixes = [_][]const u8{ "mlp.shared_expert.", "mlp.shared_experts." };
        for (shared_prefixes) |sp| if (eat(base, sp)) |proj| {
            const dims = [_]struct { []const u8, usize, usize }{
                .{ "gate_proj", sw, h },
                .{ "up_proj", sw, h },
                .{ "down_proj", h, sw },
            };
            for (dims) |dm| if (std.mem.eql(u8, proj, dm[0])) return matchLinear(c, dm[1], dm[2], 0, part, d, shape);
        };
    }
    return false;
}
