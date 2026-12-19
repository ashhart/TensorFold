const std = @import("std");
const mgc = @import("muse_glimmer_config.zig");

pub const Error = mgc.Error || error{
    UnexpectedTensor,
    MissingTensor,
    DuplicateTensor,
    ShapeMismatch,
    InvalidTokenId,
    EmptySequence,
    SequenceTooLong,
};

pub const TensorSpec = struct {
    name: []const u8,
    shape: []const usize,
};

pub const ManifestReport = struct {
    matched_text: usize,
    skipped_vision: usize,
    prefix: []const u8,
};

const vision_prefixes = [_][]const u8{
    "model.vision_tower.",
    "model.multi_modal_projector.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "vision_tower.",
    "multi_modal_projector.",
    "vision_adapter.",
    "vision_projection.",
};

pub fn isVisionTensor(name: []const u8) bool {
    for (vision_prefixes) |vp| {
        if (std.mem.startsWith(u8, name, vp)) return true;
    }
    return false;
}

pub fn expectedTextTensorCount(cfg: *const mgc.MuseGlimmerConfig) usize {
    const base: usize = if (cfg.tie_word_embeddings) 2 else 3;
    return base + @as(usize, cfg.num_hidden_layers) * 12;
}

const ShapeExpect = struct {
    rank: u8,
    d0: usize,
    d1: usize,
};

fn addExpected(
    gpa: std.mem.Allocator,
    map: *std.StringHashMapUnmanaged(ShapeExpect),
    keys: *std.ArrayListUnmanaged([]u8),
    name: []u8,
    expect: ShapeExpect,
) !void {
    errdefer gpa.free(name);
    try keys.append(gpa, name);
    errdefer _ = keys.pop();
    try map.put(gpa, name, expect);
}

fn dupeFmt(gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) ![]u8 {
    var stack_buf: [256]u8 = undefined;
    const text = std.fmt.bufPrint(&stack_buf, fmt, args) catch return error.UnexpectedTensor;
    return gpa.dupe(u8, text);
}

// Fail-closed manifest validator: explicit vision-prefix skip only; unknown/duplicate/missing tensors fail.
pub fn validateManifest(
    gpa: std.mem.Allocator,
    cfg: *const mgc.MuseGlimmerConfig,
    tensors: []const TensorSpec,
) !ManifestReport {
    const h: usize = cfg.hidden_size;
    const inter: usize = cfg.intermediate_size;
    const q_dim: usize = @as(usize, cfg.num_attention_heads) * @as(usize, cfg.head_dim);
    const kv_dim: usize = @as(usize, cfg.num_key_value_heads) * @as(usize, cfg.head_dim);
    const vocab: usize = cfg.vocab_size;
    const prefix = cfg.tensorPrefix();
    const total_expected = expectedTextTensorCount(cfg);

    var expected: std.StringHashMapUnmanaged(ShapeExpect) = .empty;
    var owned_keys: std.ArrayListUnmanaged([]u8) = .empty;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        seen.deinit(gpa);
        expected.deinit(gpa);
        for (owned_keys.items) |k| gpa.free(k);
        owned_keys.deinit(gpa);
    }
    try expected.ensureTotalCapacity(gpa, @intCast(total_expected));
    try owned_keys.ensureTotalCapacity(gpa, total_expected);
    try seen.ensureTotalCapacity(gpa, @intCast(total_expected));

    try addExpected(gpa, &expected, &owned_keys, try dupeFmt(gpa, "{s}embed_tokens.weight", .{prefix}), .{ .rank = 2, .d0 = vocab, .d1 = h });
    try addExpected(gpa, &expected, &owned_keys, try dupeFmt(gpa, "{s}norm.weight", .{prefix}), .{ .rank = 1, .d0 = h, .d1 = 0 });
    if (!cfg.tie_word_embeddings) {
        try addExpected(gpa, &expected, &owned_keys, try gpa.dupe(u8, "lm_head.weight"), .{ .rank = 2, .d0 = vocab, .d1 = h });
    }

    for (0..cfg.num_hidden_layers) |i| {
        const norms = [_][]const u8{
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        };
        for (norms) |n| {
            try addExpected(gpa, &expected, &owned_keys, try dupeFmt(gpa, "{s}layers.{d}.{s}", .{ prefix, i, n }), .{ .rank = 1, .d0 = h, .d1 = 0 });
        }
        const projs = [_]struct { suf: []const u8, r: usize, c: usize }{
            .{ .suf = "self_attn.q_proj.weight", .r = q_dim, .c = h },
            .{ .suf = "self_attn.k_proj.weight", .r = kv_dim, .c = h },
            .{ .suf = "self_attn.v_proj.weight", .r = kv_dim, .c = h },
            .{ .suf = "self_attn.gate_proj.weight", .r = q_dim, .c = h },
            .{ .suf = "self_attn.o_proj.weight", .r = h, .c = q_dim },
            .{ .suf = "mlp.gate_proj.weight", .r = inter, .c = h },
            .{ .suf = "mlp.up_proj.weight", .r = inter, .c = h },
            .{ .suf = "mlp.down_proj.weight", .r = h, .c = inter },
        };
        for (projs) |p| {
            try addExpected(gpa, &expected, &owned_keys, try dupeFmt(gpa, "{s}layers.{d}.{s}", .{ prefix, i, p.suf }), .{ .rank = 2, .d0 = p.r, .d1 = p.c });
        }
    }

    var matched: usize = 0;
    var skipped_vis: usize = 0;
    for (tensors) |ts| {
        if (isVisionTensor(ts.name)) {
            if (!cfg.is_multimodal) return error.UnexpectedTensor;
            skipped_vis += 1;
            continue;
        }
        const exp = expected.get(ts.name) orelse return error.UnexpectedTensor;
        if (seen.contains(ts.name)) return error.DuplicateTensor;
        if (exp.rank == 1) {
            if (ts.shape.len != 1 or ts.shape[0] != exp.d0) return error.ShapeMismatch;
        } else {
            if (ts.shape.len != 2 or ts.shape[0] != exp.d0 or ts.shape[1] != exp.d1) {
                return error.ShapeMismatch;
            }
        }
        try seen.put(gpa, ts.name, {});
        matched += 1;
    }

    if (matched != expected.count()) return error.MissingTensor;
    return .{ .matched_text = matched, .skipped_vision = skipped_vis, .prefix = prefix };
}

pub const LayerWeights = struct {
    input_layernorm: []const f32,
    post_attention_layernorm: []const f32,
    pre_feedforward_layernorm: []const f32,
    post_feedforward_layernorm: []const f32,
    q_proj: []const f32,
    k_proj: []const f32,
    v_proj: []const f32,
    gate_proj: []const f32,
    o_proj: []const f32,
    mlp_gate_proj: []const f32,
    mlp_up_proj: []const f32,
    mlp_down_proj: []const f32,
};

pub const ModelWeights = struct {
    embed_tokens: []const f32,
    layers: []const LayerWeights,
    final_norm: []const f32,
    lm_head: []const f32,
};

pub const RefOptions = struct {
    apply_embed_norm: bool = true,
    apply_qk_norm: bool = true,
    centered_final_norm: bool = false,
};

fn rmsNormWeightless(comptime F: type, x: []const F, eps: F, out: []F) void {
    var sum_sq: F = 0.0;
    for (x) |v| sum_sq += v * v;
    const inv: F = 1.0 / @sqrt(sum_sq / @as(F, @floatFromInt(x.len)) + eps);
    for (x, out) |v, *o| o.* = v * inv;
}

fn rmsNormWeighted(comptime F: type, x: []const F, w: []const f32, eps: F, centered: bool, out: []F) void {
    var sum_sq: F = 0.0;
    for (x) |v| sum_sq += v * v;
    const inv: F = 1.0 / @sqrt(sum_sq / @as(F, @floatFromInt(x.len)) + eps);
    for (x, w, out) |v, wi, *o| {
        const wf: F = @floatCast(wi);
        const scale: F = if (centered) (1.0 + wf) else wf;
        o.* = (v * inv) * scale;
    }
}

fn matvec(comptime F: type, mat: []const f32, rows: usize, cols: usize, x: []const F, out: []F) void {
    for (0..rows) |r| {
        var acc: F = 0.0;
        const row = mat[r * cols .. (r + 1) * cols];
        for (0..cols) |c| acc += @as(F, @floatCast(row[c])) * x[c];
        out[r] = acc;
    }
}

fn applyNeoXRope(comptime F: type, vec: []F, pos: usize, theta: f64) void {
    if (theta == 0.0) return;
    const half = vec.len / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const hd_f: f64 = @floatFromInt(vec.len);
    for (0..half) |i| {
        const exp_arg: f64 = @as(f64, @floatFromInt(2 * i)) / hd_f;
        const inv_freq: f64 = 1.0 / std.math.pow(f64, theta, exp_arg);
        const angle: f64 = pos_f * inv_freq;
        const c: F = @floatCast(@cos(angle));
        const s: F = @floatCast(@sin(angle));
        const x0 = vec[i];
        const x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

fn activate(comptime F: type, x: F, act: mgc.Activation) F {
    return switch (act) {
        .silu => x / (1.0 + @exp(-x)),
        .gelu_tanh => blk: {
            const k: F = @floatCast(0.7978845608028654);
            const c: F = @floatCast(0.044715);
            const inner = k * (x + c * x * x * x);
            break :blk @as(F, 0.5) * x * (1.0 + std.math.tanh(inner));
        },
    };
}

// Generic f32/f64 exact forward reference matching Muse-Glimmer-1.5 equations op-for-op.
pub fn forwardSequence(
    comptime F: type,
    gpa: std.mem.Allocator,
    cfg: *const mgc.MuseGlimmerConfig,
    weights: *const ModelWeights,
    tokens: []const u32,
    opts: RefOptions,
    logits_out: []F,
) !void {
    if (tokens.len == 0) return error.EmptySequence;
    if (tokens.len > cfg.max_position_embeddings) return error.SequenceTooLong;
    const seq = tokens.len;
    const h: usize = cfg.hidden_size;
    const inter: usize = cfg.intermediate_size;
    const hd: usize = cfg.head_dim;
    const heads: usize = cfg.num_attention_heads;
    const kv_heads: usize = cfg.num_key_value_heads;
    const vocab: usize = cfg.vocab_size;
    const layers: usize = cfg.num_hidden_layers;
    if (h == 0 or inter == 0 or hd == 0 or heads == 0 or kv_heads == 0 or vocab == 0 or layers == 0) {
        return error.ShapeMismatch;
    }
    if (heads % kv_heads != 0 or (hd & 1) != 0 or cfg.sliding_window == 0) {
        return error.ShapeMismatch;
    }
    const q_dim = std.math.mul(usize, heads, hd) catch return error.ShapeMismatch;
    const kv_dim = std.math.mul(usize, kv_heads, hd) catch return error.ShapeMismatch;
    const out_len = std.math.mul(usize, seq, vocab) catch return error.ShapeMismatch;
    if (logits_out.len != out_len) return error.ShapeMismatch;
    const seq_kv = std.math.mul(usize, seq, kv_dim) catch return error.ShapeMismatch;
    const total_kv = std.math.mul(usize, layers, seq_kv) catch return error.ShapeMismatch;
    const vocab_h = std.math.mul(usize, vocab, h) catch return error.ShapeMismatch;
    const q_h = std.math.mul(usize, q_dim, h) catch return error.ShapeMismatch;
    const kv_h = std.math.mul(usize, kv_dim, h) catch return error.ShapeMismatch;
    const inter_h = std.math.mul(usize, inter, h) catch return error.ShapeMismatch;

    if (weights.layers.len != layers or cfg.layer_types.len != layers or cfg.layer_rope_theta.len != layers) {
        return error.ShapeMismatch;
    }
    if (weights.embed_tokens.len != vocab_h or weights.final_norm.len != h) {
        return error.ShapeMismatch;
    }
    const lm_head = if (cfg.tie_word_embeddings) blk: {
        if (weights.lm_head.len != 0 and weights.lm_head.len != vocab_h) return error.ShapeMismatch;
        break :blk weights.embed_tokens;
    } else weights.lm_head;
    if (lm_head.len != vocab_h) return error.ShapeMismatch;
    for (weights.layers) |lw| {
        if (lw.input_layernorm.len != h or
            lw.post_attention_layernorm.len != h or
            lw.pre_feedforward_layernorm.len != h or
            lw.post_feedforward_layernorm.len != h or
            lw.q_proj.len != q_h or
            lw.k_proj.len != kv_h or
            lw.v_proj.len != kv_h or
            lw.gate_proj.len != q_h or
            lw.o_proj.len != q_h or
            lw.mlp_gate_proj.len != inter_h or
            lw.mlp_up_proj.len != inter_h or
            lw.mlp_down_proj.len != inter_h)
        {
            return error.ShapeMismatch;
        }
    }
    for (tokens) |tok| if (tok >= cfg.vocab_size) return error.InvalidTokenId;

    const kv_k = try gpa.alloc(F, total_kv);
    defer gpa.free(kv_k);
    const kv_v = try gpa.alloc(F, total_kv);
    defer gpa.free(kv_v);
    const hidden = try gpa.alloc(F, h);
    defer gpa.free(hidden);
    const normed = try gpa.alloc(F, h);
    defer gpa.free(normed);
    const q = try gpa.alloc(F, q_dim);
    defer gpa.free(q);
    const k = try gpa.alloc(F, kv_dim);
    defer gpa.free(k);
    const v = try gpa.alloc(F, kv_dim);
    defer gpa.free(v);
    const attn_gate = try gpa.alloc(F, q_dim);
    defer gpa.free(attn_gate);
    const attn_out = try gpa.alloc(F, q_dim);
    defer gpa.free(attn_out);
    const proj_out = try gpa.alloc(F, h);
    defer gpa.free(proj_out);
    const post_norm = try gpa.alloc(F, h);
    defer gpa.free(post_norm);
    const mlp_gate = try gpa.alloc(F, inter);
    defer gpa.free(mlp_gate);
    const mlp_up = try gpa.alloc(F, inter);
    defer gpa.free(mlp_up);
    const scores = try gpa.alloc(F, seq);
    defer gpa.free(scores);

    const rms_eps: F = @floatCast(cfg.rms_norm_eps);
    const post_eps: F = @floatCast(cfg.post_norm_eps);
    const qk_scale: F = @floatCast(cfg.qk_scale_factor);
    const sm_scale: F = @floatCast(cfg.smScale());
    const out_mult: F = @floatCast(cfg.output_multiplier);
    const softcap: F = @floatCast(cfg.final_logit_softcapping);
    const group: usize = cfg.gqaGroup();

    for (tokens, 0..) |tok, pos| {
        const emb_row = weights.embed_tokens[@as(usize, tok) * h ..][0..h];
        for (0..h) |d| normed[d] = @floatCast(emb_row[d]);
        if (opts.apply_embed_norm) {
            rmsNormWeightless(F, normed, rms_eps, hidden);
        } else {
            @memcpy(hidden, normed);
        }

        for (0..layers) |li| {
            const lw = &weights.layers[li];
            const theta = cfg.layer_rope_theta[li];
            const is_full = cfg.isFullLayer(li);

            rmsNormWeighted(F, hidden, lw.input_layernorm, rms_eps, true, normed);
            matvec(F, lw.q_proj, q_dim, h, normed, q);
            matvec(F, lw.k_proj, kv_dim, h, normed, k);
            matvec(F, lw.v_proj, kv_dim, h, normed, v);
            matvec(F, lw.gate_proj, q_dim, h, normed, attn_gate);

            for (0..heads) |qh| {
                const qs = q[qh * hd ..][0..hd];
                if (opts.apply_qk_norm) rmsNormWeightless(F, qs, rms_eps, qs);
                for (qs) |*val| val.* *= qk_scale;
                applyNeoXRope(F, qs, pos, theta);
            }
            const layer_kv_base = li * seq * kv_dim;
            for (0..kv_heads) |kh| {
                const ks = k[kh * hd ..][0..hd];
                const vs = v[kh * hd ..][0..hd];
                if (opts.apply_qk_norm) rmsNormWeightless(F, ks, rms_eps, ks);
                applyNeoXRope(F, ks, pos, theta);
                const dst = layer_kv_base + pos * kv_dim + kh * hd;
                @memcpy(kv_k[dst .. dst + hd], ks);
                @memcpy(kv_v[dst .. dst + hd], vs);
            }

            const start: usize = if (is_full or pos + 1 <= cfg.sliding_window)
                0
            else
                pos + 1 - cfg.sliding_window;
            const nkeys = pos + 1 - start;
            for (0..heads) |qh| {
                const kh = qh / group;
                const qs = q[qh * hd ..][0..hd];
                const os = attn_out[qh * hd ..][0..hd];
                var max_s: F = -std.math.inf(F);
                for (0..nkeys) |j| {
                    const kp = start + j;
                    const koff = layer_kv_base + kp * kv_dim + kh * hd;
                    var dot: F = 0.0;
                    for (0..hd) |d| dot += qs[d] * kv_k[koff + d];
                    const sc = dot * sm_scale;
                    scores[j] = sc;
                    if (sc > max_s) max_s = sc;
                }
                @memset(os, 0.0);
                var sum_p: F = 0.0;
                for (0..nkeys) |j| {
                    const p = @exp(scores[j] - max_s);
                    sum_p += p;
                    const kp = start + j;
                    const voff = layer_kv_base + kp * kv_dim + kh * hd;
                    for (0..hd) |d| os[d] += p * kv_v[voff + d];
                }
                const inv_p: F = 1.0 / sum_p;
                for (os) |*val| val.* *= inv_p;
            }

            for (attn_out, attn_gate) |*a, gval| a.* *= 1.0 / (1.0 + @exp(-gval));
            matvec(F, lw.o_proj, h, q_dim, attn_out, proj_out);
            rmsNormWeighted(F, proj_out, lw.post_attention_layernorm, post_eps, true, post_norm);
            for (0..h) |d| hidden[d] += post_norm[d];

            rmsNormWeighted(F, hidden, lw.pre_feedforward_layernorm, rms_eps, true, normed);
            matvec(F, lw.mlp_gate_proj, inter, h, normed, mlp_gate);
            matvec(F, lw.mlp_up_proj, inter, h, normed, mlp_up);
            for (mlp_gate, mlp_up) |*mg, mu| mg.* = activate(F, mg.*, cfg.activation) * mu;
            matvec(F, lw.mlp_down_proj, h, inter, mlp_gate, proj_out);
            rmsNormWeighted(F, proj_out, lw.post_feedforward_layernorm, post_eps, true, post_norm);
            for (0..h) |d| hidden[d] += post_norm[d];
        }

        // Plain final norm.weight (not 1 + w); centered_final_norm toggles negative control.
        rmsNormWeighted(F, hidden, weights.final_norm, rms_eps, opts.centered_final_norm, normed);
        const out_row = logits_out[pos * vocab ..][0..vocab];
        matvec(F, lm_head, vocab, h, normed, out_row);
        for (out_row) |*lv| {
            var x = lv.* * out_mult;
            if (softcap > 0.0) x = softcap * std.math.tanh(x / softcap);
            lv.* = x;
        }
    }
}
