//! Day-0 Universal Admission for Vulkan: config.json and safetensors validation.
const std = @import("std");
const parse = @import("day0_admit_parse.zig");
const tensors = @import("day0_admit_tensors.zig");
const Allocator = std.mem.Allocator;

pub const max_head_dim: u32 = 256;
pub const max_experts: u32 = 256;
pub const max_top_k: u32 = 16;

pub const Act = enum(u8) {
    silu = 0,
    gelu_tanh = 1,
    gelu_exact = 2,
    relu = 3,
    relu2 = 4,
};

pub const RopeKind = enum(u8) {
    default = 0,
    linear = 1,
    llama3 = 2,
    yarn = 3,
    longrope = 4,
};

pub const Rope = struct {
    kind: RopeKind = .default,
    factor: f32 = 1.0,
    low_freq: f32 = 1.0,
    high_freq: f32 = 4.0,
    orig_max_pos: f32 = 8192.0,
    beta_fast: f32 = 32.0,
    beta_slow: f32 = 1.0,
    mscale: f32 = 1.0,
    mscale_all_dim: f32 = 0.0,
    attention_factor: f32 = 0.0,
    partial_rotary_factor: f32 = 1.0,
    local_rope_theta: f32 = 0.0,
    short_factor: ?[]const f32 = null,
    long_factor: ?[]const f32 = null,
};

pub const LayerKind = enum(u8) {
    full_attention = 0,
    sliding_attention = 1,
    linear_attention = 2,
};

pub const LinearAttn = struct {
    conv_kernel: u32 = 4,
    key_heads: u32,
    val_heads: u32,
    key_dim: u32,
    val_dim: u32,
};

pub const QuantFormat = enum(u8) {
    none = 0,
    mlx_affine = 1,
    gguf_q4_k = 2,
    gguf_q8_0 = 3,
};

pub const Quant = struct {
    format: QuantFormat = .mlx_affine,
    bits: u8,
    group: u16,
    has_overrides: bool = false,
};

pub const Moe = struct {
    experts: u32,
    top_k: u32,
    width: u32,
    norm_topk: bool,
    sigmoid_router: bool = false,
    routed_scaling_factor: f32 = 1.0,
    decoder_sparse_step: u32 = 1,
    first_k_dense_replace: u32 = 0,
    mlp_only_layers: []const u32 = &.{},
    shared_width: u32 = 0,
};

pub const Config = struct {
    hidden: u32,
    intermediate: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    max_pos: u32,
    eps: f32,
    post_norm_eps: f32 = 0.0,
    rope_theta: f32,
    rope: Rope = .{},
    act: Act = .silu,
    dtype: Dtype = .bf16,
    tie_embeddings: bool = true,
    quant: ?Quant = null,
    moe: ?Moe = null,
    linear_attn: ?LinearAttn = null,
    layer_types: []const LayerKind = &.{},
    no_rope_layers: []const bool = &.{},
    norm_add_one: bool = false,
    final_norm_plain: bool = false,
    embed_rms_norm: bool = false,
    weightless_qk_norm: bool = false,
    scale_embeddings: f32 = 1.0,
    residual_scale: f32 = 1.0,
    attn_scale: f32 = 0.0,
    qk_scale_factor: f32 = 1.0,
    output_multiplier: f32 = 1.0,
    attn_logit_softcapping: f32 = 0.0,
    final_logit_softcapping: f32 = 0.0,
    logits_scaling: f32 = 1.0,
    sliding_window: u32 = 0,
    sliding_window_pattern: u32 = 0,
    attn_output_gate: bool = false,
    has_separate_attn_gate: bool = false,
    is_layernorm: bool = false,
    eos_ids: [8]u32 = @splat(0),
    eos_count: usize = 0,
    model_type: []const u8 = "",

    pub fn layerKind(c: Config, i: usize) LayerKind {
        if (i < c.layer_types.len) return c.layer_types[i];
        return .full_attention;
    }

    pub fn isNoRope(c: Config, i: usize) bool {
        if (i < c.no_rope_layers.len) return c.no_rope_layers[i];
        return false;
    }

    pub fn isMoeLayer(c: Config, i: usize) bool {
        const m = c.moe orelse return false;
        if (i < m.first_k_dense_replace) return false;
        for (m.mlp_only_layers) |idx| if (idx == i) return false;
        if (m.decoder_sparse_step > 1 and ((i + 1) % m.decoder_sparse_step != 0)) return false;
        return true;
    }

    pub fn rotDim(c: Config) u32 {
        if (c.rope.partial_rotary_factor >= 0.9999) return c.head_dim;
        const raw: u32 = @intFromFloat(@floor(@as(f32, @floatFromInt(c.head_dim)) * c.rope.partial_rotary_factor));
        const even = raw & ~@as(u32, 1);
        return @max(2, @min(c.head_dim, even));
    }

    pub fn hasLinearAttn(c: Config) bool {
        if (c.linear_attn == null) return false;
        for (0..c.layers) |i| if (c.layerKind(i) == .linear_attention) return true;
        return false;
    }

    pub fn effectiveAttnScale(c: Config) f32 {
        if (c.attn_scale > 0.0) return c.attn_scale;
        if (c.weightless_qk_norm) return 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        return c.qk_scale_factor / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    }

    pub fn effectiveLogitScale(c: Config) f32 {
        return c.output_multiplier / c.logits_scaling;
    }
};

pub const SamplingDefaults = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
};

pub fn isMuseGlimmer(mtype: []const u8) bool {
    return std.mem.eql(u8, mtype, "muse_glimmer") or std.mem.eql(u8, mtype, "muse_glimmer_text");
}

/// Official model-card sampling defaults for Day-0 families (greedy fallback for other families).
pub fn defaultSampling(mtype: []const u8) SamplingDefaults {
    if (isMuseGlimmer(mtype)) return .{ .temperature = 1.0, .top_p = 0.95, .top_k = 64 };
    return .{};
}

/// Tensor dtypes Day-0 reads: BF16/F16/F32 floats, MLX packed u32 codes, or GGUF Q4_K/Q8_0.
pub const Dtype = enum(u8) {
    bf16 = 0,
    f16 = 1,
    f32 = 2,
    u32 = 3,
    q4_k = 4,
    q8_0 = 5,
    other = 6,
};

pub fn dtypeOf(d: anytype) Dtype {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        .u32 => .u32,
        else => .other,
    };
}

pub fn isFloat(d: Dtype) bool {
    return d == .bf16 or d == .f16 or d == .f32;
}

const forbidden_always = [_][]const u8{
    "encoder_config",
    "decoder_config",
    "kv_lora_rank",
    "q_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "ssm_state_size",
    "mamba_num_heads",
    "mamba_d_state",
    "state_size",
    "conv_L_cache",
    "n_latent_dim",
    "num_recurrent_steps",
    "loop_settings",
    "mhc",
};

const forbidden_true = [_][]const u8{
    "is_encoder_decoder",
    "alibi",
    "use_alibi",
};

fn checkForbidden(a: Allocator, o: std.json.ObjectMap, why: *[]const u8) !bool {
    for (forbidden_always) |key| {
        if (o.get(key)) |v| {
            if (v != .null) {
                why.* = try std.fmt.allocPrint(a, "Day-0 does not implement config key \"{s}\"", .{key});
                return true;
            }
        }
    }
    for (forbidden_true) |key| {
        if (o.get(key)) |v| {
            if (v == .bool and v.bool) {
                why.* = try std.fmt.allocPrint(a, "Day-0 does not implement config key \"{s}\"", .{key});
                return true;
            }
        }
    }
    if (o.get("cross_attention_layers")) |v| {
        if (v == .array and v.array.items.len > 0) {
            why.* = "Day-0 does not implement config key \"cross_attention_layers\"";
            return true;
        }
    }
    return false;
}

/// Parses and validates HuggingFace config.json; returns null with `why` explaining any refusal.
pub fn config(a: Allocator, raw: []const u8, why: *[]const u8) !?Config {
    var parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch {
        why.* = "config.json is not valid JSON";
        return null;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        why.* = "config.json is not a JSON object";
        return null;
    }
    const root = parsed.value.object;
    if (try checkForbidden(a, root, why)) return null;
    if (root.get("vision_config")) |vv| {
        if (vv != .null and vv != .object) return parse.refuse(Config, a, "vision_config", "null or a JSON object", why);
    }

    const tc: std.json.ObjectMap = if (root.get("text_config")) |tv| blk: {
        if (tv != .object) return parse.refuse(Config, a, "text_config", "a JSON object", why);
        if (try checkForbidden(a, tv.object, why)) return null;
        break :blk tv.object;
    } else root;
    if (tc.get("vision_config")) |vv| {
        if (vv != .null and vv != .object) return parse.refuse(Config, a, "vision_config", "null or a JSON object", why);
    }

    const mtype_raw = parse.getStr(tc, "model_type") orelse parse.getStr(root, "model_type") orelse "";
    const mtype = if (mtype_raw.len > 0) try a.dupe(u8, mtype_raw) else "";
    const is_muse = isMuseGlimmer(mtype);

    const hidden = try parse.need(a, tc, "hidden_size", why) orelse return null;
    const layers = try parse.need(a, tc, "num_hidden_layers", why) orelse return null;
    const heads = try parse.need(a, tc, "num_attention_heads", why) orelse return null;
    const kv_heads = if (tc.get("num_key_value_heads")) |v| blk: {
        if (v == .null) break :blk heads;
        break :blk try parse.need(a, tc, "num_key_value_heads", why) orelse return null;
    } else heads;
    const vocab = try parse.needEither(a, tc, root, "vocab_size", why) orelse return null;
    const max_pos = try parse.needEither(a, tc, root, "max_position_embeddings", why) orelse return null;

    const intermediate: u32 = if (tc.get("intermediate_size")) |v| blk: {
        if (v != .null) break :blk try parse.need(a, tc, "intermediate_size", why) orelse return null;
        break :blk try parse.need(a, tc, "moe_intermediate_size", why) orelse return null;
    } else if (tc.get("moe_intermediate_size") != null)
        try parse.need(a, tc, "moe_intermediate_size", why) orelse return null
    else
        return parse.missing(Config, a, "intermediate_size", why);

    const head_dim: u32 = if (tc.get("head_dim")) |v| blk: {
        if (v != .null) break :blk try parse.need(a, tc, "head_dim", why) orelse return null;
        if (hidden % heads == 0) break :blk hidden / heads;
        why.* = "head_dim is null and hidden_size is not a multiple of num_attention_heads";
        return null;
    } else if (hidden % heads == 0) hidden / heads else {
        why.* = "head_dim is absent and hidden_size is not a multiple of num_attention_heads";
        return null;
    };

    if (head_dim > max_head_dim or head_dim % 2 != 0 or hidden < 64 or heads % kv_heads != 0) {
        why.* = try std.fmt.allocPrint(
            a,
            "Day-0 serves an even head_dim up to {d}, hidden_size from 64 and whole query groups (head_dim {d}, {d}/{d})",
            .{ max_head_dim, head_dim, heads, kv_heads },
        );
        return null;
    }

    const eps: f32 = if (tc.get("rms_norm_eps")) |v| blk: {
        if (v != .null) break :blk try parse.needF(a, tc, "rms_norm_eps", why) orelse return null;
        if (tc.get("layer_norm_eps") != null) break :blk try parse.needF(a, tc, "layer_norm_eps", why) orelse return null;
        return parse.missing(Config, a, "rms_norm_eps", why);
    } else if (tc.get("layer_norm_eps") != null)
        try parse.needF(a, tc, "layer_norm_eps", why) orelse return null
    else
        return parse.missing(Config, a, "rms_norm_eps", why);

    const post_norm_eps = try parse.optPositiveF(a, tc, "post_norm_eps", 0.0, why) orelse return null;
    const act = try parse.parseAct(a, tc, mtype, why) orelse return null;

    var tie_embeddings = true;
    if (tc.get("tie_word_embeddings") orelse root.get("tie_word_embeddings")) |tv| {
        if (tv != .null) {
            if (tv != .bool) return parse.refuse(Config, a, "tie_word_embeddings", "true or false", why);
            tie_embeddings = tv.bool;
        }
    }

    var cfg_dtype: Dtype = .bf16;
    for ([_][]const u8{ "torch_dtype", "dtype" }) |key| {
        if (tc.get(key) orelse root.get(key)) |v| {
            if (v == .null) continue;
            if (v != .string or !parse.oneOf(v.string, &.{ "bfloat16", "float16", "float32", "auto" })) {
                return parse.refuse(Config, a, key, "\"bfloat16\", \"float16\", or \"float32\"", why);
            }
            if (std.mem.eql(u8, v.string, "float16")) cfg_dtype = .f16;
        }
    }

    var eos_ids: [8]u32 = @splat(0);
    var eos_count: usize = 0;
    if (tc.get("eos_token_id") orelse root.get("eos_token_id")) |ev| {
        if (ev == .integer and ev.integer >= 0 and ev.integer <= std.math.maxInt(u32)) {
            eos_ids[0] = @intCast(ev.integer);
            eos_count = 1;
        } else if (ev == .array) {
            for (ev.array.items) |it| {
                if (eos_count >= eos_ids.len) break;
                if (it == .integer and it.integer >= 0 and it.integer <= std.math.maxInt(u32)) {
                    eos_ids[eos_count] = @intCast(it.integer);
                    eos_count += 1;
                }
            }
        }
    }

    var quant_cfg: ?Quant = null;
    for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
        const qv_opt: ?std.json.Value = blk: {
            if (tc.get(key)) |v| if (v != .null) break :blk v;
            if (root.get(key)) |v| if (v != .null) break :blk v;
            break :blk null;
        };
        if (qv_opt) |qv| {
            if (is_muse) {
                why.* = "Day-0 Muse-Glimmer supports BF16/FP16 checkpoints only";
                return null;
            }
            const got = try parse.parseQuant(a, key, qv, why) orelse return null;
            if (quant_cfg) |had| {
                if (had.bits != got.bits or had.group != got.group or had.format != got.format) {
                    return parse.refuse(Config, a, key, "equal to quantization", why);
                }
                quant_cfg = .{
                    .format = had.format,
                    .bits = had.bits,
                    .group = had.group,
                    .has_overrides = had.has_overrides or got.has_overrides,
                };
            } else {
                quant_cfg = got;
            }
        }
    }

    const moe_cfg = try parse.parseMoe(a, tc, intermediate, why);
    if (why.*.len > 0) return null;

    const use_sw: bool = if (tc.get("use_sliding_window")) |v| (if (v == .bool) v.bool else true) else true;
    var sliding_window: u32 = 0;
    if (use_sw) {
        if (tc.get("sliding_window")) |v| {
            if (v != .null) {
                if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) {
                    return parse.refuse(Config, a, "sliding_window", "null or a positive integer", why);
                }
                sliding_window = @intCast(v.integer);
            }
        }
    }
    var sw_pattern: u32 = 0;
    if (tc.get("sliding_window_pattern") orelse tc.get("_sliding_window_pattern")) |v| {
        if (v != .null) {
            if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) {
                return parse.refuse(Config, a, "sliding_window_pattern", "a positive integer", why);
            }
            sw_pattern = @intCast(v.integer);
        }
    }
    const max_win: u32 = if (tc.get("max_window_layers")) |v|
        (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0)
    else
        0;

    const layer_types = try parse.parseLayerTypes(a, tc, layers, mtype, sliding_window, sw_pattern, max_win, why) orelse return null;
    const rope_res = try parse.parseRope(a, tc, layers, layer_types, head_dim, why) orelse return null;
    const no_rope_layers = if (rope_res.no_rope.len > 0)
        rope_res.no_rope
    else
        try parse.parseNoRopeLayers(a, tc, layers, mtype, layer_types, why) orelse return null;

    var has_linear = false;
    for (layer_types) |lt| if (lt == .linear_attention) {
        has_linear = true;
        break;
    };
    const linear_attn: ?LinearAttn = if (has_linear or tc.get("linear_key_head_dim") != null)
        try parse.parseLinearAttn(a, tc, why) orelse return null
    else
        null;

    const is_gemma = std.mem.startsWith(u8, mtype, "gemma");
    const is_qwen35 = std.mem.startsWith(u8, mtype, "qwen3_5");
    const norm_add_one = is_gemma or is_qwen35 or is_muse;

    var scale_embeddings: f32 = if (is_gemma) @sqrt(@as(f32, @floatFromInt(hidden))) else 1.0;
    scale_embeddings = try parse.optPositiveF(a, tc, "embedding_multiplier", scale_embeddings, why) orelse return null;
    const residual_scale = try parse.optPositiveF(a, tc, "residual_multiplier", 1.0, why) orelse return null;
    const qk_scale_factor = try parse.optPositiveF(a, tc, "qk_scale_factor", 1.0, why) orelse return null;
    const output_multiplier = try parse.optPositiveF(a, tc, "output_multiplier", 1.0, why) orelse return null;

    var attn_scale: f32 = 0.0;
    if (tc.get("attention_multiplier")) |v| {
        if (v != .null) {
            attn_scale = try parse.needF(a, tc, "attention_multiplier", why) orelse return null;
        }
    } else if (tc.get("query_pre_attn_scalar")) |v| {
        if (v != .null) {
            const f = try parse.needF(a, tc, "query_pre_attn_scalar", why) orelse return null;
            attn_scale = 1.0 / @sqrt(f);
        }
    }

    const attn_softcap = try parse.optPositiveF(a, tc, "attn_logit_softcapping", 0.0, why) orelse return null;
    const final_softcap = try parse.optPositiveF(a, tc, "final_logit_softcapping", 0.0, why) orelse return null;
    const logits_scaling = try parse.optPositiveF(a, tc, "logits_scaling", 1.0, why) orelse return null;

    var attn_output_gate = false;
    if (tc.get("attn_output_gate")) |v| {
        if (v == .bool) attn_output_gate = v.bool else if (v == .integer) attn_output_gate = v.integer != 0;
    }

    return .{
        .hidden = hidden,
        .intermediate = intermediate,
        .layers = layers,
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .vocab = vocab,
        .max_pos = max_pos,
        .eps = eps,
        .post_norm_eps = post_norm_eps,
        .rope_theta = rope_res.theta,
        .rope = rope_res.rope,
        .act = act,
        .dtype = cfg_dtype,
        .tie_embeddings = tie_embeddings,
        .quant = quant_cfg,
        .moe = moe_cfg,
        .linear_attn = linear_attn,
        .layer_types = layer_types,
        .no_rope_layers = no_rope_layers,
        .norm_add_one = norm_add_one,
        .final_norm_plain = is_muse,
        .embed_rms_norm = is_muse,
        .weightless_qk_norm = is_muse,
        .scale_embeddings = scale_embeddings,
        .residual_scale = residual_scale,
        .attn_scale = attn_scale,
        .qk_scale_factor = qk_scale_factor,
        .output_multiplier = output_multiplier,
        .attn_logit_softcapping = attn_softcap,
        .final_logit_softcapping = final_softcap,
        .logits_scaling = logits_scaling,
        .sliding_window = sliding_window,
        .sliding_window_pattern = sw_pattern,
        .attn_output_gate = attn_output_gate,
        .is_layernorm = false,
        .eos_ids = eos_ids,
        .eos_count = eos_count,
        .model_type = mtype,
    };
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
        "vision_adapter.",
        "model.vision_adapter.",
        "vision_projection.",
        "model.vision_projection.",
        "audio_tower.",
        "model.audio_tower.",
        "multi_modal_projector.",
        "model.multi_modal_projector.",
        "mm_projector.",
        "model.mm_projector.",
        "mtp.",
        "model.mtp.",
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

/// Returns null when `raw_name` is admitted (or safely ignored) for `c`, else an error reason.
pub fn tensor(a: Allocator, c: Config, raw_name: []const u8, d: Dtype, shape: []const usize) !?[]const u8 {
    if (isIgnoredTensor(raw_name)) return null;
    const name = canonicalName(raw_name);
    if (tensors.matchesTensor(c, name, d, shape)) return null;
    if (d == .other) {
        return try std.fmt.allocPrint(a, "Day-0 does not read {s} as unsupported dtype", .{raw_name});
    }
    return try std.fmt.allocPrint(a, "Day-0 does not implement tensor {s} ({s} {any})", .{ raw_name, @tagName(d), shape });
}

/// A layer's q, k and v biases come all together or not at all.
pub fn biases(q: bool, k: bool, v: bool) bool {
    return q == k and k == v;
}
