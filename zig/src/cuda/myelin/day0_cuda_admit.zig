//! Universal Day-0 CUDA config admission: admits decoder-only checkpoints, failing closed on unsupported keys.
const std = @import("std");
const parse = @import("day0_cuda_admit_parse.zig");
const frontier = @import("day0_cuda_frontier.zig");
const Allocator = std.mem.Allocator;

pub const DsaConfig = frontier.DsaConfig;
pub const MlaConfig = frontier.MlaConfig;
pub const SsmConfig = frontier.SsmConfig;

pub const tensors = @import("day0_cuda_admit_tensors.zig");
pub const isIgnoredTensor = tensors.isIgnoredTensor;
pub const canonicalName = tensors.canonicalName;
pub const tensor = tensors.tensor;
pub const biases = tensors.biases;

pub const max_head_dim: u32 = 256;
pub const attention_threads: u32 = 128;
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
    mla_attention = 3,
    mamba_ssm = 4,
};

pub const KvDtype = enum(u8) {
    bf16 = 0,
    fp16 = 1,
};

pub const LinearAttn = struct {
    conv_kernel: u32 = 4,
    key_heads: u32,
    val_heads: u32,
    key_dim: u32,
    val_dim: u32,
};

/// MLX affine or block-FP8 quantization descriptor with optional per-module overrides.
pub const Quant = struct {
    bits: u8,
    group: u16,
    has_overrides: bool = false,
    is_fp8_block: bool = false,
    block_rows: u16 = 0,
};

/// Top-K MoE: softmax or sigmoid router, optional renormalization, sparse step, dense prefix, and shared experts.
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
    rope_theta: f32,
    rope: Rope = .{},
    act: Act = .silu,
    tie_embeddings: bool = true,
    kv_dtype: KvDtype = .bf16,
    quant: ?Quant = null,
    moe: ?Moe = null,
    linear_attn: ?LinearAttn = null,
    mla: ?MlaConfig = null,
    ssm: ?SsmConfig = null,
    layer_types: []const LayerKind = &.{},
    no_rope_layers: []const bool = &.{},
    norm_add_one: bool = false,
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
    is_layernorm: bool = false,
    model_type: []const u8 = "",

    pub fn layerKind(c: Config, i: usize) LayerKind {
        if (i < c.layer_types.len) return c.layer_types[i];
        if (c.mla != null) return .mla_attention;
        if (c.ssm != null) return .mamba_ssm;
        return .full_attention;
    }

    pub fn isNoRope(c: Config, i: usize) bool {
        return if (i < c.no_rope_layers.len) c.no_rope_layers[i] else false;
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

    pub fn effectiveAttnScale(c: Config) f32 {
        if (c.attn_scale > 0.0) return c.attn_scale;
        return c.qk_scale_factor / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    }

    pub fn effectiveLogitScale(c: Config) f32 {
        return c.output_multiplier / c.logits_scaling;
    }

    pub fn hasLinearAttn(c: Config) bool {
        if (c.linear_attn == null) return false;
        for (0..c.layers) |i| if (c.layerKind(i) == .linear_attention) return true;
        return false;
    }

    pub fn hasMla(c: Config) bool {
        if (c.mla == null) return false;
        for (0..c.layers) |i| if (c.layerKind(i) == .mla_attention) return true;
        return false;
    }

    pub fn hasSsm(c: Config) bool {
        if (c.ssm == null) return false;
        for (0..c.layers) |i| if (c.layerKind(i) == .mamba_ssm) return true;
        return false;
    }
};

/// Tensor dtypes Day-0 CUDA reads: BF16, FP16, FP32 floats, FP8 E4M3, or MLX packed u32 codes.
pub const Dtype = enum { bf16, f16, f32, u32, f8_e4m3, other };

pub fn dtypeOf(d: anytype) Dtype {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        .u32 => .u32,
        .f8_e4m3 => .f8_e4m3,
        else => .other,
    };
}

pub fn isFloat(d: Dtype) bool {
    return d == .bf16 or d == .f16 or d == .f32;
}

const forbidden_always = [_][]const u8{
    "encoder_config",
    "decoder_config",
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
        if (o.get(key)) |v| if (v != .null) {
            why.* = try std.fmt.allocPrint(a, "Day-0 CUDA does not implement config key \"{s}\"", .{key});
            return true;
        };
    }
    for (forbidden_true) |key| {
        if (o.get(key)) |v| if (v == .bool and v.bool) {
            why.* = try std.fmt.allocPrint(a, "Day-0 CUDA does not implement config key \"{s}\"", .{key});
            return true;
        };
    }
    if (o.get("cross_attention_layers")) |v| if (v == .array and v.array.items.len > 0) {
        why.* = "Day-0 CUDA does not implement config key \"cross_attention_layers\"";
        return true;
    };
    return false;
}

/// Parses and validates `config.json`; returns null and sets `why` on refusal.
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

    const tc: std.json.ObjectMap = if (root.get("text_config")) |tv| blk: {
        if (tv != .object) return parse.refuse(Config, a, "text_config", "a JSON object", why);
        if (try checkForbidden(a, tv.object, why)) return null;
        break :blk tv.object;
    } else root;

    const mtype_raw = parse.getStr(tc, "model_type") orelse parse.getStr(root, "model_type") orelse "";
    const mtype = if (mtype_raw.len > 0) try a.dupe(u8, mtype_raw) else "";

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

    const mla_cfg = try frontier.parseMla(a, tc, why);
    if (why.*.len > 0) return null;
    const ssm_cfg = try frontier.parseSsm(a, tc, hidden, why);
    if (why.*.len > 0) return null;

    const head_dim: u32 = if (tc.get("head_dim")) |v| blk: {
        if (v != .null) break :blk try parse.need(a, tc, "head_dim", why) orelse return null;
        if (mla_cfg) |m| break :blk m.qkHeadDim();
        if (hidden % heads == 0) break :blk hidden / heads;
        why.* = "head_dim is null and hidden_size is not a multiple of num_attention_heads";
        return null;
    } else if (mla_cfg) |m| m.qkHeadDim() else if (hidden % heads == 0) hidden / heads else {
        why.* = "head_dim is absent and hidden_size is not a multiple of num_attention_heads";
        return null;
    };

    if (head_dim > max_head_dim or head_dim % 2 != 0 or hidden < 64 or heads % kv_heads != 0) {
        why.* = try std.fmt.allocPrint(a, "Day-0 CUDA serves even head_dim up to {d}, hidden from 64, whole GQA groups", .{max_head_dim});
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

    const act = try parse.parseAct(a, tc, mtype, why) orelse return null;

    var tie_embeddings = true;
    if (tc.get("tie_word_embeddings") orelse root.get("tie_word_embeddings")) |tv| {
        if (tv != .null) {
            if (tv != .bool) return parse.refuse(Config, a, "tie_word_embeddings", "true or false", why);
            tie_embeddings = tv.bool;
        }
    }

    var kv_dtype: KvDtype = .bf16;
    for ([_][]const u8{ "torch_dtype", "dtype" }) |key| {
        if (tc.get(key) orelse root.get(key)) |v| {
            if (v == .null) continue;
            if (v != .string or !parse.oneOf(v.string, &.{ "bfloat16", "float16", "float32", "auto" })) {
                return parse.refuse(Config, a, key, "\"bfloat16\", \"float16\", or \"float32\"", why);
            }
            if (std.mem.eql(u8, v.string, "float16")) kv_dtype = .fp16;
        }
    }

    const rope_res = try parse.parseRope(a, tc, head_dim, why) orelse return null;

    var quant_cfg: ?Quant = null;
    for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
        if (tc.get(key) orelse root.get(key)) |qv| {
            if (qv == .null) continue;
            const got = try parse.parseQuant(a, key, qv, why) orelse return null;
            if (quant_cfg) |had| {
                if (had.bits != got.bits or had.group != got.group or had.is_fp8_block != got.is_fp8_block or had.block_rows != got.block_rows) {
                    return parse.refuse(Config, a, key, "equal to quantization", why);
                }
                quant_cfg = .{
                    .bits = had.bits,
                    .group = had.group,
                    .has_overrides = had.has_overrides or got.has_overrides,
                    .is_fp8_block = had.is_fp8_block,
                    .block_rows = had.block_rows,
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
        if (tc.get("sliding_window")) |v| if (v != .null) {
            if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return parse.refuse(Config, a, "sliding_window", "null or a positive integer", why);
            sliding_window = @intCast(v.integer);
        };
    }
    var sw_pattern: u32 = 0;
    if (tc.get("sliding_window_pattern") orelse tc.get("_sliding_window_pattern")) |v| if (v != .null) {
        if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return parse.refuse(Config, a, "sliding_window_pattern", "a positive integer", why);
        sw_pattern = @intCast(v.integer);
    };
    const max_win: u32 = if (tc.get("max_window_layers")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0;

    const layer_types = try parse.parseLayerTypes(a, tc, layers, mtype, sliding_window, sw_pattern, max_win, why) orelse return null;
    const no_rope_layers = try parse.parseNoRopeLayers(a, tc, layers, why) orelse return null;

    var has_linear = false;
    var has_mla_layer = false;
    var has_ssm_layer = false;
    for (layer_types) |lt| {
        if (lt == .linear_attention) has_linear = true;
        if (lt == .mla_attention) has_mla_layer = true;
        if (lt == .mamba_ssm) has_ssm_layer = true;
    }
    if (has_mla_layer and mla_cfg == null) return parse.missing(Config, a, "kv_lora_rank", why);
    if (has_ssm_layer and ssm_cfg == null) return parse.missing(Config, a, "ssm_state_size", why);
    const linear_attn: ?LinearAttn = if (has_linear or tc.get("linear_key_head_dim") != null)
        try parse.parseLinearAttn(a, tc, why) orelse return null
    else
        null;

    const is_gemma = std.mem.startsWith(u8, mtype, "gemma");
    const is_qwen35 = std.mem.startsWith(u8, mtype, "qwen3_5");
    const norm_add_one = is_gemma or is_qwen35;

    const def_emb_scale: f32 = if (is_gemma) @sqrt(@as(f32, @floatFromInt(hidden))) else 1.0;
    const scale_embeddings = try parse.optPositiveF(a, tc, "embedding_multiplier", def_emb_scale, why) orelse return null;
    const residual_scale = try parse.optPositiveF(a, tc, "residual_multiplier", 1.0, why) orelse return null;
    const qk_scale_factor = try parse.optPositiveF(a, tc, "qk_scale_factor", 1.0, why) orelse return null;
    const output_multiplier = try parse.optPositiveF(a, tc, "output_multiplier", 1.0, why) orelse return null;

    var attn_scale: f32 = 0.0;
    if (tc.get("attention_multiplier")) |v| if (v != .null) {
        const f = parse.number(v) orelse return parse.refuse(Config, a, "attention_multiplier", "a number", why);
        if (!(f > 0) or !std.math.isFinite(f)) return parse.refuse(Config, a, "attention_multiplier", "a positive number", why);
        attn_scale = @floatCast(f);
    };
    if (attn_scale == 0.0) {
        if (tc.get("query_pre_attn_scalar")) |v| if (v != .null) {
            const f = parse.number(v) orelse return parse.refuse(Config, a, "query_pre_attn_scalar", "a number", why);
            if (!(f > 0) or !std.math.isFinite(f)) return parse.refuse(Config, a, "query_pre_attn_scalar", "a positive number", why);
            attn_scale = @floatCast(1.0 / @sqrt(f));
        };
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
        .rope_theta = rope_res.theta,
        .rope = rope_res.rope,
        .act = act,
        .tie_embeddings = tie_embeddings,
        .kv_dtype = kv_dtype,
        .quant = quant_cfg,
        .moe = moe_cfg,
        .linear_attn = linear_attn,
        .mla = mla_cfg,
        .ssm = ssm_cfg,
        .layer_types = layer_types,
        .no_rope_layers = no_rope_layers,
        .norm_add_one = norm_add_one,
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
        .model_type = mtype,
    };
}
