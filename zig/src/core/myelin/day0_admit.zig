//! Day-0 Universal Admission: admits decoder-only architectures while failing closed on unimplemented ones.
const std = @import("std");
const cfg = @import("day0_admit_config.zig");
const af = @import("day0_admit_frontier.zig");
const tens = @import("day0_admit_tensors.zig");
const Allocator = std.mem.Allocator;

pub const max_head_dim = cfg.max_head_dim;
pub const attention_threads = cfg.attention_threads;
pub const max_experts = cfg.max_experts;
pub const max_top_k = cfg.max_top_k;
pub const Act = cfg.Act;
pub const RopeKind = cfg.RopeKind;
pub const Rope = cfg.Rope;
pub const LayerKind = cfg.LayerKind;
pub const LinearAttn = cfg.LinearAttn;
pub const DsaConfig = cfg.DsaConfig;
pub const MlaConfig = cfg.MlaConfig;
pub const SsmConfig = cfg.SsmConfig;
pub const Quant = cfg.Quant;
pub const Moe = cfg.Moe;
pub const Config = cfg.Config;
pub const Dtype = cfg.Dtype;
pub const dtypeOf = cfg.dtypeOf;
pub const isFloat = cfg.isFloat;
pub const isIgnoredTensor = tens.isIgnoredTensor;
pub const canonicalName = tens.canonicalName;
pub const Shape = tens.Shape;
pub const tensor = tens.tensor;
pub const biases = tens.biases;

/// Architecture keys that represent genuinely unimplemented model families (fail closed by name).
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

/// Checks a config object for unimplemented architecture keys; returns true if refused.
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

/// The admitted config, or null with `why` naming the first key, value or limit Day-0 does not implement.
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

    // Multimodal unwrapping: unwrap text_config while inheriting top-level metadata/quantization when absent.
    const tc: std.json.ObjectMap = if (root.get("text_config")) |tv| blk: {
        if (tv != .object) return cfg.refuse(Config, a, "text_config", "a JSON object", why);
        if (try checkForbidden(a, tv.object, why)) return null;
        break :blk tv.object;
    } else root;

    const mtype_raw = cfg.getStr(tc, "model_type") orelse cfg.getStr(root, "model_type") orelse "";
    const mtype = if (mtype_raw.len > 0) try a.dupe(u8, mtype_raw) else "";

    const hidden = try cfg.need(a, tc, "hidden_size", why) orelse return null;
    const layers = try cfg.need(a, tc, "num_hidden_layers", why) orelse return null;
    const heads = try cfg.need(a, tc, "num_attention_heads", why) orelse return null;
    const kv_heads = if (tc.get("num_key_value_heads")) |v| blk: {
        if (v == .null) break :blk heads;
        break :blk try cfg.need(a, tc, "num_key_value_heads", why) orelse return null;
    } else heads;
    const vocab = try cfg.needEither(a, tc, root, "vocab_size", why) orelse return null;
    const max_pos = try cfg.needEither(a, tc, root, "max_position_embeddings", why) orelse return null;

    // intermediate_size may be omitted in pure-MoE configs that only specify moe_intermediate_size.
    const intermediate: u32 = if (tc.get("intermediate_size")) |v| blk: {
        if (v != .null) break :blk try cfg.need(a, tc, "intermediate_size", why) orelse return null;
        break :blk try cfg.need(a, tc, "moe_intermediate_size", why) orelse return null;
    } else if (tc.get("moe_intermediate_size") != null)
        try cfg.need(a, tc, "moe_intermediate_size", why) orelse return null
    else
        return cfg.missing(Config, a, "intermediate_size", why);

    const mla_cfg = try af.parseMla(a, tc, why);
    if (why.*.len > 0) return null;
    const ssm_cfg = try af.parseSsm(a, tc, hidden, why);
    if (why.*.len > 0) return null;

    const head_dim: u32 = if (tc.get("head_dim")) |v| blk: {
        if (v != .null) break :blk try cfg.need(a, tc, "head_dim", why) orelse return null;
        if (mla_cfg) |m| break :blk m.qkHeadDim();
        if (hidden % heads == 0) break :blk hidden / heads;
        why.* = "head_dim is null and hidden_size is not a multiple of num_attention_heads";
        return null;
    } else if (mla_cfg) |m| m.qkHeadDim() else if (hidden % heads == 0) hidden / heads else {
        why.* = "head_dim is absent and hidden_size is not a multiple of num_attention_heads";
        return null;
    };

    if (head_dim > max_head_dim or head_dim % 2 != 0 or hidden < 64 or heads % kv_heads != 0) {
        why.* = try std.fmt.allocPrint(a, "Day-0 serves an even head_dim up to {d}, hidden_size from 64 and whole query groups (head_dim {d}, {d} heads, {d} key/value heads)", .{ max_head_dim, head_dim, heads, kv_heads });
        return null;
    }

    const eps: f32 = if (tc.get("rms_norm_eps")) |v| blk: {
        if (v != .null) break :blk try cfg.needF(a, tc, "rms_norm_eps", why) orelse return null;
        if (tc.get("layer_norm_eps") != null) break :blk try cfg.needF(a, tc, "layer_norm_eps", why) orelse return null;
        return cfg.missing(Config, a, "rms_norm_eps", why);
    } else if (tc.get("layer_norm_eps") != null)
        try cfg.needF(a, tc, "layer_norm_eps", why) orelse return null
    else
        return cfg.missing(Config, a, "rms_norm_eps", why);

    const act = try cfg.parseAct(a, tc, mtype, why) orelse return null;

    // HF PretrainedConfig defaults tie_word_embeddings=true; loader prefers explicit lm_head if present.
    var tie_embeddings = true;
    if (tc.get("tie_word_embeddings") orelse root.get("tie_word_embeddings")) |tv| {
        if (tv != .null) {
            if (tv != .bool) return cfg.refuse(Config, a, "tie_word_embeddings", "true or false", why);
            tie_embeddings = tv.bool;
        }
    }

    for ([_][]const u8{ "torch_dtype", "dtype" }) |key| {
        if (tc.get(key) orelse root.get(key)) |v| {
            if (v == .null) continue;
            if (v != .string or !cfg.oneOf(v.string, &.{ "bfloat16", "float16", "float32", "auto" })) {
                return cfg.refuse(Config, a, key, "\"bfloat16\", \"float16\", or \"float32\"", why);
            }
        }
    }
    // pretraining_tp is a legacy training-time TP hint that does not change inference layouts or math.

    const rope_res = try cfg.parseRope(a, tc, head_dim, why) orelse return null;

    var quant_cfg: ?Quant = null;
    for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
        if (tc.get(key) orelse root.get(key)) |qv| {
            if (qv == .null) continue;
            const got = try cfg.parseQuant(a, key, qv, why) orelse return null;
            if (quant_cfg) |had| {
                if (had.bits != got.bits or had.group != got.group or had.is_fp8_block != got.is_fp8_block or had.block_rows != got.block_rows) {
                    return cfg.refuse(Config, a, key, "equal to quantization", why);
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

    const moe_cfg = try tens.parseMoe(a, tc, intermediate, why);
    if (why.*.len > 0) return null;

    // Sliding window & per-layer mixer types.
    const use_sw: bool = if (tc.get("use_sliding_window")) |v| (if (v == .bool) v.bool else true) else true;
    var sliding_window: u32 = 0;
    if (use_sw) {
        if (tc.get("sliding_window")) |v| {
            if (v != .null) {
                if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return cfg.refuse(Config, a, "sliding_window", "null or a positive integer", why);
                sliding_window = @intCast(v.integer);
            }
        }
    }
    var sw_pattern: u32 = 0;
    if (tc.get("sliding_window_pattern") orelse tc.get("_sliding_window_pattern")) |v| {
        if (v != .null) {
            if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return cfg.refuse(Config, a, "sliding_window_pattern", "a positive integer", why);
            sw_pattern = @intCast(v.integer);
        }
    }
    const max_window_layers: u32 = if (tc.get("max_window_layers")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0;

    const layer_types = try tens.parseLayerTypes(a, tc, layers, mtype, sliding_window, sw_pattern, max_window_layers, why) orelse return null;
    const no_rope_layers = try tens.parseNoRopeLayers(a, tc, layers, why) orelse return null;

    var has_linear = false;
    var has_mla_layer = false;
    var has_ssm_layer = false;
    for (layer_types) |lt| {
        if (lt == .linear_attention) has_linear = true;
        if (lt == .mla_attention) has_mla_layer = true;
        if (lt == .mamba_ssm) has_ssm_layer = true;
    }
    if (has_mla_layer and mla_cfg == null) return cfg.missing(Config, a, "kv_lora_rank", why);
    if (has_ssm_layer and ssm_cfg == null) return cfg.missing(Config, a, "ssm_state_size", why);
    const linear_attn: ?LinearAttn = if (has_linear or tc.get("linear_key_head_dim") != null)
        try tens.parseLinearAttn(a, tc, why) orelse return null
    else
        null;

    // Family-derived norm & scaling conventions (still overridable by explicit config keys or weight auto-detect).
    const is_gemma = std.mem.startsWith(u8, mtype, "gemma");
    const is_qwen35 = std.mem.startsWith(u8, mtype, "qwen3_5");
    const norm_add_one = is_gemma or is_qwen35;

    var scale_embeddings: f32 = if (is_gemma) @sqrt(@as(f32, @floatFromInt(hidden))) else 1.0;
    if (tc.get("embedding_multiplier")) |v| {
        if (v != .null) {
            const f = cfg.number(v) orelse return cfg.refuse(Config, a, "embedding_multiplier", "a number", why);
            if (!(f > 0) or !std.math.isFinite(f)) return cfg.refuse(Config, a, "embedding_multiplier", "a positive number", why);
            scale_embeddings = @floatCast(f);
        }
    }

    var residual_scale: f32 = 1.0;
    if (tc.get("residual_multiplier")) |v| {
        if (v != .null) {
            const f = cfg.number(v) orelse return cfg.refuse(Config, a, "residual_multiplier", "a number", why);
            if (!(f > 0) or !std.math.isFinite(f)) return cfg.refuse(Config, a, "residual_multiplier", "a positive number", why);
            residual_scale = @floatCast(f);
        }
    }

    var attn_scale: f32 = 0.0;
    if (tc.get("attention_multiplier")) |v| {
        if (v != .null) {
            const f = cfg.number(v) orelse return cfg.refuse(Config, a, "attention_multiplier", "a number", why);
            if (!(f > 0) or !std.math.isFinite(f)) return cfg.refuse(Config, a, "attention_multiplier", "a positive number", why);
            attn_scale = @floatCast(f);
        }
    } else if (tc.get("query_pre_attn_scalar")) |v| {
        if (v != .null) {
            const f = cfg.number(v) orelse return cfg.refuse(Config, a, "query_pre_attn_scalar", "a number", why);
            if (!(f > 0) or !std.math.isFinite(f)) return cfg.refuse(Config, a, "query_pre_attn_scalar", "a positive number", why);
            attn_scale = @floatCast(1.0 / @sqrt(f));
        }
    }

    const attn_softcap = try cfg.optPositiveF(a, tc, "attn_logit_softcapping", 0.0, why) orelse return null;
    const final_softcap = try cfg.optPositiveF(a, tc, "final_logit_softcapping", 0.0, why) orelse return null;
    const logits_scaling = try cfg.optPositiveF(a, tc, "logits_scaling", 1.0, why) orelse return null;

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
