//! Fail-closed Ling-3.2-Flash config parser, MTP layer detector, and overflow-safe KV estimator.
const std = @import("std");

pub const MAX_HIDDEN_LAYERS: u32 = 256;
pub const MAX_MTP_LAYERS: u32 = 16;
pub const MAX_EXPERTS: u32 = 512;
pub const MAX_TOP_K: u32 = 31;
pub const MAX_GROUPS: u32 = 32;
pub const MAX_POSITION_EMBEDDINGS: u32 = 1_048_576;
pub const MAX_HEAD_DIM: u32 = 512;
pub const MAX_NUM_HEADS: u32 = 256;
pub const MAX_VOCAB_SIZE: u32 = 1_048_576;
pub const MAX_ROPE_FACTOR: f64 = 64.0;

pub const ConfigError = error{
    InvalidJson,
    RootNotObject,
    MissingRequiredField,
    InvalidFieldType,
    IntegerOverflow,
    UnsupportedModelType,
    InvalidArchitecture,
    InvalidMoEConfig,
    BadRopeConfig,
    UnsupportedRopeType,
    InvalidRopeParameters,
    InvalidMtpConfig,
    InvalidResidencyRequest,
    EstimateOverflow,
    OutOfMemory,
};

pub const ModelType = enum {
    bailing_moe_v3_vl,
    bailing_moe_v2,
    bailing_hybrid,
};

pub const RopeScalingKind = enum {
    default,
    yarn,
    ntk,
};

/// Validated partial-RoPE and 1M long-context YaRN/NTK schedule parameters.
pub const RopeScheduleConfig = struct {
    kind: RopeScalingKind = .default,
    rope_theta: f64,
    partial_rotary_factor: f64,
    rotary_dim: u32,
    factor: f64 = 1.0,
    original_max_position_embeddings: u32,
    beta_fast: f64 = 32.0,
    beta_slow: f64 = 1.0,
    mscale: f64 = 1.0,
    mscale_all_dim: f64 = 0.0,
    attention_factor_override: ?f64 = null,
};

/// Validated Ling-3.2-Flash text/MoE architecture configuration with MTP metadata.
pub const LingConfig = struct {
    model_type: ModelType,
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    first_k_dense_replace: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    num_experts: u32,
    num_experts_per_tok: u32,
    n_group: u32,
    topk_group: u32,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    use_expert_bias: bool,
    num_shared_experts: u32,
    moe_intermediate_size: u32,
    intermediate_size: u32,
    max_position_embeddings: u32,
    num_nextn_predict_layers: u32,
    rope: RopeScheduleConfig,

    pub fn hasMtp(self: LingConfig) bool {
        return self.num_nextn_predict_layers > 0;
    }

    pub fn totalLayersWithMtp(self: LingConfig) u32 {
        return self.num_hidden_layers + self.num_nextn_predict_layers;
    }

    pub fn isMoeLayer(self: LingConfig, layer_idx: u32) bool {
        return layer_idx >= self.first_k_dense_replace and layer_idx < self.totalLayersWithMtp();
    }

    pub fn isMtpLayer(self: LingConfig, layer_idx: u32) bool {
        return layer_idx >= self.num_hidden_layers and layer_idx < self.totalLayersWithMtp();
    }

    pub fn moeLayerCount(self: LingConfig) u32 {
        return self.num_hidden_layers - self.first_k_dense_replace;
    }

    pub fn groupSize(self: LingConfig) u32 {
        return self.num_experts / self.n_group;
    }
};

/// Request parameters for overflow-safe KV cache and residency estimation.
pub const ResidencyReq = struct {
    seq_len: u32,
    batch_size: u32 = 1,
    kv_elem_bytes: u32 = 2,
    include_mtp_kv: bool = true,
    weight_bytes: u64 = 0,
    ram_budget_bytes: u64 = 0,
};

/// Overflow-checked KV cache and total memory residency estimate.
pub const KvResidencyEstimate = struct {
    kv_layers: u32,
    bytes_per_token_per_layer: u64,
    bytes_per_token_all_layers: u64,
    total_kv_bytes: u64,
    total_resident_bytes: u64,
    fits_budget: bool,
};

/// Parses and validates a Ling-3.2-Flash JSON config (flat or VL nested text_config) fail-closed.
pub fn parseConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) ConfigError!LingConfig {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidJson,
        };
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.RootNotObject;
    const root_obj = parsed.value.object;
    const model_type = try parseModelType(root_obj);

    const text_obj = try resolveTextObject(root_obj);

    const vocab_size = try reqU32(text_obj, "vocab_size", 1, MAX_VOCAB_SIZE);
    const hidden_size = try reqU32(text_obj, "hidden_size", 64, 65536);
    const num_hidden_layers = try reqU32(text_obj, "num_hidden_layers", 1, MAX_HIDDEN_LAYERS);
    const first_k_dense = try optU32(text_obj, "first_k_dense_replace", 0, 0, num_hidden_layers);
    const num_attn_heads = try reqU32(text_obj, "num_attention_heads", 1, MAX_NUM_HEADS);
    const num_kv_heads = try optU32(text_obj, "num_key_value_heads", num_attn_heads, 1, num_attn_heads);
    if (num_attn_heads % num_kv_heads != 0) return error.InvalidArchitecture;

    const default_head_dim = hidden_size / num_attn_heads;
    const head_dim = if (text_obj.get("head_dim")) |v| blk: {
        if (v == .null) return error.InvalidFieldType;
        break :blk try parseU32Value(v, 2, MAX_HEAD_DIM);
    } else blk: {
        if (hidden_size % num_attn_heads != 0) return error.InvalidArchitecture;
        if (default_head_dim < 2 or default_head_dim > MAX_HEAD_DIM) return error.InvalidArchitecture;
        break :blk default_head_dim;
    };
    if (head_dim % 2 != 0) return error.InvalidArchitecture;

    const num_experts = try reqU32Alias(text_obj, "num_experts", "num_routed_experts", 1, MAX_EXPERTS);
    const num_experts_per_tok = try reqU32(text_obj, "num_experts_per_tok", 1, MAX_TOP_K);
    if (num_experts_per_tok > num_experts) return error.InvalidMoEConfig;

    const n_group = try optU32(text_obj, "n_group", 1, 1, MAX_GROUPS);
    const topk_group = try optU32(text_obj, "topk_group", 1, 1, n_group);
    if (num_experts % n_group != 0) return error.InvalidMoEConfig;
    const gs = num_experts / n_group;
    if (n_group > 1 and gs < 2) return error.InvalidMoEConfig;
    const kept_capacity = std.math.mul(u32, topk_group, gs) catch return error.InvalidMoEConfig;
    if (num_experts_per_tok > kept_capacity) return error.InvalidMoEConfig;

    const routed_scale_f64 = try optF64(text_obj, "routed_scaling_factor", 1.0);
    if (!std.math.isFinite(routed_scale_f64) or routed_scale_f64 <= 0.0 or
        routed_scale_f64 > @as(f64, std.math.floatMax(f32)))
    {
        return error.InvalidMoEConfig;
    }
    const routed_scale: f32 = @floatCast(routed_scale_f64);
    if (!std.math.isFinite(routed_scale) or routed_scale <= 0.0) return error.InvalidMoEConfig;

    const norm_topk_prob = try optBool(text_obj, "norm_topk_prob", true);
    const use_expert_bias = try optBool(text_obj, "moe_router_enable_expert_bias", true);
    const num_shared = try optU32(text_obj, "num_shared_experts", 0, 0, 16);
    const inter_size = try reqU32(text_obj, "intermediate_size", 1, 262144);
    const moe_inter = if (text_obj.get("moe_intermediate_size")) |v|
        try parseU32Value(v, 1, 65536)
    else blk: {
        if (inter_size > 65536) return error.InvalidMoEConfig;
        break :blk inter_size;
    };
    const max_pos = try reqU32(text_obj, "max_position_embeddings", 1, MAX_POSITION_EMBEDDINGS);

    const mtp_layers = try parseMtpCount(root_obj, text_obj);
    _ = std.math.add(u32, num_hidden_layers, mtp_layers) catch return error.InvalidMtpConfig;

    const rope = try parseRopeSchedule(text_obj, head_dim, max_pos);

    return .{
        .model_type = model_type,
        .vocab_size = vocab_size,
        .hidden_size = hidden_size,
        .num_hidden_layers = num_hidden_layers,
        .first_k_dense_replace = first_k_dense,
        .num_attention_heads = num_attn_heads,
        .num_key_value_heads = num_kv_heads,
        .head_dim = head_dim,
        .num_experts = num_experts,
        .num_experts_per_tok = num_experts_per_tok,
        .n_group = n_group,
        .topk_group = topk_group,
        .routed_scaling_factor = routed_scale,
        .norm_topk_prob = norm_topk_prob,
        .use_expert_bias = use_expert_bias,
        .num_shared_experts = num_shared,
        .moe_intermediate_size = moe_inter,
        .intermediate_size = inter_size,
        .max_position_embeddings = max_pos,
        .num_nextn_predict_layers = mtp_layers,
        .rope = rope,
    };
}

/// Computes overflow-safe KV cache and total memory residency requirements for a LingConfig.
pub fn estimateKvResidency(cfg: LingConfig, req: ResidencyReq) ConfigError!KvResidencyEstimate {
    if (req.seq_len == 0 or req.seq_len > cfg.max_position_embeddings) {
        return error.InvalidResidencyRequest;
    }
    if (req.batch_size == 0) return error.InvalidResidencyRequest;
    if (req.kv_elem_bytes != 1 and req.kv_elem_bytes != 2 and req.kv_elem_bytes != 4) {
        return error.InvalidResidencyRequest;
    }

    const kv_layers = if (req.include_mtp_kv)
        std.math.add(u32, cfg.num_hidden_layers, cfg.num_nextn_predict_layers) catch {
            return error.EstimateOverflow;
        }
    else
        cfg.num_hidden_layers;
    const kv_heads_64: u64 = cfg.num_key_value_heads;
    const hd_64: u64 = cfg.head_dim;
    const eb_64: u64 = req.kv_elem_bytes;

    const kv_pair_elems = std.math.mul(u64, 2, kv_heads_64) catch return error.EstimateOverflow;
    const layer_elems = std.math.mul(u64, kv_pair_elems, hd_64) catch return error.EstimateOverflow;
    const bytes_per_tok_layer = std.math.mul(u64, layer_elems, eb_64) catch return error.EstimateOverflow;
    const bytes_per_tok_all = std.math.mul(u64, bytes_per_tok_layer, @as(u64, kv_layers)) catch {
        return error.EstimateOverflow;
    };
    const tok_total = std.math.mul(u64, @as(u64, req.seq_len), @as(u64, req.batch_size)) catch {
        return error.EstimateOverflow;
    };
    const total_kv = std.math.mul(u64, bytes_per_tok_all, tok_total) catch return error.EstimateOverflow;
    const total_res = std.math.add(u64, req.weight_bytes, total_kv) catch return error.EstimateOverflow;

    return .{
        .kv_layers = kv_layers,
        .bytes_per_token_per_layer = bytes_per_tok_layer,
        .bytes_per_token_all_layers = bytes_per_tok_all,
        .total_kv_bytes = total_kv,
        .total_resident_bytes = total_res,
        .fits_budget = req.ram_budget_bytes == 0 or total_res <= req.ram_budget_bytes,
    };
}

fn parseModelType(root_obj: std.json.ObjectMap) ConfigError!ModelType {
    const val = root_obj.get("model_type") orelse return error.MissingRequiredField;
    if (val != .string) return error.InvalidFieldType;
    if (std.mem.eql(u8, val.string, "bailing_moe_v3_vl")) return .bailing_moe_v3_vl;
    if (std.mem.eql(u8, val.string, "bailing_moe_v2")) return .bailing_moe_v2;
    if (std.mem.eql(u8, val.string, "bailing_hybrid")) return .bailing_hybrid;
    return error.UnsupportedModelType;
}

fn resolveTextObject(root_obj: std.json.ObjectMap) ConfigError!std.json.ObjectMap {
    const tc = root_obj.get("text_config") orelse return root_obj;
    return switch (tc) {
        .null => root_obj,
        .object => |o| o,
        else => error.InvalidFieldType,
    };
}

fn parseMtpCount(root_obj: std.json.ObjectMap, text_obj: std.json.ObjectMap) ConfigError!u32 {
    const keys = [_][]const u8{ "num_nextn_predict_layers", "mtp_num_hidden_layers" };
    for (keys) |k| {
        if (text_obj.get(k)) |v| {
            if (v == .null) return error.InvalidFieldType;
            return parseU32Value(v, 0, MAX_MTP_LAYERS) catch return error.InvalidMtpConfig;
        }
        if (root_obj.get(k)) |v| {
            if (v == .null) return error.InvalidFieldType;
            return parseU32Value(v, 0, MAX_MTP_LAYERS) catch return error.InvalidMtpConfig;
        }
    }
    return 0;
}

fn parseRopeSchedule(
    text_obj: std.json.ObjectMap,
    head_dim: u32,
    max_pos: u32,
) ConfigError!RopeScheduleConfig {
    const rope_params_opt = try optObject(text_obj, "rope_parameters");
    const rope_scaling_opt = try optObject(text_obj, "rope_scaling");
    const block_opt = rope_scaling_opt orelse rope_params_opt;

    const theta_val = pickRopeValue(rope_params_opt, rope_scaling_opt, text_obj, "rope_theta") orelse {
        return error.MissingRequiredField;
    };
    const rope_theta = try parseF64Value(theta_val);
    if (!std.math.isFinite(rope_theta) or rope_theta <= 1.0) return error.InvalidRopeParameters;

    const partial = if (pickRopeValue(rope_params_opt, rope_scaling_opt, text_obj, "partial_rotary_factor")) |v|
        try parseF64Value(v)
    else
        1.0;
    if (!std.math.isFinite(partial) or partial <= 0.0 or partial > 1.0) {
        return error.InvalidRopeParameters;
    }
    const rot_f = @as(f64, @floatFromInt(head_dim)) * partial;
    if (!std.math.isFinite(rot_f) or rot_f < 2.0 or rot_f > @as(f64, @floatFromInt(head_dim))) {
        return error.InvalidRopeParameters;
    }
    const rotary_dim: u32 = @intFromFloat(@floor(rot_f));
    if (rotary_dim < 2 or rotary_dim > head_dim or rotary_dim % 2 != 0) {
        return error.InvalidRopeParameters;
    }

    var kind: RopeScalingKind = .default;
    var factor: f64 = 1.0;
    var orig_max_pos: u32 = max_pos;
    var beta_fast: f64 = 32.0;
    var beta_slow: f64 = 1.0;
    var mscale: f64 = 1.0;
    var mscale_all_dim: f64 = 0.0;
    var attn_override: ?f64 = null;

    if (block_opt) |blk| {
        const type_val = blk.get("rope_type") orelse blk.get("type");
        if (type_val) |tv| {
            if (tv != .string) return error.BadRopeConfig;
            if (std.mem.eql(u8, tv.string, "default")) {
                kind = .default;
            } else if (std.mem.eql(u8, tv.string, "yarn")) {
                kind = .yarn;
            } else if (std.mem.eql(u8, tv.string, "ntk") or std.mem.eql(u8, tv.string, "dynamic_ntk")) {
                kind = .ntk;
            } else {
                return error.UnsupportedRopeType;
            }
        }
        if (blk.get("factor")) |fv| {
            factor = try parseF64Value(fv);
        }
        if (blk.get("original_max_position_embeddings")) |ov| {
            if (ov == .null) return error.BadRopeConfig;
            orig_max_pos = parseU32Value(ov, 1, max_pos) catch return error.InvalidRopeParameters;
        }
        if (blk.get("beta_fast")) |bf| beta_fast = try parseF64Value(bf);
        if (blk.get("beta_slow")) |bs| beta_slow = try parseF64Value(bs);
        if (blk.get("mscale")) |ms| mscale = try parseF64Value(ms);
        if (blk.get("mscale_all_dim")) |ma| mscale_all_dim = try parseF64Value(ma);
        if (blk.get("attention_factor")) |af| {
            if (af != .null) {
                const v = try parseF64Value(af);
                if (!std.math.isFinite(v) or v <= 0.0) return error.InvalidRopeParameters;
                attn_override = v;
            }
        }
    }

    if (!std.math.isFinite(factor) or factor < 1.0 or factor > MAX_ROPE_FACTOR) {
        return error.InvalidRopeParameters;
    }
    if (kind == .default and factor != 1.0) return error.InvalidRopeParameters;
    if (!std.math.isFinite(beta_fast) or !std.math.isFinite(beta_slow) or
        beta_slow <= 0.0 or beta_fast <= beta_slow)
    {
        return error.InvalidRopeParameters;
    }
    if (!std.math.isFinite(mscale) or mscale <= 0.0) return error.InvalidRopeParameters;
    if (!std.math.isFinite(mscale_all_dim) or mscale_all_dim < 0.0) return error.InvalidRopeParameters;

    return .{
        .kind = kind,
        .rope_theta = rope_theta,
        .partial_rotary_factor = partial,
        .rotary_dim = rotary_dim,
        .factor = factor,
        .original_max_position_embeddings = orig_max_pos,
        .beta_fast = beta_fast,
        .beta_slow = beta_slow,
        .mscale = mscale,
        .mscale_all_dim = mscale_all_dim,
        .attention_factor_override = attn_override,
    };
}

fn optObject(obj: std.json.ObjectMap, key: []const u8) ConfigError!?std.json.ObjectMap {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .null => null,
        .object => |o| o,
        else => error.BadRopeConfig,
    };
}

fn pickRopeValue(
    rope_params: ?std.json.ObjectMap,
    rope_scaling: ?std.json.ObjectMap,
    text_obj: std.json.ObjectMap,
    key: []const u8,
) ?std.json.Value {
    if (rope_params) |rp| if (rp.get(key)) |v| return v;
    if (rope_scaling) |rs| if (rs.get(key)) |v| return v;
    return text_obj.get(key);
}

fn parseU32Value(v: std.json.Value, min_val: u32, max_val: u32) ConfigError!u32 {
    return switch (v) {
        .integer => |i| {
            if (i < 0 or i > @as(i64, std.math.maxInt(u32))) return error.IntegerOverflow;
            const u: u32 = @intCast(i);
            if (u < min_val or u > max_val) return error.InvalidArchitecture;
            return u;
        },
        .number_string => error.IntegerOverflow,
        else => error.InvalidFieldType,
    };
}

fn parseF64Value(v: std.json.Value) ConfigError!f64 {
    return switch (v) {
        .integer => |i| @as(f64, @floatFromInt(i)),
        .float => |f| {
            if (!std.math.isFinite(f)) return error.InvalidRopeParameters;
            return f;
        },
        .number_string => |s| blk: {
            const parsed = std.fmt.parseFloat(f64, s) catch return error.InvalidFieldType;
            if (!std.math.isFinite(parsed)) return error.InvalidRopeParameters;
            break :blk parsed;
        },
        else => error.InvalidFieldType,
    };
}

fn reqU32(obj: std.json.ObjectMap, key: []const u8, min_val: u32, max_val: u32) ConfigError!u32 {
    const v = obj.get(key) orelse return error.MissingRequiredField;
    return parseU32Value(v, min_val, max_val);
}

fn reqU32Alias(
    obj: std.json.ObjectMap,
    primary: []const u8,
    alias: []const u8,
    min_val: u32,
    max_val: u32,
) ConfigError!u32 {
    if (obj.get(primary)) |v| return parseU32Value(v, min_val, max_val);
    if (obj.get(alias)) |v| return parseU32Value(v, min_val, max_val);
    return error.MissingRequiredField;
}

fn optU32(
    obj: std.json.ObjectMap,
    key: []const u8,
    default_val: u32,
    min_val: u32,
    max_val: u32,
) ConfigError!u32 {
    const v = obj.get(key) orelse return default_val;
    return parseU32Value(v, min_val, max_val);
}

fn optF64(obj: std.json.ObjectMap, key: []const u8, default_val: f64) ConfigError!f64 {
    const v = obj.get(key) orelse return default_val;
    return parseF64Value(v);
}

fn optBool(obj: std.json.ObjectMap, key: []const u8, default_val: bool) ConfigError!bool {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidFieldType,
    };
}
