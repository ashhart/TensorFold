//! Dynamic Mistral 5 / NemoChonk params.json / config.json parser and official sampling defaults.
const std = @import("std");
const config = @import("config.zig");
const ModelConfig = config.ModelConfig;
const addEos = config.addEos;
const max_layers = config.max_layers;

pub const default_temperature: f32 = 1.0;
pub const default_top_p: f32 = 1.0;
pub const default_min_p: f32 = 0.005;

pub const SamplingDefaults = struct {
    temperature: f32,
    top_p: f32,
    min_p: f32,
};

pub fn isValidMinP(v: f32) bool {
    return std.math.isFinite(v) and v >= 0.0 and v <= 1.0;
}

/// Official Mistral 5 model-card sampling defaults (temperature=1.0, top_p=1.0, min_p=0.005).
pub fn samplingDefaults(arch: ?config.Arch) SamplingDefaults {
    if (arch == .nemochonk) {
        return .{
            .temperature = default_temperature,
            .top_p = default_top_p,
            .min_p = default_min_p,
        };
    }
    return .{ .temperature = 0.0, .top_p = 1.0, .min_p = 0.0 };
}

pub fn defaultMinP(arch: ?config.Arch) f32 {
    return samplingDefaults(arch).min_p;
}

/// Resolve request `min_p`, falling back to Mistral 5's official 0.005 when unset or null.
pub fn resolveMinP(arch: ?config.Arch, obj: std.json.ObjectMap) f32 {
    const fallback = defaultMinP(arch);
    const v = obj.get("min_p") orelse return fallback;
    const raw: f32 = switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        .null => return fallback,
        else => return fallback,
    };
    return if (isValidMinP(raw)) raw else fallback;
}

fn parseHybridLayerChar(ch: u8) ?config.LayerKind {
    return switch (ch) {
        'A', 'F', 'D' => .full,
        'G', 'L', 'M' => .linear,
        else => null,
    };
}

fn isSublayerPattern(pattern: []const u8) bool {
    for (pattern) |ch| {
        if (ch == '*' or ch == '-' or ch == 'E') return true;
    }
    return false;
}

fn parsePositiveF64(obj: std.json.ObjectMap, key: []const u8, fallback: f64) !f64 {
    const v = obj.get(key) orelse return fallback;
    const x: f64 = switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return error.InvalidConfig,
    };
    if (!std.math.isFinite(x) or x <= 0.0) return error.InvalidConfig;
    return x;
}

fn parseOptUsize(obj: std.json.ObjectMap, key: []const u8, fallback: usize) !usize {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i < 0) error.InvalidConfig else std.math.cast(usize, i) orelse error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

fn requireOptObject(obj: std.json.ObjectMap, key: []const u8) !?std.json.ObjectMap {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .object => |o| o,
        .null => null,
        else => error.InvalidConfig,
    };
}

pub fn matches(tc: std.json.ObjectMap) bool {
    if (tc.get("model_type")) |mv| {
        if (mv == .string and (std.mem.eql(u8, mv.string, "nemochonk") or
            std.mem.eql(u8, mv.string, "mistral5") or
            std.mem.eql(u8, mv.string, "mistral_5") or
            std.mem.eql(u8, mv.string, "mistral_next") or
            std.mem.eql(u8, mv.string, "mistral_large5") or
            std.mem.eql(u8, mv.string, "mistral5_flash"))) return true;
    }
    if (tc.get("hybrid_layer_pattern")) |hp| {
        if (hp != .null) {
            if (tc.get("gdp")) |gp| if (gp != .null) return true;
        }
    }
    return tc.get("num_hidden_layers") == null and tc.get("n_layers") != null and tc.get("dim") != null;
}

fn applySublayerPattern(cfg: *ModelConfig, pattern: []const u8, sublayers: usize) !void {
    if (pattern.len == 0 or pattern.len != sublayers) return error.InvalidConfig;
    var nb: usize = 0;
    var last_had_ffn = false;
    for (pattern) |ch| {
        switch (ch) {
            'M', '*' => {
                if (nb >= max_layers) return error.TooManyLayers;
                cfg.layer_kinds[nb] = if (ch == 'M') .linear else .full;
                cfg.layer_is_moe[nb] = false;
                nb += 1;
                last_had_ffn = false;
            },
            '-', 'E' => {
                if (nb == 0 or last_had_ffn) return error.InvalidConfig;
                cfg.layer_is_moe[nb - 1] = (ch == 'E');
                last_had_ffn = true;
            },
            else => return error.InvalidConfig,
        }
    }
    if (nb == 0) return error.InvalidConfig;
    cfg.num_layers = nb;
}

pub fn parse(tc: std.json.ObjectMap) !ModelConfig {
    const raw_layers = if (tc.get("n_layers") != null)
        try parseOptUsize(tc, "n_layers", 0)
    else
        try parseOptUsize(tc, "num_hidden_layers", 0);
    const hidden_size = if (tc.get("dim") != null)
        try parseOptUsize(tc, "dim", 0)
    else
        try parseOptUsize(tc, "hidden_size", 0);
    const num_heads = if (tc.get("n_heads") != null)
        try parseOptUsize(tc, "n_heads", 0)
    else
        try parseOptUsize(tc, "num_attention_heads", 0);
    const vocab_size = try parseOptUsize(tc, "vocab_size", 0);
    if (raw_layers == 0 or hidden_size == 0 or num_heads == 0 or vocab_size == 0) return error.InvalidConfig;

    const head_dim = try parseOptUsize(tc, "head_dim", hidden_size / num_heads);
    const kv_heads = if (tc.get("n_kv_heads") != null)
        try parseOptUsize(tc, "n_kv_heads", 0)
    else if (tc.get("num_key_value_heads") != null)
        try parseOptUsize(tc, "num_key_value_heads", 0)
    else
        1;
    if (head_dim == 0 or kv_heads == 0 or num_heads % kv_heads != 0) return error.InvalidConfig;

    const inter_size = if (tc.get("hidden_dim") != null)
        try parseOptUsize(tc, "hidden_dim", 0)
    else if (tc.get("intermediate_size") != null)
        try parseOptUsize(tc, "intermediate_size", 0)
    else
        std.math.mul(usize, hidden_size, 4) catch return error.InvalidConfig;
    if (inter_size == 0) return error.InvalidConfig;

    const rms_eps_f64 = if (tc.get("norm_eps") != null)
        try parsePositiveF64(tc, "norm_eps", 1e-5)
    else
        try parsePositiveF64(tc, "rms_norm_eps", 1e-5);
    const rms_eps: f32 = @floatCast(rms_eps_f64);
    if (!std.math.isFinite(rms_eps) or rms_eps <= 0.0) return error.InvalidConfig;
    const rope_theta = try parsePositiveF64(tc, "rope_theta", 1_000_000.0);

    var num_residuals = try parseOptUsize(tc, "num_residuals", 1);
    if (try requireOptObject(tc, "residual")) |ro| {
        if (try requireOptObject(ro, "wide_residual")) |wo| {
            num_residuals = try parseOptUsize(wo, "num_residuals", num_residuals);
        }
    }
    if (num_residuals == 0) return error.InvalidConfig;

    var dsa_topk = try parseOptUsize(tc, "dsa_topk", 2048);
    var dsa_ix_heads = try parseOptUsize(tc, "dsa_index_heads", 4);
    if (try requireOptObject(tc, "dsa")) |do| {
        dsa_topk = try parseOptUsize(do, "topk", dsa_topk);
        dsa_ix_heads = try parseOptUsize(do, "n_heads", dsa_ix_heads);
    }

    var mtp_heads = try parseOptUsize(tc, "num_mtp_heads", 0);
    if (try requireOptObject(tc, "mtp")) |mtpo| {
        const depth = try parseOptUsize(mtpo, "depth", 0);
        const layers = try parseOptUsize(mtpo, "n_layers", 0);
        mtp_heads = if (depth > 0) depth else layers;
    }

    var cfg = ModelConfig{
        .arch = .nemochonk,
        .hidden_size = hidden_size,
        .intermediate_size = inter_size,
        .num_layers = 0,
        .num_heads = num_heads,
        .num_kv_heads = kv_heads,
        .head_dim = head_dim,
        .vocab_size = vocab_size,
        .rms_eps = rms_eps,
        .rope_theta = rope_theta,
        .rope_dims = head_dim,
        .has_qk_norm = true,
        .attn_output_gate = false,
        .bos_token_id = 1,
        .nc_num_residuals = num_residuals,
        .num_nextn_predict_layers = mtp_heads,
        .nc_dsa_topk = dsa_topk,
        .nc_dsa_ix_heads = dsa_ix_heads,
    };

    if (try requireOptObject(tc, "moe")) |mo| {
        cfg.n_routed_experts = try parseOptUsize(mo, "num_experts", 0);
        cfg.num_experts_per_tok = try parseOptUsize(mo, "num_experts_per_tok", try parseOptUsize(mo, "topk", 0));
        cfg.moe_intermediate_size = try parseOptUsize(mo, "expert_hidden_dim", 0);
        cfg.nc_expert_latent_dim = try parseOptUsize(mo, "expert_latent_dim", 0);
        cfg.moe_shared_intermediate_size = try parseOptUsize(mo, "shared_expert_hidden_dim", 0);
        const num_shared = try parseOptUsize(mo, "num_shared_experts", 0);
        cfg.has_shared_expert = cfg.moe_shared_intermediate_size > 0 or num_shared > 0;
        if (mo.get("routed_scale") != null) {
            const rs: f32 = @floatCast(try parsePositiveF64(mo, "routed_scale", 1.0));
            if (!std.math.isFinite(rs) or rs <= 0.0) return error.InvalidConfig;
            cfg.routed_scaling_factor = rs;
        }
        if (cfg.n_routed_experts > 0) {
            if (cfg.num_experts_per_tok == 0 or cfg.num_experts_per_tok > cfg.n_routed_experts) {
                return error.InvalidConfig;
            }
            cfg.moe_style = .swiglu_softmax;
        }
    }

    if (try requireOptObject(tc, "gdp")) |go| {
        const k_heads = try parseOptUsize(go, "n_qk_heads", try parseOptUsize(go, "num_heads", 0));
        const v_heads = try parseOptUsize(go, "n_v_heads", k_heads);
        const qk_dim = try parseOptUsize(go, "qk_head_dim", try parseOptUsize(go, "qk_dim", 128));
        const v_dim = try parseOptUsize(go, "v_head_dim", try parseOptUsize(go, "v_dim", 64));
        const conv_k = try parseOptUsize(go, "conv_kernel_size", try parseOptUsize(go, "conv_kernel", 4));
        const hh = try parseOptUsize(go, "num_householder", try parseOptUsize(go, "rank", try parseOptUsize(go, "householder", 3)));
        if (k_heads == 0 or v_heads != k_heads or qk_dim == 0 or v_dim == 0 or conv_k == 0 or hh == 0) {
            return error.InvalidConfig;
        }
        cfg.gdn_k_heads = k_heads;
        cfg.gdn_v_heads = v_heads;
        cfg.gdn_k_dim = qk_dim;
        cfg.gdn_v_dim = v_dim;
        cfg.conv_kernel = conv_k;
        cfg.nc_gdp_qk_dim = qk_dim;
        cfg.nc_gdp_v_dim = v_dim;
        cfg.nc_gdp_heads = k_heads;
        cfg.nc_gdp_householder = hh;
    }

    if (tc.get("hybrid_layer_pattern")) |pv| {
        if (pv != .string or pv.string.len == 0) return error.InvalidConfig;
        if (isSublayerPattern(pv.string)) {
            try applySublayerPattern(&cfg, pv.string, raw_layers);
        } else {
            if (raw_layers > max_layers) return error.TooManyLayers;
            for (pv.string) |ch| {
                if (parseHybridLayerChar(ch) == null) return error.InvalidConfig;
            }
            cfg.num_layers = raw_layers;
            for (0..raw_layers) |i| {
                cfg.layer_kinds[i] = parseHybridLayerChar(pv.string[i % pv.string.len]).?;
            }
        }
    } else {
        if (raw_layers > max_layers) return error.TooManyLayers;
        cfg.num_layers = raw_layers;
    }

    addEos(&cfg, 2); // Tekken </s>
    return cfg;
}
