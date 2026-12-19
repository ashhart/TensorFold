//! Dynamic Mistral 5 / NemoChonk params.json / config.json parser (zero hardcoded Nano-95B dims).
const std = @import("std");
const config = @import("config.zig");
const ModelConfig = config.ModelConfig;
const addEos = config.addEos;
const asF64 = config.asF64;
const getUsizeOr = config.getUsizeOr;
const max_layers = config.max_layers;

fn parseHybridLayerChar(ch: u8) ?config.LayerKind {
    return switch (ch) {
        'A', 'F', 'D' => .full,
        'G', 'L', 'M' => .linear,
        else => null,
    };
}

pub fn matches(tc: std.json.ObjectMap) bool {
    if (tc.get("model_type")) |mv| {
        if (mv == .string and (std.mem.eql(u8, mv.string, "nemochonk") or
            std.mem.eql(u8, mv.string, "mistral5") or
            std.mem.eql(u8, mv.string, "mistral_next"))) return true;
    }
    return tc.get("num_hidden_layers") == null and tc.get("n_layers") != null and tc.get("dim") != null;
}

pub fn parse(tc: std.json.ObjectMap) !ModelConfig {
    const num_layers = getUsizeOr(tc, "n_layers", getUsizeOr(tc, "num_hidden_layers", 0));
    const hidden_size = getUsizeOr(tc, "dim", getUsizeOr(tc, "hidden_size", 0));
    const num_heads = getUsizeOr(tc, "n_heads", getUsizeOr(tc, "num_attention_heads", 0));
    const vocab_size = getUsizeOr(tc, "vocab_size", 0);
    if (num_layers == 0 or hidden_size == 0 or num_heads == 0 or vocab_size == 0) return error.InvalidConfig;
    if (num_layers > max_layers) return error.TooManyLayers;

    const head_dim = getUsizeOr(tc, "head_dim", hidden_size / num_heads);
    const kv_heads = getUsizeOr(tc, "n_kv_heads", getUsizeOr(tc, "num_key_value_heads", 1));
    const rms_eps: f32 = if (tc.get("norm_eps")) |v| @floatCast(asF64(v)) else if (tc.get("rms_norm_eps")) |v| @floatCast(asF64(v)) else 1e-5;
    const rope_theta: f64 = if (tc.get("rope_theta")) |v| asF64(v) else 1_000_000.0;

    var cfg = ModelConfig{
        .arch = .nemochonk,
        .hidden_size = hidden_size,
        .intermediate_size = getUsizeOr(tc, "hidden_dim", getUsizeOr(tc, "intermediate_size", hidden_size * 4)),
        .num_layers = num_layers,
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
        .nc_num_residuals = getUsizeOr(tc, "num_residuals", 1),
        .num_nextn_predict_layers = getUsizeOr(tc, "num_mtp_heads", 0),
        .nc_dsa_topk = getUsizeOr(tc, "dsa_topk", 2048),
        .nc_dsa_ix_heads = getUsizeOr(tc, "dsa_index_heads", 4),
    };

    if (tc.get("moe")) |mv| {
        if (mv == .object) {
            const mo = mv.object;
            cfg.n_routed_experts = getUsizeOr(mo, "num_experts", 0);
            cfg.num_experts_per_tok = getUsizeOr(mo, "num_experts_per_tok", getUsizeOr(mo, "topk", 0));
            cfg.moe_intermediate_size = getUsizeOr(mo, "expert_hidden_dim", 0);
            cfg.nc_expert_latent_dim = getUsizeOr(mo, "expert_latent_dim", 0);
            cfg.moe_shared_intermediate_size = getUsizeOr(mo, "shared_expert_hidden_dim", 0);
            cfg.has_shared_expert = cfg.moe_shared_intermediate_size > 0;
            if (cfg.n_routed_experts > 0) cfg.moe_style = .swiglu_softmax;
        }
    }
    if (tc.get("gdp")) |gv| {
        if (gv == .object) {
            const go = gv.object;
            cfg.gdn_k_heads = getUsizeOr(go, "num_heads", 0);
            cfg.gdn_v_heads = getUsizeOr(go, "num_heads", 0);
            cfg.gdn_k_dim = getUsizeOr(go, "qk_dim", 128);
            cfg.gdn_v_dim = getUsizeOr(go, "v_dim", 64);
            cfg.conv_kernel = getUsizeOr(go, "conv_kernel", 4);
            cfg.nc_gdp_qk_dim = cfg.gdn_k_dim;
            cfg.nc_gdp_v_dim = cfg.gdn_v_dim;
            cfg.nc_gdp_heads = cfg.gdn_k_heads;
            cfg.nc_gdp_householder = getUsizeOr(go, "rank", getUsizeOr(go, "householder", 3));
        }
    }
    if (tc.get("hybrid_layer_pattern")) |pv| {
        if (pv != .string or pv.string.len == 0) return error.InvalidConfig;
        for (pv.string) |ch| {
            if (parseHybridLayerChar(ch) == null) return error.InvalidConfig;
        }
        for (0..num_layers) |i| {
            const ch = pv.string[i % pv.string.len];
            cfg.layer_kinds[i] = parseHybridLayerChar(ch).?;
        }
    }
    addEos(&cfg, 2); // Tekken </s>
    return cfg;
}
