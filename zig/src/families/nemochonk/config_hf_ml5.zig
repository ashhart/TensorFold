//! Hugging Face `config.json` parser for Mistral 5 (`mistral_large5`) checkpoints including per-layer MoE widths.
const std = @import("std");
const config = @import("config.zig");
const fields = @import("config_fields");
const cf = fields.Family(error.BadNemochonkConfig);

const Config = config.Config;
const MixerKind = config.MixerKind;
const FfnKind = config.FfnKind;

/// True when `bytes` is a HF `mistral_large5` `config.json` carrying `hybrid_layer_pattern`.
pub fn isMistralLarge5Config(bytes: []const u8) bool {
    return std.mem.indexOf(u8, bytes, "\"mistral_large5\"") != null and
        std.mem.indexOf(u8, bytes, "\"hybrid_layer_pattern\"") != null;
}

fn optU32(obj: std.json.ObjectMap, key: []const u8, default: u32) !u32 {
    return cf.optInt(u32, obj, key, .refused, .{}, default);
}

fn optF32(obj: std.json.ObjectMap, key: []const u8, default: f32) !f32 {
    return @floatCast(try cf.optFloat(obj, key, .absent, default));
}

fn optBool(obj: std.json.ObjectMap, key: []const u8, default: bool) !bool {
    return cf.optFlag(obj, key, .refused, default);
}

/// Parses HF `config.json` for `mistral_large5` into `config.Config`, including per-layer `moe_inter`.
pub fn parseHf(a: std.mem.Allocator, bytes: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadNemochonkConfig;
    const r = parsed.value.object;

    const pat_val = r.get("hybrid_layer_pattern") orelse return error.BadNemochonkConfig;
    if (pat_val != .string or pat_val.string.len == 0) return error.BadNemochonkConfig;
    const pattern = pat_val.string;

    var c = Config{};
    c.hidden = try optU32(r, "hidden_size", c.hidden);
    c.sublayers = @intCast(pattern.len);
    c.head_dim = try optU32(r, "head_dim", c.head_dim);
    c.dense_inter = try optU32(r, "intermediate_size", c.dense_inter);
    c.attn_heads = try optU32(r, "num_attention_heads", c.attn_heads);
    c.kv_heads = try optU32(r, "num_key_value_heads", c.kv_heads);
    c.norm_eps = try optF32(r, "rms_norm_eps", c.norm_eps);
    c.vocab = try optU32(r, "vocab_size", c.vocab);
    c.max_pos = try optU32(r, "max_position_embeddings", c.max_pos);
    c.clamp_scale = try optF32(r, "activation_tanh_clamp_scale", c.clamp_scale);

    // Wide residual
    c.num_residuals = try optU32(r, "num_residual_streams", c.num_residuals);
    c.max_forget = try optF32(r, "wide_residual_max_forget", c.max_forget);

    // GDP linear attention
    c.gdp_heads = try optU32(r, "linear_num_key_heads", c.gdp_heads);
    const nv = try optU32(r, "linear_num_value_heads", c.gdp_heads);
    if (nv != c.gdp_heads) return error.BadNemochonkConfig;
    c.gdp_qk_dim = try optU32(r, "linear_key_head_dim", c.gdp_qk_dim);
    c.gdp_v_dim = try optU32(r, "linear_value_head_dim", c.gdp_v_dim);
    c.gdp_conv = try optU32(r, "linear_conv_kernel_dim", c.gdp_conv);
    c.gdp_householder = try optU32(r, "linear_num_householder", c.gdp_householder);
    c.gdp_decay_lower_bound = try optF32(r, "linear_decay_lower_bound", c.gdp_decay_lower_bound);

    // DSA sparse MQA
    c.dsa_topk = try optU32(r, "index_topk", c.dsa_topk);
    c.ix_heads = try optU32(r, "index_n_heads", c.ix_heads);
    c.ix_dim = try optU32(r, "index_head_dim", c.ix_dim);
    c.ix_norm_eps = try optF32(r, "indexer_norm_eps", c.ix_norm_eps);
    c.fp8_indexer = try optBool(r, "dsa_fp8_indexer", c.fp8_indexer);
    c.fp8_kv_cache = try optBool(r, "dsa_fp8_kv_cache", c.fp8_kv_cache);

    // MoE
    c.experts = try optU32(r, "n_routed_experts", c.experts);
    c.topk = try optU32(r, "num_experts_per_tok", c.topk);
    c.moe_inter = try optU32(r, "moe_intermediate_size", c.moe_inter);
    c.latent = try optU32(r, "moe_latent_size", c.latent);
    c.shared_experts = try optU32(r, "n_shared_experts", c.shared_experts);
    c.routed_scale = try optF32(r, "routed_scaling_factor", c.routed_scale);
    c.shortcut_moe = try optBool(r, "shortcut_moe_pos1", c.shortcut_moe);
    if (r.get("router_bias_space")) |rbv| if (rbv == .string) {
        c.router_bias_on_logits = std.mem.eql(u8, rbv.string, "logit");
    };

    // Build block specs from hybrid_layer_pattern
    var nb: u32 = 0;
    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    var n_dense: u32 = 0;
    for (pattern, 0..) |ch, idx| {
        const sub: u32 = @intCast(idx);
        switch (ch) {
            'M' => {
                if (nb >= c.blocks_buf.len) return error.BadNemochonkConfig;
                c.blocks_buf[nb] = .{ .block_idx = nb, .mixer = .gdp, .mixer_sub = sub, .ffn = .none, .ffn_sub = 0, .gdp_idx = n_gdp };
                nb += 1;
                n_gdp += 1;
            },
            '*' => {
                if (nb >= c.blocks_buf.len) return error.BadNemochonkConfig;
                c.blocks_buf[nb] = .{ .block_idx = nb, .mixer = .dsa, .mixer_sub = sub, .ffn = .none, .ffn_sub = 0, .has_indexer = true, .use_sparse = true, .dsa_idx = n_dsa };
                nb += 1;
                n_dsa += 1;
            },
            '-' => {
                if (nb == 0 or c.blocks_buf[nb - 1].ffn != .none) return error.BadNemochonkConfig;
                c.blocks_buf[nb - 1].ffn = .dense;
                c.blocks_buf[nb - 1].ffn_sub = sub;
                n_dense += 1;
            },
            'E' => {
                if (nb == 0 or c.blocks_buf[nb - 1].ffn != .none) return error.BadNemochonkConfig;
                c.blocks_buf[nb - 1].ffn = .moe;
                c.blocks_buf[nb - 1].ffn_sub = c.blocks_buf[nb - 1].mixer_sub;
                c.blocks_buf[nb - 1].moe_idx = n_moe;
                c.blocks_buf[nb - 1].moe_inter = c.moe_inter;
                n_moe += 1;
            },
            else => return error.BadNemochonkConfig,
        }
    }

    // Apply dsa_sharing array if present
    if (r.get("dsa_sharing")) |ds| if (ds == .array) {
        for (ds.array.items, 0..) |item, sub_i| {
            if (item != .string) continue;
            const tok = item.string;
            const sub: u32 = @intCast(sub_i);
            for (c.blocks_buf[0..nb]) |*b| {
                if (b.mixer == MixerKind.dsa and b.mixer_sub == sub) {
                    b.use_sparse = std.mem.eql(u8, tok, "full") or std.mem.eql(u8, tok, "shared");
                    b.has_indexer = std.mem.eql(u8, tok, "full");
                }
            }
        }
    };

    // Apply per-layer moe_intermediate_size_per_layer map if present
    if (r.get("moe_intermediate_size_per_layer")) |mp| if (mp == .object) {
        var it = mp.object.iterator();
        while (it.next()) |ent| {
            const sub = std.fmt.parseInt(u32, ent.key_ptr.*, 10) catch return error.BadNemochonkConfig;
            if (ent.value_ptr.* != .integer or ent.value_ptr.integer <= 0) return error.BadNemochonkConfig;
            const inter: u32 = std.math.cast(u32, ent.value_ptr.integer) orelse return error.BadNemochonkConfig;
            for (c.blocks_buf[0..nb]) |*b| {
                if (b.ffn == FfnKind.moe and b.ffn_sub == sub) b.moe_inter = inter;
            }
            if (inter > c.moe_inter) c.moe_inter = inter;
        }
    };

    c.num_blocks = nb;
    c.num_gdp = n_gdp;
    c.num_dsa = n_dsa;
    c.num_moe = n_moe;
    c.num_dense_ffn = n_dense;
    return c;
}

test "parse HF mistral_large5 422B config.json" {
    const sample =
        \\{
        \\  "model_type": "mistral_large5",
        \\  "hidden_size": 5632, "vocab_size": 262144, "rms_norm_eps": 1e-5,
        \\  "intermediate_size": 22528, "activation_tanh_clamp_scale": 16.0,
        \\  "num_attention_heads": 32, "num_key_value_heads": 1, "head_dim": 256,
        \\  "index_topk": 2048, "index_n_heads": 8, "index_head_dim": 128,
        \\  "linear_num_key_heads": 40, "linear_num_value_heads": 40,
        \\  "linear_key_head_dim": 128, "linear_value_head_dim": 64,
        \\  "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
        \\  "linear_decay_lower_bound": -20.0,
        \\  "n_routed_experts": 512, "num_experts_per_tok": 10,
        \\  "moe_intermediate_size": 7168, "moe_latent_size": 1536,
        \\  "n_shared_experts": 1, "routed_scaling_factor": 3.16,
        \\  "router_bias_space": "logit", "shortcut_moe_pos1": true,
        \\  "num_residual_streams": 3, "wide_residual_max_forget": 0.1,
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM",
        \\  "dsa_sharing": ["off","off","off","off","off","full","off","off","off","off","off","off"],
        \\  "moe_intermediate_size_per_layer": {"5": 3328, "7": 5632}
        \\}
    ;
    try std.testing.expect(isMistralLarge5Config(sample));
    const c = try parseHf(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 5632), c.hidden);
    try std.testing.expectEqual(@as(u32, 7168), c.moe_inter);
    try std.testing.expectEqual(@as(u32, 3328), c.blockMoeInter(c.blocks()[3]));
    try std.testing.expectEqual(@as(u32, 5632), c.blockMoeInter(c.blocks()[4]));
    try std.testing.expectEqual(@as(u32, 7168), c.blockMoeInter(c.blocks()[5]));
    try std.testing.expect(c.blocks()[3].has_indexer and c.blocks()[3].use_sparse);
    try std.testing.expect(c.router_bias_on_logits);
    try std.testing.expectEqual(@as(f32, -20.0), c.gdp_decay_lower_bound);
}

test "config_hf_ml5: shared dsa_sharing and reject invalid moe_intermediate_size_per_layer" {
    const shared_cfg =
        \\{
        \\  "model_type": "mistral_large5",
        \\  "hybrid_layer_pattern": "*E",
        \\  "dsa_sharing": ["shared", "off"]
        \\}
    ;
    const c = try parseHf(std.testing.allocator, shared_cfg);
    try std.testing.expect(c.blocks()[0].use_sparse and !c.blocks()[0].has_indexer);
    const bad_cfg =
        \\{
        \\  "model_type": "mistral_large5",
        \\  "hybrid_layer_pattern": "ME",
        \\  "moe_intermediate_size_per_layer": {"0": 0}
        \\}
    ;
    try std.testing.expectError(error.BadNemochonkConfig, parseHf(std.testing.allocator, bad_cfg));
}
