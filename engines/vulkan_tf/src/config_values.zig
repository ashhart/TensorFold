//! Numeric JSON and rotary configuration readers shared by the JSON loader.
const std = @import("std");
const config = @import("config.zig");
const ModelConfig = config.ModelConfig;
const RopeType = config.RopeType;

pub fn parseRopeScaling(
    ro: std.json.ObjectMap,
    rope_type: *RopeType,
    factor: *f64,
    low_f: *f64,
    high_f: *f64,
    orig_max: *f64,
    beta_fast: *f64,
    beta_slow: *f64,
    mscale: *f64,
    mscale_all_dim: *f64,
) error{InvalidConfig}!void {
    const rt_val = ro.get("rope_type") orelse ro.get("type");
    if (rt_val) |rv| {
        if (rv == .string) {
            if (std.mem.eql(u8, rv.string, "llama3")) {
                rope_type.* = .llama3;
            } else if (std.mem.eql(u8, rv.string, "linear")) {
                rope_type.* = .linear;
            } else if (std.mem.eql(u8, rv.string, "yarn")) {
                rope_type.* = .yarn;
            }
        }
    }
    if (ro.get("factor")) |v| if (v != .null) {
        factor.* = try asFiniteF64(v);
    };
    if (ro.get("low_freq_factor")) |v| if (v != .null) {
        low_f.* = try asFiniteF64(v);
    };
    if (ro.get("high_freq_factor")) |v| if (v != .null) {
        high_f.* = try asFiniteF64(v);
    };
    if (ro.get("original_max_position_embeddings")) |v| if (v != .null) {
        orig_max.* = try asFiniteF64(v);
    };
    if (ro.get("beta_fast")) |v| if (v != .null) {
        beta_fast.* = try asFiniteF64(v);
    };
    if (ro.get("beta_slow")) |v| if (v != .null) {
        beta_slow.* = try asFiniteF64(v);
    };
    if (ro.get("mscale")) |v| if (v != .null) {
        mscale.* = try asFiniteF64(v);
    };
    if (ro.get("mscale_all_dim")) |v| if (v != .null) {
        mscale_all_dim.* = try asFiniteF64(v);
    };
}

pub fn getUsize(obj: std.json.ObjectMap, key: []const u8) error{InvalidConfig}!usize {
    const v = obj.get(key) orelse return error.InvalidConfig;
    if (v != .integer) return error.InvalidConfig;
    return std.math.cast(usize, v.integer) orelse error.InvalidConfig;
}

pub fn getUsizeOr(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    if (v != .integer) return fallback;
    return std.math.cast(usize, v.integer) orelse fallback;
}

pub fn asF64(v: std.json.Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0,
    };
}

pub fn asFiniteF64(v: std.json.Value) error{InvalidConfig}!f64 {
    const f: f64 = switch (v) {
        .float => |x| x,
        .integer => |i| @floatFromInt(i),
        else => return error.InvalidConfig,
    };
    if (!std.math.isFinite(f)) return error.InvalidConfig;
    return f;
}

pub fn asFiniteF32(v: std.json.Value) error{InvalidConfig}!f32 {
    const f: f32 = @floatCast(try asFiniteF64(v));
    if (!std.math.isFinite(f)) return error.InvalidConfig;
    return f;
}

pub fn optFiniteF64(obj: std.json.ObjectMap, key: []const u8, fallback: f64) error{InvalidConfig}!f64 {
    const v = obj.get(key) orelse return fallback;
    if (v == .null) return fallback;
    return asFiniteF64(v);
}

pub fn optFiniteF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) error{InvalidConfig}!f32 {
    const v = obj.get(key) orelse return fallback;
    if (v == .null) return fallback;
    return asFiniteF32(v);
}

/// Widest head the full-attention kernels hold: rope_kv_write stages 512 floats, GQA attention 4 x 512 partials.
pub const max_attn_head_dim: usize = 512;

pub fn validateParsedConfig(cfg: *const ModelConfig, partial_rotary: f64) error{InvalidConfig}!void {
    if (cfg.head_dim == 0) return error.InvalidConfig;
    if (!cfg.use_mla) {
        for (0..@min(cfg.num_layers, config.max_layers)) |li| {
            if (cfg.layer_kinds[li] == .full and cfg.layerHeadDim(li) > max_attn_head_dim) return error.InvalidConfig;
        }
    }
    if (cfg.num_kv_heads == 0 or cfg.num_kv_heads > cfg.num_heads or cfg.num_heads % cfg.num_kv_heads != 0) {
        return error.InvalidConfig;
    }
    if (cfg.is_gemma4) {
        if (cfg.global_head_dim == 0 or cfg.global_kv_heads == 0 or
            cfg.global_kv_heads > cfg.num_heads or cfg.num_heads % cfg.global_kv_heads != 0)
        {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(cfg.global_partial_rotary) or cfg.global_partial_rotary < 0.0 or cfg.global_partial_rotary > 1.0) {
            return error.InvalidConfig;
        }
    }
    if (cfg.use_mla) {
        const qk_head_dim = std.math.add(usize, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim) catch return error.InvalidConfig;
        if (qk_head_dim == 0 or cfg.v_head_dim == 0 or cfg.kv_lora_rank == 0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(cfg.mla_attn_scale) or cfg.mla_attn_scale <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(cfg.rope_mscale) or cfg.rope_mscale <= 0.0) return error.InvalidConfig;
    }
    if (!cfg.is_ergo) {
        if (!std.math.isFinite(cfg.rms_eps) or cfg.rms_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(cfg.rope_theta) or cfg.rope_theta <= 0.0) return error.InvalidConfig;
    }
    if (cfg.has_dual_rope and (!std.math.isFinite(cfg.rope_local_theta) or cfg.rope_local_theta <= 0.0)) {
        return error.InvalidConfig;
    }
    if (!std.math.isFinite(cfg.rope_factor) or cfg.rope_factor <= 0.0) return error.InvalidConfig;
    if ((cfg.rope_type == .llama3 or cfg.rope_type == .yarn) and
        (!std.math.isFinite(cfg.rope_orig_max_pos) or cfg.rope_orig_max_pos <= 0.0))
    {
        return error.InvalidConfig;
    }
    if (cfg.rope_type == .llama3) {
        if (!std.math.isFinite(cfg.rope_low_freq_factor) or cfg.rope_low_freq_factor <= 0.0 or
            !std.math.isFinite(cfg.rope_high_freq_factor) or cfg.rope_high_freq_factor <= 0.0 or
            cfg.rope_high_freq_factor <= cfg.rope_low_freq_factor)
        {
            return error.InvalidConfig;
        }
    }
    if (cfg.rope_type == .yarn) {
        if (!std.math.isFinite(cfg.rope_beta_fast) or cfg.rope_beta_fast <= 0.0 or
            !std.math.isFinite(cfg.rope_beta_slow) or cfg.rope_beta_slow <= 0.0 or
            cfg.rope_theta == 1.0)
        {
            return error.InvalidConfig;
        }
    }
    if (!std.math.isFinite(partial_rotary) or partial_rotary < 0.0) return error.InvalidConfig;
    if (cfg.rope_dims > cfg.head_dim) return error.InvalidConfig;
    if (!std.math.isFinite(cfg.global_attention_scale) or !std.math.isFinite(cfg.routed_scaling_factor)) {
        return error.InvalidConfig;
    }
    if (!std.math.isFinite(cfg.query_pre_attn_scalar) or cfg.query_pre_attn_scalar < 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(cfg.attn_softcap) or cfg.attn_softcap < 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(cfg.final_logit_softcap) or cfg.final_logit_softcap < 0.0) return error.InvalidConfig;
    if (cfg.has_quant_config and (cfg.bits == 0 or cfg.group_size == 0)) return error.InvalidConfig;
    if (cfg.max_position == 0) return error.InvalidConfig;
    // Forwards narrow the window to u32 on sliding layers: refuse a wider one here instead of trapping there.
    if (cfg.sliding_window > std.math.maxInt(u32)) {
        for (cfg.layer_is_sliding[0..@min(cfg.num_layers, config.max_layers)]) |sliding| {
            if (sliding) return error.InvalidConfig;
        }
    }
    if (cfg.n_routed_experts > 0 and cfg.n_group > 0) {
        if (cfg.topk_group == 0 or cfg.topk_group > cfg.n_group or cfg.n_routed_experts % cfg.n_group != 0) {
            return error.InvalidConfig;
        }
    }
    if (cfg.arch == .qwen35_hybrid) {
        if (cfg.gdn_k_heads == 0 or cfg.gdn_v_heads == 0 or cfg.gdn_k_dim == 0 or cfg.gdn_v_dim == 0 or
            cfg.gdn_v_heads % cfg.gdn_k_heads != 0 or cfg.conv_kernel == 0)
        {
            return error.InvalidConfig;
        }
    }
    if (cfg.arch == .nemotron_h) {
        if (cfg.mamba_num_heads == 0 or cfg.mamba_head_dim == 0 or cfg.ssm_state_size == 0 or
            cfg.mamba_n_groups == 0 or cfg.mamba_num_heads % cfg.mamba_n_groups != 0 or cfg.conv_kernel == 0)
        {
            return error.InvalidConfig;
        }
    }
    if (!std.math.isFinite(cfg.dt_min) or std.math.isNan(cfg.dt_max) or cfg.dt_min > cfg.dt_max) {
        return error.InvalidConfig;
    }
}

fn mlaValidationFixture() ModelConfig {
    return .{
        .arch = .qwen2_dense,
        .hidden_size = 1024,
        .intermediate_size = 2048,
        .num_layers = 2,
        .vocab_size = 32000,
        .num_heads = 8,
        .num_kv_heads = 8,
        .head_dim = 192,
        .rms_eps = 1e-6,
        .rope_dims = 64,
        .rope_theta = 10000,
        .use_mla = true,
        .qk_nope_head_dim = 128,
        .qk_rope_head_dim = 64,
        .v_head_dim = 128,
        .kv_lora_rank = 512,
        .mla_attn_scale = 0.125,
    };
}

test "FX116R MLA validation refuses overflowing component sums" {
    const max = std.math.maxInt(usize);
    const pairs = [_][2]usize{ .{ max, 1 }, .{ 1, max }, .{ max, max }, .{ max / 2 + 1, max / 2 + 1 } };
    for (pairs) |pair| {
        var cfg = mlaValidationFixture();
        cfg.qk_nope_head_dim = pair[0];
        cfg.qk_rope_head_dim = pair[1];
        try std.testing.expectError(error.InvalidConfig, validateParsedConfig(&cfg, 1));
    }
}

test "FX116R MLA validation preserves representable geometry and exact fields" {
    const max = std.math.maxInt(usize);
    const pairs = [_][2]usize{ .{ 128, 64 }, .{ 0, 64 }, .{ 128, 0 }, .{ max - 1, 1 }, .{ max, 0 }, .{ 0, max } };
    for (pairs) |pair| {
        var cfg = mlaValidationFixture();
        cfg.qk_nope_head_dim = pair[0];
        cfg.qk_rope_head_dim = pair[1];
        const before = cfg;
        try validateParsedConfig(&cfg, 1);
        try std.testing.expectEqualDeep(before, cfg);
        try std.testing.expectEqual(@as(u32, 0x3e000000), @as(u32, @bitCast(cfg.mla_attn_scale)));
    }
    var zero = mlaValidationFixture();
    zero.qk_nope_head_dim = 0;
    zero.qk_rope_head_dim = 0;
    try std.testing.expectError(error.InvalidConfig, validateParsedConfig(&zero, 1));
    zero.use_mla = false;
    try validateParsedConfig(&zero, 1);
}

test "sliding windows past u32 refuse when a layer slides and load unchanged otherwise" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dims = "\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000";
    const mistral = "{\"model_type\":\"mistral\"," ++ dims ++ ",\"sliding_window\":";
    try std.testing.expectError(error.InvalidConfig, ModelConfig.parseJsonBytes(a, mistral ++ "4294967296}"));
    const edge = try ModelConfig.parseJsonBytes(a, mistral ++ "4294967295}");
    try std.testing.expectEqual(@as(usize, std.math.maxInt(u32)), edge.sliding_window);
    try std.testing.expect(edge.layer_is_sliding[0] and edge.layer_is_sliding[1]);
    const full = "{\"model_type\":\"gemma3\"," ++ dims ++ ",\"sliding_window\":4294967296," ++
        "\"layer_types\":[\"full_attention\",\"full_attention\"]}";
    const unused = try ModelConfig.parseJsonBytes(a, full);
    try std.testing.expectEqual(@as(usize, 1 << 32), unused.sliding_window);

    var cfg = mlaValidationFixture();
    cfg.sliding_window = 1 << 32;
    cfg.layer_is_sliding[2] = true;
    try validateParsedConfig(&cfg, 1);
    cfg.layer_is_sliding[1] = true;
    try std.testing.expectError(error.InvalidConfig, validateParsedConfig(&cfg, 1));
}

test "full-attention head widths past the kernels' 512-float stage refuse at load" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const llama = "{\"model_type\":\"llama\",\"num_hidden_layers\":2,\"hidden_size\":4096,\"vocab_size\":1000,";
    try std.testing.expectError(error.InvalidConfig, ModelConfig.parseJsonBytes(a, llama ++ "\"num_attention_heads\":4}"));
    try std.testing.expectError(error.InvalidConfig, ModelConfig.parseJsonBytes(a, llama ++ "\"num_attention_heads\":8,\"head_dim\":513}"));
    const edge = try ModelConfig.parseJsonBytes(a, llama ++ "\"num_attention_heads\":8}");
    try std.testing.expectEqual(@as(usize, 512), edge.head_dim);

    var cfg = mlaValidationFixture();
    cfg.use_mla = false;
    cfg.head_dim = 128;
    cfg.layer_kinds[0] = .full;
    cfg.layer_head_dim[1] = 1024;
    cfg.layer_kinds[1] = .linear;
    try validateParsedConfig(&cfg, 1);
    cfg.layer_kinds[1] = .full;
    try std.testing.expectError(error.InvalidConfig, validateParsedConfig(&cfg, 1));
    cfg.use_mla = true;
    try validateParsedConfig(&cfg, 1);
}

test "llama3 and yarn RoPE scaling refuse non-positive, inverted, or degenerate divisors" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const base_dims = "\"model_type\":\"llama\",\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000";
    const bad_json = [_][]const u8{
        "{" ++ base_dims ++ ",\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":0.0,\"high_freq_factor\":4.0}}",
        "{" ++ base_dims ++ ",\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":-1.0,\"high_freq_factor\":4.0}}",
        "{" ++ base_dims ++ ",\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":4.0,\"high_freq_factor\":4.0}}",
        "{" ++ base_dims ++ ",\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":5.0,\"high_freq_factor\":4.0}}",
        "{" ++ base_dims ++ ",\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"beta_fast\":0.0,\"beta_slow\":1.0}}",
        "{" ++ base_dims ++ ",\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"beta_fast\":32.0,\"beta_slow\":-1.0}}",
        "{" ++ base_dims ++ ",\"rope_theta\":1.0,\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"beta_fast\":32.0,\"beta_slow\":1.0}}",
    };
    for (bad_json) |body| {
        try std.testing.expectError(error.InvalidConfig, ModelConfig.parseJsonBytes(a, body));
    }

    var bad_nan = mlaValidationFixture();
    bad_nan.rope_type = .llama3;
    bad_nan.rope_low_freq_factor = std.math.nan(f64);
    try std.testing.expectError(error.InvalidConfig, validateParsedConfig(&bad_nan, 1.0));

    bad_nan.rope_type = .yarn;
    bad_nan.rope_beta_fast = std.math.inf(f64);
    try std.testing.expectError(error.InvalidConfig, validateParsedConfig(&bad_nan, 1.0));

    const ok_llama3 = try ModelConfig.parseJsonBytes(a, "{" ++ base_dims ++ ",\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":1.0,\"high_freq_factor\":4.0}}");
    try std.testing.expectEqual(RopeType.llama3, ok_llama3.rope_type);
    const ok_yarn = try ModelConfig.parseJsonBytes(a, "{" ++ base_dims ++ ",\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"beta_fast\":32.0,\"beta_slow\":1.0}}");
    try std.testing.expectEqual(RopeType.yarn, ok_yarn.rope_type);
}
