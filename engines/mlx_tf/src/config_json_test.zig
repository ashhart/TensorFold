//! Host parse tests for config_json.zig's architecture selection: recognised model_type
//! values keep their arch, a missing field keeps the Qwen3.5 hybrid default, and a
//! model_type the engine does not know is refused instead of falling through.
const std = @import("std");
const config_json = @import("config_json.zig");
const config = @import("config.zig");
const Arch = config.Arch;
const ModelConfig = config.ModelConfig;

const fields = "\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4,\"rms_norm_eps\":1e-5";

fn parse(mtype: ?[]const u8) !ModelConfig {
    const a = std.testing.allocator;
    const json = if (mtype) |t|
        try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",{s}}}", .{ t, fields })
    else
        try std.fmt.allocPrint(a, "{{{s}}}", .{fields});
    defer a.free(json);
    return config_json.Methods.parseJson(a, json);
}

test "config maps every recognised model_type to its arch" {
    const hybrid = [_][]const u8{ "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next", "qwen3_6_moe", "qwen3_6_moe_text", "qwen3_vl", "qwen3_5_vl", "qwen3_vl_text", "qwen3_5_vl_text" };
    for (hybrid) |t| {
        const cfg = try parse(t);
        try std.testing.expectEqual(Arch.qwen35_hybrid, cfg.arch);
    }
    const dense_attn = [_][]const u8{ "llama", "mistral", "mixtral", "qwen2", "qwen3", "qwen3_moe", "gemma2", "gemma3_text", "gemma4_unified", "deepseek_v2", "deepseek_v32", "glm4", "glm4_moe", "glm_moe_dsa", "lfm2_vl", "lfm2_moe" };
    for (dense_attn) |t| {
        const cfg = try parse(t);
        try std.testing.expectEqual(Arch.qwen2_dense, cfg.arch);
    }
    try std.testing.expectEqual(Arch.nemotron_h, (try parse("nemotron_h")).arch);
    try std.testing.expectEqual(Arch.ergo, (try parse("ergo")).arch);
}

test "config keeps the Qwen3.5 hybrid default when model_type is absent" {
    const cfg = try parse(null);
    try std.testing.expectEqual(Arch.qwen35_hybrid, cfg.arch);
}

test "config refuses a model_type it does not know, instead of serving it as Qwen3.5" {
    const unknown = [_][]const u8{ "qwen4_moe", "qwen4_exp", "qwen4_exp_text", "qwen3_8", "made_up_arch" };
    for (unknown) |t| {
        try std.testing.expectError(error.UnsupportedModelType, parse(t));
    }
}

test {
    _ = @import("pack_cache_validate.zig");
}

test "sliding windows past u32 refuse when a layer slides and load unchanged otherwise" {
    const a = std.testing.allocator;
    const head = "{\"num_hidden_layers\":4,\"hidden_size\":256,\"num_attention_heads\":2,\"vocab_size\":32,";
    inline for (.{ "\"model_type\":\"mistral\",\"sliding_window\":", "\"model_type\":\"ergo\",\"local_attention_window\":" }) |kind| {
        try std.testing.expectError(error.InvalidConfig, config_json.Methods.parseJson(a, head ++ kind ++ "4294967296}"));
        try std.testing.expectEqual(4294967295, (try config_json.Methods.parseJson(a, head ++ kind ++ "4294967295}")).sliding_window);
    }
    const full = "\"model_type\":\"gemma3_text\",\"sliding_window\":4294967296,\"layer_types\":[\"full_attention\"]}";
    try std.testing.expectEqual(4294967296, (try config_json.Methods.parseJson(a, head ++ full)).sliding_window);
}

test "config ends a Gemma 2 turn at <end_of_turn> 107, not at <start_of_turn> 106, and a Gemma 3 turn at 106" {
    const a = std.testing.allocator;
    const dims = "\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":256000," ++
        "\"num_attention_heads\":8,\"num_key_value_heads\":4,\"head_dim\":128,\"rms_norm_eps\":1e-6";
    const gemma2 = try config_json.Methods.parseJson(a, "{\"model_type\":\"gemma2\",\"eos_token_id\":1," ++ dims ++ "}");
    try std.testing.expect(gemma2.isEos(1));
    try std.testing.expect(gemma2.isEos(107));
    try std.testing.expect(!gemma2.isEos(106));
    const gemma3 = try config_json.Methods.parseJson(a, "{\"model_type\":\"gemma3_text\",\"eos_token_id\":[1,106]," ++ dims ++ "}");
    try std.testing.expect(gemma3.isEos(106));
    try std.testing.expect(!gemma3.isEos(107));
    // A vocabulary too small for the turn token adds none, as before.
    const tiny = "\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":107," ++
        "\"num_attention_heads\":8,\"num_key_value_heads\":4,\"head_dim\":128,\"rms_norm_eps\":1e-6";
    try std.testing.expect(!(try config_json.Methods.parseJson(a, "{\"model_type\":\"gemma2\"," ++ tiny ++ "}")).isEos(107));
    try std.testing.expect((try config_json.Methods.parseJson(a, "{\"model_type\":\"gemma3_text\"," ++ tiny ++ "}")).isEos(106));
}

test "config parses Mistral 5 / NemoChonk params.json dynamically for arbitrary model sizes" {
    const a = std.testing.allocator;
    const medium_params =
        \\{
        \\  "dim": 5120,
        \\  "n_layers": 48,
        \\  "n_heads": 40,
        \\  "n_kv_heads": 8,
        \\  "head_dim": 128,
        \\  "hidden_dim": 16384,
        \\  "vocab_size": 131072,
        \\  "norm_eps": 1e-5,
        \\  "rope_theta": 1000000.0,
        \\  "num_residuals": 4,
        \\  "num_mtp_heads": 2,
        \\  "hybrid_layer_pattern": "GGGGAGGGGAGGGGA",
        \\  "moe": {
        \\    "num_experts": 128,
        \\    "num_experts_per_tok": 8,
        \\    "expert_hidden_dim": 1536,
        \\    "expert_latent_dim": 1024,
        \\    "shared_expert_hidden_dim": 3072
        \\  },
        \\  "gdp": {
        \\    "num_heads": 40,
        \\    "qk_dim": 128,
        \\    "v_dim": 128,
        \\    "conv_kernel": 4,
        \\    "rank": 2
        \\  }
        \\}
    ;
    const cfg = try config_json.Methods.parseJson(a, medium_params);
    try std.testing.expectEqual(Arch.nemochonk, cfg.arch);
    try std.testing.expectEqual(@as(usize, 5120), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 48), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 40), cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 4), cfg.nc_num_residuals);
    try std.testing.expectEqual(@as(usize, 2), cfg.num_nextn_predict_layers);
    try std.testing.expectEqual(@as(usize, 128), cfg.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 1024), cfg.nc_expert_latent_dim);
    try std.testing.expectEqual(@as(usize, 40), cfg.nc_gdp_heads);
    try std.testing.expectEqual(config.LayerKind.linear, cfg.layer_kinds[0]);
    try std.testing.expectEqual(config.LayerKind.full, cfg.layer_kinds[4]);
    try std.testing.expect(cfg.isEos(2));
}

test "Mistral 5 config rejects empty, non-string, and unsupported hybrid_layer_pattern values" {
    const a = std.testing.allocator;
    const base = "{\"dim\":1024,\"n_layers\":6,\"n_heads\":8,\"vocab_size\":32000,\"hybrid_layer_pattern\":";
    for ([_][]const u8{
        "\"\"",
        "\"GGXG\"",
        "\"?\"",
        "\"123\"",
        "[]",
        "42",
        "null",
    }) |bad| {
        const json = try std.fmt.allocPrint(a, "{s}{s}}}", .{ base, bad });
        defer a.free(json);
        try std.testing.expectError(error.InvalidConfig, config_json.Methods.parseJson(a, json));
    }
    const ok_cfg = try config_json.Methods.parseJson(a, base ++ "\"FADGLM\"}");
    try std.testing.expectEqual(config.LayerKind.full, ok_cfg.layer_kinds[0]);
    try std.testing.expectEqual(config.LayerKind.full, ok_cfg.layer_kinds[1]);
    try std.testing.expectEqual(config.LayerKind.full, ok_cfg.layer_kinds[2]);
    try std.testing.expectEqual(config.LayerKind.linear, ok_cfg.layer_kinds[3]);
    try std.testing.expectEqual(config.LayerKind.linear, ok_cfg.layer_kinds[4]);
    try std.testing.expectEqual(config.LayerKind.linear, ok_cfg.layer_kinds[5]);
}
