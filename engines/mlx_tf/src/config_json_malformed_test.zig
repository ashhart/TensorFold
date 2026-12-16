//! Host parse tests for config_json.zig's malformed-input handling: fields of the wrong
//! JSON type, zeros where a divisor or a required count is needed, and values out of
//! range must return error.InvalidConfig or fall back to defaults — never panic. Mirrors
//! the config hardening vulkan_tf carries; mlx_tf's parser had not been ported yet.
const std = @import("std");
const config_json = @import("config_json.zig");
const config = @import("config.zig");
const ModelConfig = config.ModelConfig;

const fields = "\"hidden_size\":1024,\"intermediate_size\":2816,\"num_hidden_layers\":4,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4,\"rms_norm_eps\":1e-5";

fn parseDoc(json: []const u8) !ModelConfig {
    return config_json.Methods.parseJson(std.testing.allocator, json);
}

fn parseM(mtype: []const u8, extra: []const u8) !ModelConfig {
    const a = std.testing.allocator;
    const json = if (extra.len == 0)
        try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",{s}}}", .{ mtype, fields })
    else
        try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",{s},{s}}}", .{ mtype, fields, extra });
    defer a.free(json);
    return parseDoc(json);
}

test "a non-object document is refused, not dereferenced" {
    for ([_][]const u8{ "[]", "\"x\"", "5", "true", "null" }) |doc| {
        try std.testing.expectError(error.InvalidConfig, parseDoc(doc));
    }
}

test "a non-object text_config is refused" {
    try std.testing.expectError(error.InvalidConfig, parseDoc("{\"text_config\":\"x\"}"));
    try std.testing.expectError(error.InvalidConfig, parseDoc("{\"text_config\":5}"));
}

test "a non-string model_type is refused; a missing one keeps the default" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "5", "true", "null" }) |bad| {
        const json = try std.fmt.allocPrint(a, "{{\"model_type\":{s},{s}}}", .{ bad, fields });
        defer a.free(json);
        try std.testing.expectError(error.InvalidConfig, parseDoc(json));
    }
    _ = try parseM("qwen3", "");
}

test "required integer fields refuse wrong types and out-of-range values" {
    const a = std.testing.allocator;
    const rest = "\"intermediate_size\":2816,\"rms_norm_eps\":1e-5";
    for ([_][]const u8{
        "\"num_hidden_layers\":\"x\"",
        "\"num_hidden_layers\":-1",
        "\"num_hidden_layers\":true",
    }) |bad| {
        const json = try std.fmt.allocPrint(a, "{{\"model_type\":\"qwen3\",\"hidden_size\":1024,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4,{s},{s}}}", .{ rest, bad });
        defer a.free(json);
        try std.testing.expectError(error.InvalidConfig, parseDoc(json));
    }
    for ([_][]const u8{
        "\"hidden_size\":\"big\"",
        "\"vocab_size\":-1",
        "\"num_attention_heads\":-1",
    }) |bad| {
        const json = try std.fmt.allocPrint(a, "{{\"model_type\":\"qwen3\",\"num_hidden_layers\":4,{s},{s}}}", .{ rest, bad });
        defer a.free(json);
        try std.testing.expectError(error.InvalidConfig, parseDoc(json));
    }
}

test "zero in a divisor or required count is refused, not crashed on" {
    const rest = ",\"intermediate_size\":2816,\"rms_norm_eps\":1e-5}";
    try std.testing.expectError(error.InvalidConfig, parseDoc("{\"model_type\":\"qwen3\",\"num_hidden_layers\":0,\"hidden_size\":1024,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4" ++ rest));
    try std.testing.expectError(error.InvalidConfig, parseDoc("{\"model_type\":\"qwen3\",\"num_hidden_layers\":4,\"hidden_size\":0,\"vocab_size\":32000,\"num_attention_heads\":8,\"num_key_value_heads\":4" ++ rest));
    try std.testing.expectError(error.InvalidConfig, parseDoc("{\"model_type\":\"qwen3\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"vocab_size\":0,\"num_attention_heads\":8,\"num_key_value_heads\":4" ++ rest));
    try std.testing.expectError(error.InvalidConfig, parseDoc("{\"model_type\":\"qwen3\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"vocab_size\":32000,\"num_attention_heads\":0,\"num_key_value_heads\":4" ++ rest));
    // sliding_window_pattern divides the implicit Gemma layer schedule
    try std.testing.expectError(error.InvalidConfig, parseM("gemma3", "\"sliding_window_pattern\":0,\"sliding_window\":64"));
}

test "an unused zero sliding_window_pattern still loads" {
    // The key only divides in the implicit Gemma schedule; other configs may
    // carry a leftover zero without being refused.
    _ = try parseM("qwen3", "\"sliding_window_pattern\":0");
    _ = try parseM("gemma2", "\"sliding_window_pattern\":0");
    _ = try parseM("gemma3", "\"sliding_window_pattern\":0,\"layer_types\":[\"full_attention\",\"sliding_attention\",\"full_attention\",\"sliding_attention\"]");
}

test "per-layer arrays skip items of the wrong type instead of panicking" {
    // hybrid layer schedule
    _ = try parseM("qwen3_5", "\"layer_types\":\"x\"");
    _ = try parseM("qwen3_5", "\"layer_types\":[5,6,7,8]");
    _ = try parseM("qwen3_5", "\"full_attention_interval\":0");
    // nemotron layer schedule
    _ = try parseM("nemotron_h", "\"layers_block_type\":\"x\"");
    _ = try parseM("nemotron_h", "\"layers_block_type\":[5,6,7,8]");
    _ = try parseM("nemotron_h", "\"hybrid_override_pattern\":[5,\"\",\"M\",\"E\"]");
    // moe opt-out list
    _ = try parseM("qwen3_moe", "\"num_experts\":8,\"num_experts_per_tok\":2,\"mlp_only_layers\":[-1,\"x\",2]");
}

test "boolean fields of the wrong type fall back instead of panicking" {
    _ = try parseM("qwen3", "\"tie_word_embeddings\":\"yes\"");
    _ = try parseM("qwen3_5", "\"attn_output_gate\":1");
    _ = try parseM("qwen3", "\"attention_bias\":\"yes\"");
}

test "out-of-range ids and factors fall back instead of panicking" {
    _ = try parseM("qwen3", "\"bos_token_id\":-1");
    _ = try parseM("qwen3", "\"bos_token_id\":99999999999");
    _ = try parseM("qwen3", "\"eos_token_id\":-1");
    _ = try parseM("qwen3", "\"partial_rotary_factor\":1e300");
    _ = try parseM("qwen3", "\"partial_rotary_factor\":-2");
}

test "routed experts refuse an unusable per-token count" {
    try std.testing.expectError(error.InvalidConfig, parseM("qwen3_moe", "\"num_experts\":8,\"num_experts_per_tok\":0"));
    try std.testing.expectError(error.InvalidConfig, parseM("qwen3_moe", "\"num_experts\":8,\"num_experts_per_tok\":9"));
    try std.testing.expectError(error.InvalidConfig, parseM("nemotron_h", "\"num_experts_per_tok\":0"));
    try std.testing.expectError(error.InvalidConfig, parseM("nemotron_h", "\"num_experts_per_tok\":129"));
    _ = try parseM("qwen3_moe", "\"num_experts\":8,\"num_experts_per_tok\":8");
    _ = try parseM("nemotron_h", "\"num_experts_per_tok\":6");
}

test "eos array keeps the good ids and drops the malformed ones" {
    const cfg = try parseM("qwen3", "\"eos_token_id\":[\"x\",-1,7]");
    try std.testing.expectEqual(@as(u32, 7), cfg.eos_ids[0]);
}

test "non-object sub-objects are ignored instead of dereferenced" {
    _ = try parseM("qwen3", "\"rope_parameters\":\"x\"");
    _ = try parseM("qwen3", "\"rope_scaling\":5");
    _ = try parseM("qwen3", "\"quantization\":\"x\"");
    _ = try parseM("qwen3", "\"quantization_config\":[1,2]");
}

test "a rotary factor past 0..1 falls back to full rotation: rope_dims stays within head_dim, Gemma 4's to 1" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "1.5", "1e300" }) |f| {
        const text = try std.fmt.allocPrint(a, "\"partial_rotary_factor\":{s}", .{f});
        defer a.free(text);
        const c = try parseM("qwen3", text);
        try std.testing.expectEqual(c.head_dim, c.rope_dims);
    }
    for ([_][]const u8{ "-0.5", "1.5", "1e300" }) |f| {
        const full = try std.fmt.allocPrint(a, "\"rope_parameters\":{{\"full_attention\":{{\"partial_rotary_factor\":{s}}}}}", .{f});
        defer a.free(full);
        try std.testing.expectEqual(@as(f64, 1.0), (try parseM("gemma4", full)).global_partial_rotary);
    }
    try std.testing.expectEqual(@as(usize, 0), (try parseM("qwen3", "\"partial_rotary_factor\":0")).rope_dims);
    const c = try parseM("gemma4", "\"rope_parameters\":{\"full_attention\":{\"partial_rotary_factor\":0.25}}");
    try std.testing.expectEqual(@as(f64, 0.25), c.global_partial_rotary);
}
