//! Host parse tests for config_json.zig's architecture selection: recognised model_type
//! values keep their arch, a missing field keeps the Qwen3.5 hybrid default, and a
//! model_type the engine does not know is refused instead of falling through. The second
//! half covers malformed input: wrong shapes and types refuse with an error where the old
//! helpers panicked, while merely odd optional fields still parse through their fallbacks.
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

const req = "\"num_hidden_layers\":4,\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":32000";

fn parseDoc(json: []const u8) !ModelConfig {
    return config_json.Methods.parseJson(std.testing.allocator, json);
}

fn parseWith(extra: []const u8) !ModelConfig {
    const a = std.testing.allocator;
    const json = try std.fmt.allocPrint(a, "{{\"model_type\":\"qwen3_5\"," ++ req ++ ",{s}}}", .{extra});
    defer a.free(json);
    return parseDoc(json);
}

fn parseTyped(comptime mtype: []const u8, extra: []const u8) !ModelConfig {
    const a = std.testing.allocator;
    const json = try std.fmt.allocPrint(a, "{{\"model_type\":\"" ++ mtype ++ "\"," ++ req ++ ",{s}}}", .{extra});
    defer a.free(json);
    return parseDoc(json);
}

test "config refuses malformed required fields instead of panicking" {
    const bad = [_][]const u8{
        // top-level value is not an object
        "[]",
        "42",
        "\"text\"",
        // text_config is present but not an object
        "{\"text_config\":42,\"model_type\":\"qwen3_5\"," ++ req ++ "}",
        // a required field is missing
        "{\"model_type\":\"qwen3_5\",\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"num_attention_heads\":8,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"num_attention_heads\":8}",
        // a required field has the wrong type or an overflowed literal
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":\"four\",\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":10.5,\"num_attention_heads\":8,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"num_attention_heads\":true,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":\"many\"}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":1e999,\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":32000}",
        // a required field is negative or zero
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":-1,\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":-1}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":0,\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":0,\"num_attention_heads\":8,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"num_attention_heads\":0,\"vocab_size\":32000}",
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":4,\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":0}",
        // model_type is present but not a string
        "{\"model_type\":7," ++ req ++ "}",
        "{\"text_config\":{\"model_type\":7," ++ req ++ "}}",
        // checked arithmetic refuses an overflowing MoE shared dimension
        "{\"model_type\":\"qwen3_moe\",\"n_shared_experts\":4,\"moe_intermediate_size\":4611686018427387904," ++ req ++ "}",
    };
    for (bad) |doc| {
        try std.testing.expectError(error.InvalidConfig, parseDoc(doc));
    }
}

test "config still reports an over-long layer count by name" {
    const doc = "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":999,\"hidden_size\":1024,\"num_attention_heads\":8,\"vocab_size\":32000}";
    try std.testing.expectError(error.TooManyLayers, parseDoc(doc));
}

test "config refuses an unknown model_type named by the text tower too" {
    const doc = "{\"model_type\":\"qwen3_5\",\"text_config\":{\"model_type\":\"made_up_arch\"," ++ req ++ "}}";
    try std.testing.expectError(error.UnsupportedModelType, parseDoc(doc));
}

test "config tolerates wrong-typed optional fields by falling back or skipping them" {
    const tolerated = [_][]const u8{
        "\"num_key_value_heads\":\"four\"",
        "\"sliding_window\":-3",
        "\"intermediate_size\":1e999",
        "\"tie_word_embeddings\":\"yes\"",
        "\"attn_output_gate\":12",
        "\"layer_types\":\"full_attention\"",
        "\"layer_types\":[1,2,3]",
        "\"layer_types\":{\"0\":\"full_attention\"}",
        "\"full_attention_interval\":0",
        "\"eos_token_id\":[-1,\"x\",248046]",
        "\"eos_token_id\":99999999999",
        "\"eos_token_id\":\"x\"",
        "\"bos_token_id\":-4",
        "\"bos_token_id\":{\"x\":1}",
        "\"time_step_limit\":[1,\"x\"]",
        "\"rope_scaling\":\"yarn\"",
        "\"quantization\":12",
        "\"architectures\":\"ErgoForCausalLM\"",
        "\"max_position_embeddings\":\"big\"",
        "\"head_dim\":-8",
        "\"partial_rotary_factor\":1e30",
    };
    for (tolerated) |extra| {
        const cfg = try parseWith(extra);
        try std.testing.expectEqual(@as(usize, 4), cfg.num_layers);
        try std.testing.expectEqual(@as(usize, 32000), cfg.vocab_size);
    }
}

test "config tolerates malformed schedule lists on the arch-specific paths" {
    // gemma reads sliding_window_pattern in a modulo; zero collapses to one
    _ = try parseTyped("gemma2", "\"sliding_window_pattern\":0");
    // gemma's layer_types entries are skipped when they are not strings
    _ = try parseTyped("gemma2", "\"layer_types\":[\"sliding_attention\",7,null]");
    // nemotron's block list and override pattern skip non-string entries
    _ = try parseTyped("nemotron_h", "\"layers_block_type\":\"mamba\"");
    _ = try parseTyped("nemotron_h", "\"layers_block_type\":[\"mamba\",7]");
    _ = try parseTyped("nemotron_h", "\"hybrid_override_pattern\":[\"\",3,\"M\"]");
    _ = try parseTyped("nemotron_h", "\"hybrid_override_pattern\":7");
    // lfm's full-attention index list skips non-integers and out-of-range ids
    _ = try parseTyped("lfm2", "\"full_attn_idxs\":[\"a\",-1,2]");
    // lfm's auto-adjust reads its ff dim through the tolerant getter
    _ = try parseTyped("lfm2", "\"block_auto_adjust_ff_dim\":true,\"intermediate_size\":2816,\"block_ff_dim\":-1");
    _ = try parseTyped("lfm2", "\"block_auto_adjust_ff_dim\":true,\"block_ff_dim\":1000,\"block_ffn_dim_multiplier\":\"x\"");
    // moe shared-dense layer indices skip non-integers and out-of-range ids
    _ = try parseTyped("deepseek_v3", "\"n_routed_experts\":8,\"mlp_only_layers\":[\"x\",-1,0]");
}

test "config keeps parsing a real hybrid config end to end" {
    const cfg = try parseWith("\"intermediate_size\":2816,\"num_key_value_heads\":4,\"rms_norm_eps\":1e-5");
    try std.testing.expectEqual(Arch.qwen35_hybrid, cfg.arch);
    try std.testing.expectEqual(@as(usize, 4), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 4), cfg.num_kv_heads);
    try std.testing.expect(cfg.eos_count > 0);
}
