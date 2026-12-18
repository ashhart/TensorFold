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
