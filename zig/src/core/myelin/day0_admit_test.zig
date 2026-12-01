//! Day-0 admission: a plain GQA config passes with its own values; Gemma, Granite, yarn and any default are refused.
const std = @import("std");
const admit = @import("day0_admit.zig");
const t = std.testing;

const mistral =
    \\{"architectures": ["MistralForCausalLM"], "model_type": "mistral", "hidden_size": 4096, "intermediate_size": 14336,
    \\ "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32768,
    \\ "max_position_embeddings": 32768, "rms_norm_eps": 1e-05, "rope_theta": 1000000.0, "hidden_act": "silu",
    \\ "tie_word_embeddings": false, "sliding_window": null, "torch_dtype": "bfloat16", "attention_dropout": 0.0,
    \\ "bos_token_id": 1, "eos_token_id": 2, "use_cache": true, "initializer_range": 0.02, "transformers_version": "4.42.0"}
;

fn refusal(raw: []const u8) ![]const u8 {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    if (try admit.config(arena.allocator(), raw, &why)) |_| return error.Admitted;
    return t.allocator.dupe(u8, why);
}

fn expectRefused(raw: []const u8, part: []const u8) !void {
    const why = try refusal(raw);
    defer t.allocator.free(why);
    if (std.mem.indexOf(u8, why, part) == null) {
        std.debug.print("refusal \"{s}\" does not name \"{s}\"\n", .{ why, part });
        return error.WrongRefusal;
    }
}

test "Day-0 admits a plain GQA SiLU config with exactly its own values" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const c = (try admit.config(arena.allocator(), mistral, &why)) orelse return error.Refused;
    try t.expectEqual(admit.Config{ .hidden = 4096, .intermediate = 14336, .layers = 32, .heads = 32, .kv_heads = 8, .head_dim = 128, .vocab = 32768, .max_pos = 32768, .eps = 1e-05, .rope_theta = 1000000.0, .llama3 = null, .tie_embeddings = false }, c);
}

test "Day-0 refuses Gemma 2, Gemma 3, Granite and a yarn Llama by the key it lacks" {
    try expectRefused(
        \\{"model_type": "gemma2", "hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 26,
        \\ "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 256000,
        \\ "max_position_embeddings": 8192, "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "hidden_activation": "gelu_pytorch_tanh",
        \\ "query_pre_attn_scalar": 256, "sliding_window": 4096, "final_logit_softcapping": 30.0, "attn_logit_softcapping": 50.0}
    , "\"hidden_activation\"");
    try expectRefused(
        \\{"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"], "text_config": {"model_type": "gemma3_text",
        \\ "hidden_size": 2560}, "vision_config": {"model_type": "siglip_vision_model"}, "mm_tokens_per_image": 256}
    , "\"text_config\"");
    try expectRefused(
        \\{"model_type": "gemma3_text", "hidden_size": 1152, "intermediate_size": 6912, "num_hidden_layers": 26,
        \\ "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 256, "vocab_size": 262144, "rms_norm_eps": 1e-06,
        \\ "rope_theta": 1000000.0, "rope_local_base_freq": 10000.0, "sliding_window": 512, "query_pre_attn_scalar": 256}
    , "\"rope_local_base_freq\"");
    try expectRefused(
        \\{"model_type": "granite", "hidden_size": 4096, "intermediate_size": 12800, "num_hidden_layers": 40,
        \\ "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 49155, "max_position_embeddings": 131072,
        \\ "rms_norm_eps": 1e-05, "rope_theta": 10000000.0, "hidden_act": "silu", "tie_word_embeddings": true,
        \\ "attention_multiplier": 0.0078125, "embedding_multiplier": 12.0, "residual_multiplier": 0.22, "logits_scaling": 16.0}
    , "\"attention_multiplier\"");
    try expectRefused(
        \\{"model_type": "llama", "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
        \\ "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128256, "max_position_embeddings": 131072,
        \\ "rms_norm_eps": 1e-05, "rope_theta": 500000.0, "hidden_act": "silu", "tie_word_embeddings": false,
        \\ "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}
    , "rope_scaling type yarn");
}

test "Day-0 assumes no default: every value it uses must be in config.json" {
    for ([_][]const u8{ "num_key_value_heads", "rms_norm_eps", "rope_theta", "max_position_embeddings", "hidden_act", "tie_word_embeddings", "vocab_size" }) |key| {
        var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, mistral, .{});
        defer parsed.deinit();
        _ = parsed.value.object.orderedRemove(key);
        var text: std.Io.Writer.Allocating = .init(t.allocator);
        defer text.deinit();
        try std.json.Stringify.value(parsed.value, .{}, &text.writer);
        try expectRefused(text.written(), key);
    }
    try expectRefused(
        \\{"hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32, "num_attention_heads": 32,
        \\ "num_key_value_heads": 8, "vocab_size": 128256, "max_position_embeddings": 131072, "rms_norm_eps": 1e-05,
        \\ "rope_theta": 500000.0, "hidden_act": "silu", "tie_word_embeddings": false,
        \\ "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}}
    , "low_freq_factor");
}

test "Day-0 refuses what its kernels do not do: GELU, a live window, biases, wide heads" {
    const swaps = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"", "hidden_act" },
        .{ "\"sliding_window\": null", "\"sliding_window\": 4096", "sliding_window" },
        .{ "\"attention_dropout\": 0.0", "\"attention_bias\": true", "attention_bias" },
        .{ "\"attention_dropout\": 0.0", "\"mlp_bias\": true", "mlp_bias" },
        .{ "\"attention_dropout\": 0.0", "\"pretraining_tp\": 2", "pretraining_tp" },
        .{ "\"torch_dtype\": \"bfloat16\"", "\"torch_dtype\": \"float16\"", "torch_dtype" },
        .{ "\"num_attention_heads\": 32", "\"num_attention_heads\": 8", "head_dim up to 256" },
        .{ "\"sliding_window\": null", "\"sliding_window\": null, \"quantization_config\": {}", "quantization_config" },
    };
    for (swaps) |s| {
        const raw = try std.mem.replaceOwned(u8, t.allocator, mistral, s[0], s[1]);
        defer t.allocator.free(raw);
        try expectRefused(raw, s[2]);
    }
    // Qwen2's inert window: a size with use_sliding_window false is admitted
    const qwen = try std.mem.replaceOwned(u8, t.allocator, mistral, "\"sliding_window\": null", "\"sliding_window\": 131072, \"use_sliding_window\": false, \"max_window_layers\": 28");
    defer t.allocator.free(qwen);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    try t.expect((try admit.config(arena.allocator(), qwen, &why)) != null);
}

test "Day-0 reads only its own tensors, BF16, at the config's shapes" {
    const c: admit.Config = .{ .hidden = 64, .intermediate = 192, .layers = 2, .heads = 4, .kv_heads = 2, .head_dim = 16, .vocab = 100, .max_pos = 128, .eps = 1e-5, .rope_theta = 1e4, .llama3 = null, .tie_embeddings = true };
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expect(try admit.tensor(a, c, "model.embed_tokens.weight", true, &.{ 100, 64 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.1.self_attn.k_proj.weight", true, &.{ 32, 64 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mlp.down_proj.weight", true, &.{ 64, 192 }) == null);
    const refused = [_]struct { []const u8, bool, []const usize }{
        .{ "model.layers.0.self_attn.q_norm.weight", true, &.{16} }, // Qwen3's q norm
        .{ "model.layers.0.pre_feedforward_layernorm.weight", true, &.{64} }, // Gemma's extra norms
        .{ "model.layers.2.mlp.up_proj.weight", true, &.{ 192, 64 } }, // past num_hidden_layers
        .{ "model.layers.01.mlp.up_proj.weight", true, &.{ 192, 64 } },
        .{ "lm_head.weight", true, &.{ 100, 64 } }, // tied: the embedding is the head
        .{ "model.layers.0.self_attn.k_proj.weight", true, &.{ 64, 64 } }, // a key projection of the wrong width
        .{ "model.layers.0.self_attn.k_proj.weight", false, &.{ 32, 64 } },
        .{ "model.layers.0.self_attn.rotary_emb.inv_freq", false, &.{8} },
    };
    for (refused) |r| try t.expect(try admit.tensor(a, c, r[0], r[1], r[2]) != null);
    try t.expect(admit.biases(true, true, true) and admit.biases(false, false, false) and !admit.biases(true, false, true));
}
