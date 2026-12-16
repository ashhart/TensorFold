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

test "Day-0 reads only its own tensors, at the config's dtypes and shapes" {
    const c: admit.Config = .{ .hidden = 64, .intermediate = 192, .layers = 2, .heads = 4, .kv_heads = 2, .head_dim = 16, .vocab = 100, .max_pos = 128, .eps = 1e-5, .rope_theta = 1e4, .llama3 = null, .tie_embeddings = true };
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expect(try admit.tensor(a, c, "model.embed_tokens.weight", .bf16, &.{ 100, 64 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.1.self_attn.k_proj.weight", .bf16, &.{ 32, 64 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mlp.down_proj.weight", .bf16, &.{ 64, 192 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.self_attn.q_norm.weight", .bf16, &.{16}) == null); // Qwen3's q norm
    const refused = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.layers.0.self_attn.q_norm.weight", .bf16, &.{64} }, // a q norm wider than a head
        .{ "model.layers.0.pre_feedforward_layernorm.weight", .bf16, &.{64} }, // Gemma's extra norms
        .{ "model.layers.2.mlp.up_proj.weight", .bf16, &.{ 192, 64 } }, // past num_hidden_layers
        .{ "model.layers.01.mlp.up_proj.weight", .bf16, &.{ 192, 64 } },
        .{ "lm_head.weight", .bf16, &.{ 100, 64 } }, // tied: the embedding is the head
        .{ "model.layers.0.self_attn.k_proj.weight", .bf16, &.{ 64, 64 } }, // a key projection of the wrong width
        .{ "model.layers.0.self_attn.k_proj.weight", .other, &.{ 32, 64 } },
        .{ "model.layers.0.self_attn.k_proj.weight", .u32, &.{ 32, 8 } }, // codes in a model with no quantization
        .{ "model.layers.0.self_attn.k_proj.scales", .bf16, &.{ 32, 1 } },
        .{ "model.layers.0.mlp.gate.weight", .bf16, &.{ 8, 64 } }, // a router in a dense model
        .{ "model.layers.0.self_attn.rotary_emb.inv_freq", .other, &.{8} },
    };
    for (refused) |r| try t.expect(try admit.tensor(a, c, r[0], r[1], r[2]) != null);
    try t.expect(admit.biases(true, true, true) and admit.biases(false, false, false) and !admit.biases(true, false, true));
}

const qwen3_moe_4bit =
    \\{"model_type": "qwen3_moe", "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 48,
    \\ "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 151936,
    \\ "max_position_embeddings": 40960, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "hidden_act": "silu",
    \\ "tie_word_embeddings": false, "attention_bias": false, "num_experts": 128, "num_experts_per_tok": 8,
    \\ "moe_intermediate_size": 768, "norm_topk_prob": true, "decoder_sparse_step": 1, "mlp_only_layers": [],
    \\ "router_aux_loss_coef": 0.001, "output_router_logits": false, "use_sliding_window": false, "sliding_window": null,
    \\ "max_window_layers": 48, "quantization": {"group_size": 64, "bits": 4}, "quantization_config": {"group_size": 64, "bits": 4}}
;

test "Day-0 admits MLX affine 4/8-bit and Top-K experts, each value given" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const c = (try admit.config(arena.allocator(), qwen3_moe_4bit, &why)) orelse {
        std.debug.print("refused: {s}\n", .{why});
        return error.Refused;
    };
    try t.expectEqual(admit.Quant{ .bits = 4, .group = 64 }, c.quant.?);
    try t.expectEqual(admit.Moe{ .experts = 128, .top_k = 8, .width = 768, .norm_topk = true }, c.moe.?);
    const mixtral = try std.mem.replaceOwned(u8, t.allocator, mistral, "\"sliding_window\": null", "\"sliding_window\": null, \"num_local_experts\": 8, \"num_experts_per_tok\": 2");
    defer t.allocator.free(mixtral);
    const m = (try admit.config(arena.allocator(), mixtral, &why)) orelse return error.Refused;
    try t.expectEqual(admit.Moe{ .experts = 8, .top_k = 2, .width = 14336, .norm_topk = true }, m.moe.?);
}

test "Day-0 refuses quantization and experts its kernels do not do, by name" {
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"quantization\": {\"group_size\": 64, \"bits\": 4}", "\"quantization\": {\"group_size\": 64, \"bits\": 4, \"model.layers.0.mlp.gate\": {\"group_size\": 64, \"bits\": 8}}", "model.layers.0.mlp.gate" },
        .{ "\"quantization\": {\"group_size\": 64, \"bits\": 4}", "\"quantization\": {\"group_size\": 64, \"bits\": 3}", "4 or 8" },
        .{ "\"quantization\": {\"group_size\": 64, \"bits\": 4}", "\"quantization\": {\"group_size\": 16, \"bits\": 4}", "32, 64 or 128" },
        .{ "\"quantization\": {\"group_size\": 64, \"bits\": 4}", "\"quantization\": {\"group_size\": 64, \"bits\": 4, \"mode\": \"mxfp4\"}", "affine" },
        .{ "\"quantization_config\": {\"group_size\": 64, \"bits\": 4}", "\"quantization_config\": {\"group_size\": 32, \"bits\": 4}", "equal to quantization" },
        .{ "\"norm_topk_prob\": true, ", "", "norm_topk_prob" },
        .{ "\"num_experts\": 128", "\"num_experts\": 512", "256 experts" },
        .{ "\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 32", "top 1 to 16" },
        .{ "\"mlp_only_layers\": []", "\"mlp_only_layers\": [0]", "mlp_only_layers" },
        .{ "\"decoder_sparse_step\": 1", "\"decoder_sparse_step\": 2", "decoder_sparse_step" },
        .{ "\"router_aux_loss_coef\": 0.001", "\"shared_expert_intermediate_size\": 5632", "shared_expert_intermediate_size" },
    };
    for (cases) |cs| {
        const raw = try std.mem.replaceOwned(u8, t.allocator, qwen3_moe_4bit, cs[0], cs[1]);
        defer t.allocator.free(raw);
        try t.expect(!std.mem.eql(u8, raw, qwen3_moe_4bit));
        try expectRefused(raw, cs[2]);
    }
    const dense_moe_key = try std.mem.replaceOwned(u8, t.allocator, mistral, "\"sliding_window\": null", "\"sliding_window\": null, \"num_experts_per_tok\": 2");
    defer t.allocator.free(dense_moe_key);
    try expectRefused(dense_moe_key, "num_experts_per_tok");
}

test "Day-0 reads MLX codes, scales and biases and expert banks at the config's shapes only" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "";
    const c = (try admit.config(a, qwen3_moe_4bit, &why)) orelse return error.Refused;
    const ok = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.embed_tokens.weight", .u32, &.{ 151936, 256 } }, // 2048 inputs of 4 bits: 256 words
        .{ "model.embed_tokens.scales", .bf16, &.{ 151936, 32 } },
        .{ "lm_head.biases", .bf16, &.{ 151936, 32 } },
        .{ "model.layers.47.self_attn.o_proj.weight", .u32, &.{ 2048, 512 } },
        .{ "model.layers.0.self_attn.k_norm.weight", .bf16, &.{128} },
        .{ "model.layers.0.mlp.gate.weight", .u32, &.{ 128, 256 } },
        .{ "model.layers.0.mlp.experts.127.down_proj.weight", .u32, &.{ 2048, 96 } },
        .{ "model.layers.0.mlp.experts.0.gate_proj.scales", .bf16, &.{ 768, 32 } },
        .{ "model.layers.3.mlp.switch_mlp.up_proj.weight", .u32, &.{ 128, 768, 256 } },
        .{ "model.layers.3.mlp.switch_mlp.down_proj.biases", .bf16, &.{ 128, 2048, 12 } },
        .{ "model.layers.0.self_attn.q_proj.weight", .bf16, &.{ 4096, 2048 } }, // a layer MLX left in BF16
    };
    for (ok) |r| if (try admit.tensor(a, c, r[0], r[1], r[2])) |no| {
        std.debug.print("refused {s}: {s}\n", .{ r[0], no });
        return error.Refused;
    };
    const refused = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.layers.0.mlp.experts.128.up_proj.weight", .u32, &.{ 768, 256 } }, // past num_experts
        .{ "model.layers.0.mlp.experts.0.up_proj.weight", .u32, &.{ 768, 512 } }, // 8-bit codes in a 4-bit model
        .{ "model.layers.0.mlp.experts.0.up_proj.scales", .bf16, &.{ 768, 24 } }, // a group width other than 64
        .{ "model.layers.0.mlp.gate_proj.weight", .u32, &.{ 6144, 256 } }, // a dense MLP in an experts model
        .{ "model.layers.0.mlp.shared_expert.gate_proj.weight", .u32, &.{ 5632, 256 } },
        .{ "model.layers.0.self_attn.q_norm.weight", .u32, &.{128} },
        .{ "model.layers.3.mlp.switch_mlp.up_proj.weight", .u32, &.{ 64, 768, 256 } },
    };
    for (refused) |r| try t.expect(try admit.tensor(a, c, r[0], r[1], r[2]) != null);
}

test "Day-0 refuses an encoder-decoder speech checkpoint (Cohere ASR v2) by its encoder_config" {
    // cohere-transcribe-2.0's top level as released: Day-0 runs decoder-only text models, not a Conformer encoder
    try expectRefused(
        \\{"architectures": ["CohereAsrV2ForConditionalGeneration"], "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        \\ "encoder_config": {"model_type": "cohere_asr_v2_encoder", "hidden_size": 1280, "num_hidden_layers": 48},
        \\ "decoder_config": {"model_type": "cohere_asr_v2_decoder", "vocab_size": 16384, "hidden_size": 1024},
        \\ "vocab_size": 16384, "tie_word_embeddings": true, "is_encoder_decoder": true, "decoder_start_token_id": 13764}
    , "\"encoder_config\"");
}
