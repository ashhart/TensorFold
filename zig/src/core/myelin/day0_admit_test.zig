//! Day-0 Universal Admission tests: admits decoder-only families while failing closed on unimplemented ones.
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

test "Day-0 admits plain GQA SiLU config and MHA default kv_heads" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const c = (try admit.config(arena.allocator(), mistral, &why)) orelse return error.Refused;
    try t.expectEqual(@as(u32, 4096), c.hidden);
    try t.expectEqual(@as(u32, 14336), c.intermediate);
    try t.expectEqual(@as(u32, 32), c.layers);
    try t.expectEqual(@as(u32, 32), c.heads);
    try t.expectEqual(@as(u32, 8), c.kv_heads);
    try t.expectEqual(@as(u32, 128), c.head_dim);
    try t.expectEqual(@as(u32, 32768), c.vocab);
    try t.expectEqual(@as(f32, 1000000.0), c.rope_theta);
    try t.expectEqual(admit.Act.silu, c.act);
    try t.expectEqual(admit.RopeKind.default, c.rope.kind);
    try t.expect(!c.tie_embeddings);
    try t.expect(!c.norm_add_one);

    // MHA model omitting num_key_value_heads and tie_word_embeddings defaults cleanly (HF default tie=true).
    const mha =
        \\{"model_type": "llama", "hidden_size": 2048, "intermediate_size": 5632, "num_hidden_layers": 22,
        \\ "num_attention_heads": 32, "vocab_size": 32000, "max_position_embeddings": 4096,
        \\ "rms_norm_eps": 1e-05, "rope_theta": 10000.0}
    ;
    const cm = (try admit.config(arena.allocator(), mha, &why)) orelse return error.Refused;
    try t.expectEqual(@as(u32, 32), cm.kv_heads);
    try t.expect(cm.tie_embeddings);
    try t.expectEqual(admit.Act.silu, cm.act);
}

test "Day-0 admits Gemma 2, Gemma 3 multimodal, Granite, SmolLM3, YaRN, LongRoPE and Qwen3.5 DeltaNet" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "";

    // Gemma 2: gelu_pytorch_tanh, softcapping, alternating sliding window, +1 norm, sqrt(H) embed scale.
    const gemma2 =
        \\{"model_type": "gemma2", "hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 26,
        \\ "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 256000,
        \\ "max_position_embeddings": 8192, "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "hidden_activation": "gelu_pytorch_tanh",
        \\ "query_pre_attn_scalar": 256, "sliding_window": 4096, "final_logit_softcapping": 30.0, "attn_logit_softcapping": 50.0}
    ;
    const g2 = (try admit.config(a, gemma2, &why)) orelse {
        std.debug.print("gemma2 refused: {s}\n", .{why});
        return error.Refused;
    };
    try t.expectEqual(admit.Act.gelu_tanh, g2.act);
    try t.expect(g2.norm_add_one);
    try t.expectEqual(@as(f32, 50.0), g2.attn_logit_softcapping);
    try t.expectEqual(@as(f32, 30.0), g2.final_logit_softcapping);
    try t.expectEqual(@as(u32, 4096), g2.sliding_window);
    try t.expectEqual(admit.LayerKind.sliding_attention, g2.layerKind(0));
    try t.expectEqual(admit.LayerKind.full_attention, g2.layerKind(1));
    try t.expectApproxEqAbs(@as(f32, 1.0 / 16.0), g2.attn_scale, 1e-6);
    try t.expectApproxEqAbs(@sqrt(@as(f32, 2304.0)), g2.scale_embeddings, 1e-4);

    // Gemma 3 multimodal: unwraps text_config, ignores vision_config, local sliding theta, pattern 6.
    const gemma3_mm =
        \\{"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"],
        \\ "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 1152},
        \\ "mm_tokens_per_image": 256, "boi_token_id": 255999, "eoi_token_id": 256000,
        \\ "quantization": {"bits": 4, "group_size": 64},
        \\ "text_config": {"model_type": "gemma3_text", "hidden_size": 2560, "intermediate_size": 10240,
        \\   "num_hidden_layers": 12, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256,
        \\   "vocab_size": 262208, "max_position_embeddings": 131072, "rms_norm_eps": 1e-06,
        \\   "rope_theta": 1000000.0, "rope_local_base_freq": 10000.0, "sliding_window": 1024,
        \\   "sliding_window_pattern": 6, "query_pre_attn_scalar": 256}}
    ;
    const g3 = (try admit.config(a, gemma3_mm, &why)) orelse {
        std.debug.print("gemma3 refused: {s}\n", .{why});
        return error.Refused;
    };
    try t.expectEqual(@as(u32, 2560), g3.hidden);
    try t.expectEqual(@as(f32, 10000.0), g3.rope.local_rope_theta);
    try t.expectEqual(admit.LayerKind.sliding_attention, g3.layerKind(0));
    try t.expectEqual(admit.LayerKind.full_attention, g3.layerKind(5));
    try t.expectEqual(admit.LayerKind.full_attention, g3.layerKind(11));
    try t.expectEqual(@as(u8, 4), g3.quant.?.bits);
    try t.expect(try admit.tensor(a, g3, "vision_tower.vision_model.embeddings.patch_embedding.weight", .bf16, &.{ 1152, 3, 14, 14 }) == null);
    try t.expect(try admit.tensor(a, g3, "language_model.model.layers.0.pre_feedforward_layernorm.weight", .bf16, &.{2560}) == null);

    // Granite: multipliers & logits_scaling.
    const granite =
        \\{"model_type": "granite", "hidden_size": 4096, "intermediate_size": 12800, "num_hidden_layers": 40,
        \\ "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 49155, "max_position_embeddings": 131072,
        \\ "rms_norm_eps": 1e-05, "rope_theta": 10000000.0, "hidden_act": "silu", "tie_word_embeddings": true,
        \\ "attention_multiplier": 0.0078125, "embedding_multiplier": 12.0, "residual_multiplier": 0.22, "logits_scaling": 16.0}
    ;
    const gr = (try admit.config(a, granite, &why)) orelse return error.Refused;
    try t.expectEqual(@as(f32, 12.0), gr.scale_embeddings);
    try t.expectEqual(@as(f32, 0.22), gr.residual_scale);
    try t.expectEqual(@as(f32, 0.0078125), gr.attn_scale);
    try t.expectEqual(@as(f32, 16.0), gr.logits_scaling);

    // YaRN Llama.
    const yarn_llama =
        \\{"model_type": "llama", "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
        \\ "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128256, "max_position_embeddings": 131072,
        \\ "rms_norm_eps": 1e-05, "rope_theta": 500000.0, "hidden_act": "silu", "tie_word_embeddings": false,
        \\ "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}
    ;
    const yl = (try admit.config(a, yarn_llama, &why)) orelse return error.Refused;
    try t.expectEqual(admit.RopeKind.yarn, yl.rope.kind);
    try t.expectEqual(@as(f32, 4.0), yl.rope.factor);

    // SmolLM3 with NoPE layer mask.
    const smollm3 =
        \\{"model_type": "smollm3", "hidden_size": 2048, "intermediate_size": 11008, "num_hidden_layers": 4,
        \\ "num_attention_heads": 16, "num_key_value_heads": 4, "vocab_size": 128256, "max_position_embeddings": 65536,
        \\ "rms_norm_eps": 1e-06, "rope_theta": 5000000.0, "hidden_act": "silu", "no_rope_layers": [1, 1, 1, 0]}
    ;
    const sm = (try admit.config(a, smollm3, &why)) orelse return error.Refused;
    try t.expect(!sm.isNoRope(0));
    try t.expect(sm.isNoRope(3));

    // Qwen3.5 hybrid GatedDeltaNet + full attention + attn_output_gate + partial RoPE + rope_parameters.
    const qwen35 =
        \\{"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "hidden_size": 2048,
        \\ "intermediate_size": 6144, "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
        \\ "head_dim": 256, "vocab_size": 248320, "max_position_embeddings": 262144, "rms_norm_eps": 1e-06,
        \\ "attn_output_gate": true, "hidden_act": "silu",
        \\ "rope_parameters": {"rope_type": "mrope", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
        \\ "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        \\ "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        \\ "linear_num_key_heads": 16, "linear_num_value_heads": 32}}
    ;
    const q35 = (try admit.config(a, qwen35, &why)) orelse {
        std.debug.print("qwen35 refused: {s}\n", .{why});
        return error.Refused;
    };
    try t.expect(q35.attn_output_gate);
    try t.expect(q35.norm_add_one);
    try t.expectEqual(@as(u32, 64), q35.rotDim());
    try t.expect(q35.hasLinearAttn());
    try t.expectEqual(admit.LayerKind.linear_attention, q35.layerKind(0));
    try t.expectEqual(admit.LayerKind.full_attention, q35.layerKind(3));
    try t.expect(try admit.tensor(a, q35, "model.language_model.layers.0.linear_attn.conv1d.weight", .bf16, &.{ 8192, 1, 4 }) == null);
    try t.expect(try admit.tensor(a, q35, "model.language_model.layers.0.linear_attn.A_log", .f32, &.{32}) == null);
    try t.expect(try admit.tensor(a, q35, "model.language_model.layers.3.self_attn.q_proj.weight", .bf16, &.{ 4096, 2048 }) == null);
}

test "Day-0 requires core geometry and refuses unimplemented architectures fail-closed" {
    // Missing core geometry keys.
    for ([_][]const u8{ "rms_norm_eps", "rope_theta", "max_position_embeddings", "vocab_size", "hidden_size" }) |key| {
        var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, mistral, .{});
        defer parsed.deinit();
        _ = parsed.value.object.orderedRemove(key);
        var text: std.Io.Writer.Allocating = .init(t.allocator);
        defer text.deinit();
        try std.json.Stringify.value(parsed.value, .{}, &text.writer);
        try expectRefused(text.written(), key);
    }

    // Missing llama3 field.
    try expectRefused(
        \\{"hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32, "num_attention_heads": 32,
        \\ "num_key_value_heads": 8, "vocab_size": 128256, "max_position_embeddings": 131072, "rms_norm_eps": 1e-05,
        \\ "rope_theta": 500000.0, "hidden_act": "silu", "tie_word_embeddings": false,
        \\ "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}}
    , "low_freq_factor");

    // Cohere ASR v2 encoder-decoder refused by encoder_config.
    try expectRefused(
        \\{"architectures": ["CohereAsrV2ForConditionalGeneration"], "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        \\ "encoder_config": {"model_type": "cohere_asr_v2_encoder", "hidden_size": 1280, "num_hidden_layers": 48},
        \\ "decoder_config": {"model_type": "cohere_asr_v2_decoder", "vocab_size": 16384, "hidden_size": 1024},
        \\ "vocab_size": 16384, "tie_word_embeddings": true, "is_encoder_decoder": true, "decoder_start_token_id": 13764}
    , "\"encoder_config\"");

    // Out-of-spec MLA (kv_lora_rank > 2048 or missing qk dims) refused fail-closed.
    const bad_mla = try std.mem.replaceOwned(u8, t.allocator, mistral, "\"sliding_window\": null", "\"kv_lora_rank\": 4096, \"qk_nope_head_dim\": 128, \"qk_rope_head_dim\": 64");
    defer t.allocator.free(bad_mla);
    try expectRefused(bad_mla, "MLA/DSA");

    // Out-of-spec Mamba-2 (ssm_state_size > 256) and unimplemented families refused fail-closed.
    const bad_mamba = try std.mem.replaceOwned(u8, t.allocator, mistral, "\"sliding_window\": null", "\"ssm_state_size\": 512, \"mamba_num_heads\": 32");
    defer t.allocator.free(bad_mamba);
    try expectRefused(bad_mamba, "Mamba-2/SSM");

    const loop_cfg = try std.mem.replaceOwned(u8, t.allocator, mistral, "\"sliding_window\": null", "\"loop_settings\": {\"steps\": 4}");
    defer t.allocator.free(loop_cfg);
    try expectRefused(loop_cfg, "loop_settings");

    // Invalid geometry, unsupported activation, unsupported quant mode.
    const swaps = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"hidden_act\": \"silu\"", "\"hidden_act\": \"unknown_act\"", "hidden_act" },
        .{ "\"num_attention_heads\": 32", "\"num_attention_heads\": 8", "head_dim up to 256" },
        .{ "\"sliding_window\": null", "\"quantization_config\": {\"quant_method\": \"gptq\", \"bits\": 4, \"group_size\": 128}", "affine" },
        .{ "\"sliding_window\": null", "\"rope_scaling\": {\"rope_type\": \"dynamic\", \"factor\": 2.0}", "dynamic" },
    };
    for (swaps) |s| {
        const raw = try std.mem.replaceOwned(u8, t.allocator, mistral, s[0], s[1]);
        defer t.allocator.free(raw);
        try expectRefused(raw, s[2]);
    }
    // pretraining_tp > 1 (e.g. SmolLM3) is a training-only hint and must be admitted cleanly.
    const tp2_raw = try std.mem.replaceOwned(u8, t.allocator, mistral, "\"attention_dropout\": 0.0", "\"pretraining_tp\": 2");
    defer t.allocator.free(tp2_raw);
    var tp2_arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer tp2_arena.deinit();
    var tp2_why: []const u8 = "";
    _ = (try admit.config(tp2_arena.allocator(), tp2_raw, &tp2_why)) orelse return error.TestUnexpectedResult;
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

test "Day-0 admits MLX 2/3/4/6/8-bit, per-module overrides, sparse/shared MoE and refuses bad quant/MoE" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "";

    const c = (try admit.config(a, qwen3_moe_4bit, &why)) orelse return error.Refused;
    try t.expectEqual(@as(u8, 4), c.quant.?.bits);
    try t.expectEqual(@as(u16, 64), c.quant.?.group);
    try t.expectEqual(@as(u32, 128), c.moe.?.experts);
    try t.expectEqual(@as(u32, 8), c.moe.?.top_k);
    try t.expectEqual(@as(u32, 768), c.moe.?.width);

    // Per-module override + 3-bit + shared expert + dense prefix.
    const custom_moe =
        \\{"model_type": "qwen3_moe", "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 8,
        \\ "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 151936,
        \\ "max_position_embeddings": 32768, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "hidden_act": "silu",
        \\ "num_experts": 64, "num_experts_per_tok": 4, "moe_intermediate_size": 768, "norm_topk_prob": true,
        \\ "first_k_dense_replace": 1, "shared_expert_intermediate_size": 1536, "scoring_func": "sigmoid",
        \\ "quantization": {"group_size": 64, "bits": 3, "model.embed_tokens": {"group_size": 64, "bits": 8}, "lm_head": false}}
    ;
    const cm = (try admit.config(a, custom_moe, &why)) orelse {
        std.debug.print("custom_moe refused: {s}\n", .{why});
        return error.Refused;
    };
    try t.expectEqual(@as(u8, 3), cm.quant.?.bits);
    try t.expect(cm.quant.?.has_overrides);
    try t.expect(!cm.isMoeLayer(0));
    try t.expect(cm.isMoeLayer(1));
    try t.expect(cm.moe.?.sigmoid_router);
    try t.expectEqual(@as(u32, 1536), cm.moe.?.shared_width);

    // Invalid quant & MoE caps still refused cleanly.
    const bad = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"quantization\": {\"group_size\": 64, \"bits\": 4}", "\"quantization\": {\"group_size\": 64, \"bits\": 5}", "2, 3, 4, 6 or 8" },
        .{ "\"quantization\": {\"group_size\": 64, \"bits\": 4}", "\"quantization\": {\"group_size\": 16, \"bits\": 4}", "32, 64 or 128" },
        .{ "\"quantization\": {\"group_size\": 64, \"bits\": 4}", "\"quantization\": {\"group_size\": 64, \"bits\": 4, \"mode\": \"mxfp4\"}", "affine" },
        .{ "\"quantization_config\": {\"group_size\": 64, \"bits\": 4}", "\"quantization_config\": {\"group_size\": 32, \"bits\": 4}", "equal to quantization" },
        .{ "\"num_experts\": 128", "\"num_experts\": 512", "256 experts" },
        .{ "\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 32", "top 1 to 16" },
    };
    for (bad) |cs| {
        const raw = try std.mem.replaceOwned(u8, t.allocator, qwen3_moe_4bit, cs[0], cs[1]);
        defer t.allocator.free(raw);
        try expectRefused(raw, cs[2]);
    }
}

test "Day-0 tensor admission validates shapes, dtypes, fused QKV/GateUp, QK-norm and MoE banks" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "";

    const dense: admit.Config = .{
        .hidden = 64,
        .intermediate = 192,
        .layers = 2,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 16,
        .vocab = 100,
        .max_pos = 128,
        .eps = 1e-5,
        .rope_theta = 1e4,
        .tie_embeddings = true,
    };
    const dense_ok = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.embed_tokens.weight", .f16, &.{ 100, 64 } },
        .{ "lm_head.weight", .bf16, &.{ 100, 64 } },
        .{ "model.layers.0.self_attn.qkv_proj.weight", .bf16, &.{ 128, 64 } },
        .{ "model.layers.0.mlp.gate_up_proj.weight", .bf16, &.{ 384, 64 } },
        .{ "model.layers.0.self_attn.q_norm.weight", .bf16, &.{16} },
        .{ "model.layers.0.self_attn.q_norm.weight", .bf16, &.{64} }, // OLMo2 full-width q_norm
        .{ "model.layers.0.pre_feedforward_layernorm.weight", .f32, &.{64} },
        .{ "model.layers.0.self_attn.rotary_emb.inv_freq", .f32, &.{8} }, // ignored cleanly
    };
    for (dense_ok) |r| if (try admit.tensor(a, dense, r[0], r[1], r[2])) |no| {
        std.debug.print("refused {s}: {s}\n", .{ r[0], no });
        return error.Refused;
    };

    const dense_bad = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.layers.2.mlp.up_proj.weight", .bf16, &.{ 192, 64 } }, // past num_hidden_layers
        .{ "model.layers.01.mlp.up_proj.weight", .bf16, &.{ 192, 64 } },
        .{ "model.layers.0.self_attn.k_proj.weight", .bf16, &.{ 64, 64 } }, // wrong width
        .{ "model.layers.0.self_attn.k_proj.weight", .other, &.{ 32, 64 } },
        .{ "model.layers.0.self_attn.k_proj.weight", .u32, &.{ 32, 8 } }, // codes without quant
        .{ "model.layers.0.mlp.gate.weight", .bf16, &.{ 8, 64 } }, // router in dense model
    };
    for (dense_bad) |r| try t.expect(try admit.tensor(a, dense, r[0], r[1], r[2]) != null);

    const c = (try admit.config(a, qwen3_moe_4bit, &why)) orelse return error.Refused;
    const moe_ok = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.embed_tokens.weight", .u32, &.{ 151936, 256 } },
        .{ "model.layers.0.mlp.experts.127.down_proj.weight", .u32, &.{ 2048, 96 } },
        .{ "model.layers.3.mlp.switch_mlp.up_proj.weight", .u32, &.{ 128, 768, 256 } },
        .{ "model.layers.0.self_attn.q_proj.weight", .bf16, &.{ 4096, 2048 } },
    };
    for (moe_ok) |r| if (try admit.tensor(a, c, r[0], r[1], r[2])) |no| {
        std.debug.print("refused {s}: {s}\n", .{ r[0], no });
        return error.Refused;
    };
    const moe_bad = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.layers.0.mlp.experts.128.up_proj.weight", .u32, &.{ 768, 256 } },
        .{ "model.layers.0.mlp.experts.0.up_proj.weight", .u32, &.{ 768, 512 } }, // 8-bit without override
        .{ "model.layers.0.mlp.experts.0.up_proj.scales", .bf16, &.{ 768, 24 } },
        .{ "model.layers.0.mlp.gate_proj.weight", .u32, &.{ 6144, 256 } },
        .{ "model.layers.0.self_attn.q_norm.weight", .u32, &.{128} },
    };
    for (moe_bad) |r| try t.expect(try admit.tensor(a, c, r[0], r[1], r[2]) != null);
    try t.expect(admit.biases(true, true, true) and admit.biases(false, false, false) and !admit.biases(true, false, true));
}
