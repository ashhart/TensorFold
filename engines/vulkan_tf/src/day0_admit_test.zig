//! Host unit tests for Vulkan Day-0 universal config.json + safetensors tensor admission.
const std = @import("std");
const admit = @import("day0_admit.zig");

fn mustAdmit(json_text: []const u8) !struct { arena: std.heap.ArenaAllocator, cfg: admit.Config } {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    errdefer arena.deinit();
    var why: []const u8 = "";
    const cfg = (try admit.config(arena.allocator(), json_text, &why)) orelse {
        std.debug.print("unexpected Day-0 refusal: {s}\n", .{why});
        return error.UnexpectedRefusal;
    };
    return .{ .arena = arena, .cfg = cfg };
}

fn mustRefuse(json_text: []const u8, needle: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const cfg = try admit.config(arena.allocator(), json_text, &why);
    try std.testing.expect(cfg == null);
    try std.testing.expect(std.mem.indexOf(u8, why, needle) != null);
}

fn expectTensorOk(c: admit.Config, name: []const u8, d: admit.Dtype, shape: []const usize) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const res = try admit.tensor(arena.allocator(), c, name, d, shape);
    if (res) |why| {
        std.debug.print("unexpected tensor refusal for {s}: {s}\n", .{ name, why });
        return error.UnexpectedTensorRefusal;
    }
}

fn expectTensorRefused(c: admit.Config, name: []const u8, d: admit.Dtype, shape: []const usize) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const res = try admit.tensor(arena.allocator(), c, name, d, shape);
    try std.testing.expect(res != null);
}

test "day0 admit: llama defaults tie_word_embeddings true and parses llama3 rope" {
    const json =
        \\{
        \\  "model_type": "llama",
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 8192,
        \\  "num_hidden_layers": 16,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 8,
        \\  "vocab_size": 128256,
        \\  "max_position_embeddings": 131072,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_theta": 500000.0,
        \\  "hidden_act": "silu",
        \\  "torch_dtype": "bfloat16",
        \\  "eos_token_id": [128001, 128009],
        \\  "rope_scaling": {
        \\    "rope_type": "llama3",
        \\    "factor": 32.0,
        \\    "low_freq_factor": 1.0,
        \\    "high_freq_factor": 4.0,
        \\    "original_max_position_embeddings": 8192
        \\  }
        \\}
    ;
    var r = try mustAdmit(json);
    defer r.arena.deinit();
    try std.testing.expect(r.cfg.tie_embeddings);
    try std.testing.expectEqual(@as(u32, 64), r.cfg.head_dim);
    try std.testing.expectEqual(admit.RopeKind.llama3, r.cfg.rope.kind);
    try std.testing.expectEqual(@as(usize, 2), r.cfg.eos_count);
    try std.testing.expectEqual(@as(u32, 128001), r.cfg.eos_ids[0]);
    try std.testing.expectEqual(@as(u32, 128009), r.cfg.eos_ids[1]);
    try expectTensorOk(r.cfg, "model.embed_tokens.weight", .bf16, &.{ 128256, 2048 });
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.q_proj.weight", .bf16, &.{ 2048, 2048 });
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.k_proj.weight", .bf16, &.{ 512, 2048 });
    try expectTensorOk(r.cfg, "model.layers.15.mlp.down_proj.weight", .bf16, &.{ 2048, 8192 });
    try expectTensorRefused(r.cfg, "model.layers.16.mlp.down_proj.weight", .bf16, &.{ 2048, 8192 });
}

test "day0 admit: olmo2 post-norm and qk-norm tensors" {
    const json =
        \\{
        \\  "model_type": "olmo2",
        \\  "hidden_size": 4096,
        \\  "intermediate_size": 11008,
        \\  "num_hidden_layers": 32,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 32,
        \\  "vocab_size": 100352,
        \\  "max_position_embeddings": 4096,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 500000.0,
        \\  "hidden_act": "silu",
        \\  "tie_word_embeddings": false
        \\}
    ;
    var r = try mustAdmit(json);
    defer r.arena.deinit();
    try std.testing.expect(!r.cfg.tie_embeddings);
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.q_norm.weight", .bf16, &.{4096});
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.k_norm.weight", .bf16, &.{4096});
    try expectTensorOk(r.cfg, "model.layers.0.post_attention_layernorm.weight", .bf16, &.{4096});
    try expectTensorOk(r.cfg, "model.layers.0.post_feedforward_layernorm.weight", .bf16, &.{4096});
    try expectTensorOk(r.cfg, "lm_head.weight", .bf16, &.{ 100352, 4096 });
}

test "day0 admit: phi3 longrope and fused qkv/gate_up projections" {
    const json =
        \\{
        \\  "model_type": "phi3",
        \\  "hidden_size": 3072,
        \\  "intermediate_size": 8192,
        \\  "num_hidden_layers": 32,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 32,
        \\  "vocab_size": 32064,
        \\  "max_position_embeddings": 131072,
        \\  "original_max_position_embeddings": 8192,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_theta": 10000.0,
        \\  "hidden_act": "silu",
        \\  "torch_dtype": "float16",
        \\  "eos_token_id": 32000,
        \\  "rope_scaling": {
        \\    "type": "longrope",
        \\    "short_factor": [1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],
        \\    "long_factor": [1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5]
        \\  }
        \\}
    ;
    var r = try mustAdmit(json);
    defer r.arena.deinit();
    try std.testing.expectEqual(admit.RopeKind.longrope, r.cfg.rope.kind);
    try std.testing.expectApproxEqAbs(@as(f32, 8192.0), r.cfg.rope.orig_max_pos, 1e-5);
    try std.testing.expectEqual(admit.Dtype.f16, r.cfg.dtype);
    try std.testing.expectEqual(@as(usize, 1), r.cfg.eos_count);
    try std.testing.expectEqual(@as(u32, 32000), r.cfg.eos_ids[0]);
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.qkv_proj.weight", .bf16, &.{ 9216, 3072 });
    try expectTensorOk(r.cfg, "model.layers.0.mlp.gate_up_proj.weight", .bf16, &.{ 16384, 3072 });
}

test "day0 admit: gemma3_text unwraps text_config, softcaps, (1+w) norm, ignores vision" {
    const json =
        \\{
        \\  "model_type": "gemma3",
        \\  "vision_config": {"hidden_size": 1152},
        \\  "text_config": {
        \\    "model_type": "gemma3_text",
        \\    "hidden_size": 2560,
        \\    "intermediate_size": 10240,
        \\    "num_hidden_layers": 34,
        \\    "num_attention_heads": 8,
        \\    "num_key_value_heads": 4,
        \\    "head_dim": 256,
        \\    "vocab_size": 262208,
        \\    "max_position_embeddings": 131072,
        \\    "rms_norm_eps": 1e-6,
        \\    "rope_theta": 1000000.0,
        \\    "rope_local_base_freq": 10000.0,
        \\    "hidden_activation": "gelu_pytorch_tanh",
        \\    "sliding_window": 1024,
        \\    "sliding_window_pattern": 6,
        \\    "query_pre_attn_scalar": 256,
        \\    "attn_logit_softcapping": 50.0,
        \\    "final_logit_softcapping": 30.0
        \\  }
        \\}
    ;
    var r = try mustAdmit(json);
    defer r.arena.deinit();
    try std.testing.expect(r.cfg.norm_add_one);
    try std.testing.expectEqual(admit.Act.gelu_tanh, r.cfg.act);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), r.cfg.attn_logit_softcapping, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), r.cfg.final_logit_softcapping, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 10000.0), r.cfg.rope.local_rope_theta, 1e-3);
    try std.testing.expectEqual(admit.LayerKind.sliding_attention, r.cfg.layerKind(0));
    try std.testing.expectEqual(admit.LayerKind.full_attention, r.cfg.layerKind(5));
    try expectTensorOk(r.cfg, "vision_tower.encoder.layers.0.weight", .bf16, &.{ 1152, 1152 });
    try expectTensorOk(r.cfg, "multi_modal_projector.linear.weight", .bf16, &.{ 2560, 1152 });
    try expectTensorOk(r.cfg, "language_model.model.layers.0.pre_feedforward_layernorm.weight", .bf16, &.{2560});
}

test "day0 admit: smollm3 NoPE interval and granite MuP multipliers" {
    const smol =
        \\{
        \\  "model_type": "smollm3",
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 11008,
        \\  "num_hidden_layers": 12,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 4,
        \\  "vocab_size": 128256,
        \\  "max_position_embeddings": 65536,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 2000000.0,
        \\  "hidden_act": "silu",
        \\  "no_rope_layer_interval": 4
        \\}
    ;
    var rs = try mustAdmit(smol);
    defer rs.arena.deinit();
    try std.testing.expect(!rs.cfg.isNoRope(0));
    try std.testing.expect(rs.cfg.isNoRope(3));
    try std.testing.expect(rs.cfg.isNoRope(7));

    const granite =
        \\{
        \\  "model_type": "granite",
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 8192,
        \\  "num_hidden_layers": 24,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 8,
        \\  "vocab_size": 49155,
        \\  "max_position_embeddings": 131072,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_theta": 10000.0,
        \\  "hidden_act": "silu",
        \\  "embedding_multiplier": 12.0,
        \\  "residual_multiplier": 0.22,
        \\  "attention_multiplier": 0.015625,
        \\  "logits_scaling": 8.0
        \\}
    ;
    var rg = try mustAdmit(granite);
    defer rg.arena.deinit();
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), rg.cfg.scale_embeddings, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.22), rg.cfg.residual_scale, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.015625), rg.cfg.attn_scale, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), rg.cfg.logits_scaling, 1e-5);
}

test "day0 admit: qwen3 yarn, qwen3_5 gated deltanet + mtp ignore, mixtral moe" {
    const qwen3 =
        \\{
        \\  "model_type": "qwen3",
        \\  "hidden_size": 2560,
        \\  "intermediate_size": 9728,
        \\  "num_hidden_layers": 36,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "vocab_size": 151936,
        \\  "max_position_embeddings": 131072,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 1000000.0,
        \\  "hidden_act": "silu",
        \\  "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
        \\}
    ;
    var r3 = try mustAdmit(qwen3);
    defer r3.arena.deinit();
    try std.testing.expectEqual(admit.RopeKind.yarn, r3.cfg.rope.kind);

    const qwen35 =
        \\{
        \\  "model_type": "qwen3_5",
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 6144,
        \\  "num_hidden_layers": 4,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 128,
        \\  "vocab_size": 248320,
        \\  "max_position_embeddings": 262144,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 10000000.0,
        \\  "partial_rotary_factor": 0.25,
        \\  "hidden_act": "silu",
        \\  "attn_output_gate": true,
        \\  "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        \\  "linear_conv_kernel_dim": 4,
        \\  "linear_num_key_heads": 16,
        \\  "linear_num_value_heads": 32,
        \\  "linear_key_head_dim": 128,
        \\  "linear_value_head_dim": 128
        \\}
    ;
    var r35 = try mustAdmit(qwen35);
    defer r35.arena.deinit();
    try std.testing.expectEqual(@as(u32, 32), r35.cfg.rotDim());
    try std.testing.expectEqual(admit.LayerKind.linear_attention, r35.cfg.layerKind(0));
    try std.testing.expectEqual(admit.LayerKind.full_attention, r35.cfg.layerKind(3));
    try expectTensorOk(r35.cfg, "model.layers.0.linear_attn.in_proj_qkv.weight", .bf16, &.{ 8192, 2048 });
    try expectTensorOk(r35.cfg, "model.layers.0.linear_attn.A_log", .f32, &.{32});
    try expectTensorOk(r35.cfg, "model.layers.3.self_attn.q_proj.weight", .bf16, &.{ 4096, 2048 });
    try expectTensorOk(r35.cfg, "mtp.layers.0.self_attn.q_proj.weight", .bf16, &.{ 2048, 2048 });

    const mixtral =
        \\{
        \\  "model_type": "mixtral",
        \\  "hidden_size": 4096,
        \\  "intermediate_size": 14336,
        \\  "num_hidden_layers": 32,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 8,
        \\  "vocab_size": 32000,
        \\  "max_position_embeddings": 32768,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_theta": 1000000.0,
        \\  "hidden_act": "silu",
        \\  "num_local_experts": 8,
        \\  "num_experts_per_tok": 2
        \\}
    ;
    var rm = try mustAdmit(mixtral);
    defer rm.arena.deinit();
    try std.testing.expect(rm.cfg.moe != null);
    try expectTensorOk(rm.cfg, "model.layers.0.block_sparse_moe.gate.weight", .bf16, &.{ 8, 4096 });
    try expectTensorOk(rm.cfg, "model.layers.0.block_sparse_moe.experts.7.w1.weight", .bf16, &.{ 14336, 4096 });
}

test "day0 admit: muse_glimmer qk_scale_factor, output_multiplier, and self_attn.gate_proj" {
    const muse =
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "hidden_size": 4096,
        \\  "intermediate_size": 14336,
        \\  "num_hidden_layers": 28,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "vocab_size": 128000,
        \\  "max_position_embeddings": 65536,
        \\  "rms_norm_eps": 1e-6,
        \\  "post_norm_eps": 1e-5,
        \\  "rope_theta": 1000000.0,
        \\  "hidden_act": "silu",
        \\  "qk_scale_factor": 1.25,
        \\  "output_multiplier": 0.5,
        \\  "tie_word_embeddings": false
        \\}
    ;
    var r = try mustAdmit(muse);
    defer r.arena.deinit();
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), r.cfg.qk_scale_factor, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), r.cfg.output_multiplier, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), r.cfg.post_norm_eps, 1e-7);
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.gate_proj.weight", .bf16, &.{ 4096, 4096 });
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.gate_proj.weight", .bf16, &.{ 32, 4096 });
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.gate_proj.bias", .bf16, &.{32});
    try expectTensorRefused(r.cfg, "model.layers.0.self_attn.gate_proj.weight", .bf16, &.{ 64, 4096 });
}

test "day0 admit: MLX affine 2/3/4/6/8-bit + overrides and GGUF Q4_K/Q8_0" {
    const q4 =
        \\{
        \\  "model_type": "llama",
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 6144,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 4,
        \\  "vocab_size": 32000,
        \\  "max_position_embeddings": 4096,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_theta": 10000.0,
        \\  "hidden_act": "silu",
        \\  "quantization": {"bits": 4, "group_size": 64, "model.embed_tokens": {"bits": 8, "group_size": 64}}
        \\}
    ;
    var r = try mustAdmit(q4);
    defer r.arena.deinit();
    try std.testing.expect(r.cfg.quant != null);
    try std.testing.expect(r.cfg.quant.?.has_overrides);
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.q_proj.weight", .u32, &.{ 2048, 256 });
    try expectTensorOk(r.cfg, "model.layers.0.self_attn.q_proj.scales", .bf16, &.{ 2048, 32 });
    try expectTensorOk(r.cfg, "model.embed_tokens.weight", .u32, &.{ 32000, 512 });
    try expectTensorOk(r.cfg, "model.layers.0.mlp.gate_proj.weight", .q4_k, &.{ 6144, 2048 });
    try expectTensorOk(r.cfg, "model.layers.0.mlp.up_proj.weight", .q8_0, &.{ 6144, 2048 });
}

test "day0 admit: fail-closed refusals for unsupported architectures" {
    const base =
        \\"hidden_size":1024,"intermediate_size":4096,"num_hidden_layers":4,"num_attention_heads":16,
        \\"num_key_value_heads":4,"vocab_size":32000,"max_position_embeddings":4096,
        \\"rms_norm_eps":1e-5,"rope_theta":10000.0,"hidden_act":"silu"
    ;
    try mustRefuse("{\"is_encoder_decoder\":true," ++ base ++ "}", "is_encoder_decoder");
    try mustRefuse("{\"kv_lora_rank\":512," ++ base ++ "}", "kv_lora_rank");
    try mustRefuse("{\"state_size\":16," ++ base ++ "}", "state_size");
    try mustRefuse("{\"alibi\":true," ++ base ++ "}", "alibi");
    try mustRefuse("{\"cross_attention_layers\":[3]," ++ base ++ "}", "cross_attention_layers");
    try mustRefuse("{\"rope_scaling\":{\"rope_type\":\"unknown_rope\"}," ++ base ++ "}", "unknown_rope");
    try std.testing.expect(admit.biases(true, true, true));
    try std.testing.expect(admit.biases(false, false, false));
    try std.testing.expect(!admit.biases(true, false, false));
}
