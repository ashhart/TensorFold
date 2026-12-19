const std = @import("std");
const config = @import("config.zig");
const index = @import("index.zig");

test "admitHip checks uniform FP8 PLE and exact BF16 projection element deltas" {
    const a = std.testing.allocator;
    var c = try config.parse(a, @embedFile("fixtures/config.json"));
    defer c.deinit();
    const bytes = @embedFile("fixtures/index.json");
    const hf_model = try std.mem.replaceOwned(u8, a, bytes, "\"language_model.model.", "\"model.language_model.");
    defer a.free(hf_model);
    const hf_nested = try std.mem.replaceOwned(u8, a, hf_model, "\"language_model.lm_head.", "\"lm_head.");
    defer a.free(hf_nested);
    // mixed FP8 + MLX PLE shards are refused at admission (before device weight upload)
    const fp8_mix_1 = try std.mem.replaceOwned(u8, a, hf_nested, "ngram_embedding.shard_0.scales", "ngram_embedding.shard_0.weight_scale_inv");
    defer a.free(fp8_mix_1);
    const fp8_mix = try std.mem.replaceOwned(u8, a, fp8_mix_1, "ngram_embedding.shard_0.biases", "ngram_embedding.shard_0.unused");
    defer a.free(fp8_mix);
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHip(a, fp8_mix, &c));
    // uniform FP8 PLE (per-shard weight_scale_inv or shared weight_scale) is admitted and flagged
    var fp8_all = try a.dupe(u8, hf_nested);
    defer a.free(fp8_all);
    for (0..c.ngram_shards) |si| {
        var b1: [64]u8 = undefined;
        var b2: [64]u8 = undefined;
        const old_s = try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.scales", .{si});
        const new_s = try std.fmt.bufPrint(&b2, "ngram_embedding.shard_{d}.weight_scale_inv", .{si});
        const tmp1 = try std.mem.replaceOwned(u8, a, fp8_all, old_s, new_s);
        defer a.free(tmp1);
        const old_b = try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.biases", .{si});
        const new_b = try std.fmt.bufPrint(&b2, "ngram_embedding.shard_{d}.unused", .{si});
        const tmp2 = try std.mem.replaceOwned(u8, a, tmp1, old_b, new_b);
        a.free(fp8_all);
        fp8_all = tmp2;
    }
    try std.testing.expect((try index.admitHip(a, fp8_all, &c)).fp8_ple);
    const fp8_shared_s = try std.mem.replaceOwned(u8, a, fp8_all, "ngram_embedding.shard_0.weight_scale_inv", "ngram_embedding.weight_scale");
    defer a.free(fp8_shared_s);
    try std.testing.expect((try index.admitHip(a, fp8_shared_s, &c)).fp8_ple);
    const fp8_ambig = try std.mem.replaceOwned(u8, a, fp8_all, "ngram_embedding.shard_0.unused", "ngram_embedding.shard_0.weight_scale");
    defer a.free(fp8_ambig);
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHip(a, fp8_ambig, &c));
    // dense BF16 projection in a category still validates later projections and counts exact elements
    const dense_k1 = try std.mem.replaceOwned(u8, a, bytes, "model.hyper_connection_mixer.input_mix_weight_down.scales", "model.hyper_connection_mixer.input_mix_weight_down.unused_s");
    defer a.free(dense_k1);
    const dense_k2 = try std.mem.replaceOwned(u8, a, dense_k1, "model.hyper_connection_mixer.input_mix_weight_down.biases", "model.hyper_connection_mixer.input_mix_weight_down.unused_b");
    defer a.free(dense_k2);
    const inv_dense = try index.admit(a, dense_k2, &c);
    try std.testing.expectEqual(@as(u64, c.hc_lowrank) * (try c.wide()), inv_dense.bf16_replicated_elems);
    const dense_miss = try std.mem.replaceOwned(u8, a, dense_k2, "model.hyper_connection_mixer.input_mix_weight_up.weight", "model.hyper_connection_mixer.input_mix_weight_up.missing");
    defer a.free(dense_miss);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, dense_miss, &c));
}

test "admitHip admits per-expert NVFP4 with 3D-BF16 MTP skipped while strict admit rejects it" {
    const a = std.testing.allocator;
    const cfg_json =
        \\{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":1,"layer_types":["full_attention"],
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32,
        \\"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"rms_norm_eps":1e-6,
        \\"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"hc_count":4,"hc_lowrank":256,"ple_embed_dim":2048,"ple_layer_ids":[1],"ngram_size":3,"heads_per_ngram":8,
        \\"split_ngram_parts":2,"vocab_size":248320,"mtp":{"num_hidden_layers":1,"layer_types":["full_attention"]},
        \\"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","config_groups":{"g0":{"weights":{"num_bits":4,"type":"float","group_size":16},"targets":["model.language_model.layers.0.mlp.experts"]}}}}
    ;
    var c = try config.parseHip(a, cfg_json);
    defer c.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"weight_map\":{");
    var first = true;
    const add = struct {
        fn f(o: *std.ArrayList(u8), alloc: std.mem.Allocator, fst: *bool, k: []const u8) !void {
            try o.print(alloc, "{s}\"{s}\":\"m.safetensors\"", .{ if (fst.*) "" else ",", k });
            fst.* = false;
        }
    }.f;
    for ([_][]const u8{
        "model.language_model.embed_tokens.weight",                                         "lm_head.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",                       "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",           "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",   "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
        "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",  "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight",    "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",                      "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",                   "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",                            "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",                            "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.self_attn.indexer.index_qk_proj.weight",             "model.language_model.layers.0.self_attn.q_norm.weight",
        "model.language_model.layers.0.self_attn.k_norm.weight",                            "model.language_model.layers.0.self_attn.indexer.q_layernorm.weight",
        "model.language_model.layers.0.self_attn.indexer.k_layernorm.weight",               "model.language_model.layers.0.ple.conv1d.weight",
        "model.language_model.layers.0.ple.norm_conv.weight",                               "model.language_model.layers.0.ple.norm_key.weight",
        "model.language_model.layers.0.ple.norm_query.weight",                              "model.language_model.layers.0.ple.key_proj.weight",
        "model.language_model.layers.0.ple.value_proj.weight",                              "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale",
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",   "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight",
        "mtp.layers.0.mlp.experts.gate_up_proj",                                            "mtp.layers.0.mlp.experts.down_proj",
    }) |k| try add(&out, a, &first, k);
    for (0..2) |e| for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |p| for ([_][]const u8{ "weight", "weight_scale", "weight_scale_2" }) |s| {
        var b: [160]u8 = undefined;
        try add(&out, a, &first, try std.fmt.bufPrint(&b, "model.language_model.layers.0.mlp.experts.{d}.{s}.{s}", .{ e, p, s }));
    };
    try out.appendSlice(a, "}}");
    const inv = try index.admitHip(a, out.items, &c);
    try std.testing.expectEqual(index.ExpertLayout.per_expert_nvfp4, inv.expert_layout);
    try std.testing.expect(!inv.has_mtp);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, out.items, &c));
    const missing = try std.mem.replaceOwned(u8, a, out.items, "experts.1.down_proj.weight_scale_2", "experts.1.down_proj.other");
    defer a.free(missing);
    try std.testing.expectError(error.MissingFlashTensor, index.admitHip(a, missing, &c));
    // Stray NVFP4 expert or 3D-BF16 MTP keys never hijack or disable MTP on a complete MLX inventory
    var mlx_c = try config.parse(a, @embedFile("fixtures/config.json"));
    defer mlx_c.deinit();
    const mlx_idx = @embedFile("fixtures/index.json");
    const extra = try std.mem.replaceOwned(u8, a, mlx_idx, "\"weight_map\":{", "\"weight_map\":{\"language_model.model.layers.0.mlp.experts.0.gate_proj.weight\":\"x.safetensors\",\"language_model.mtp.layers.0.mlp.experts.gate_up_proj\":\"x.safetensors\",");
    defer a.free(extra);
    const mlx_inv = try index.admitHip(a, extra, &mlx_c);
    try std.testing.expect(mlx_inv.expert_layout == .switch_mlx and mlx_inv.has_mtp);
}

test "top-level model.*/lm_head.* checkpoints with plain shards admit while strict language_model.* rules hold" {
    const a = std.testing.allocator;
    var c = try @import("config.zig").parse(a, @embedFile("fixtures/config.json"));
    defer c.deinit();
    const bytes = @embedFile("fixtures/index.json");
    const prefixed = try index.admit(a, bytes, &c);
    const bare_prefix = try std.mem.replaceOwned(u8, a, bytes, "\"language_model.", "\"");
    defer a.free(bare_prefix);
    const plain_ngram = try std.mem.replaceOwned(u8, a, bare_prefix, "ngram_embedding.shard_", "ngram_embedding.");
    defer a.free(plain_ngram);
    var bare = try index.admit(a, plain_ngram, &c);
    try std.testing.expect(!prefixed.bare_text and bare.bare_text);
    bare.bare_text = false;
    try std.testing.expectEqual(prefixed, bare);
    const hf_model = try std.mem.replaceOwned(u8, a, bytes, "\"language_model.model.", "\"model.language_model.");
    defer a.free(hf_model);
    const hf_nested = try std.mem.replaceOwned(u8, a, hf_model, "\"language_model.lm_head.", "\"lm_head.");
    defer a.free(hf_nested);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, hf_nested, &c));
    try std.testing.expectEqual(prefixed, try index.admitHip(a, hf_nested, &c));
    // language_model.* checkpoints still require block_inject_weight and all three PLE constants
    const no_inject = try std.mem.replaceOwned(u8, a, bytes, "layers.0.attn_hyper_connection.block_inject_weight.", "layers.0.attn_hyper_connection.other.");
    defer a.free(no_inject);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, no_inject, &c));
    const partial_consts = try std.mem.replaceOwned(u8, a, bytes, "ple_embedding.layer_multipliers", "ple_embedding.other");
    defer a.free(partial_consts);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, partial_consts, &c));
    // weight_scale beside sharded tables stays sharded and admitted
    const scaled = try std.mem.replaceOwned(u8, a, bytes, "\"weight_map\":{", "\"weight_map\":{\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":\"model-00001-of-00030.safetensors\",");
    defer a.free(scaled);
    const scaled_inv = try index.admit(a, scaled, &c);
    try std.testing.expectEqual(index.NgramLayout.sharded, scaled_inv.ngram_layout);
    // mixing prefixes or shard spellings is refused
    const mixed_head = try std.mem.replaceOwned(u8, a, plain_ngram, "\"lm_head.", "\"language_model.lm_head.");
    defer a.free(mixed_head);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, mixed_head, &c));
    const mixed_shard = try std.mem.replaceOwned(u8, a, plain_ngram, "ngram_embedding.0.", "ngram_embedding.shard_0.");
    defer a.free(mixed_shard);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, mixed_shard, &c));
    // dual prefixes in one index are refused as ambiguous
    const dual = try std.mem.replaceOwned(u8, a, bytes, "\"weight_map\":{", "\"weight_map\":{\"model.embed_tokens.weight\":\"model-00001-of-00030.safetensors\",");
    defer a.free(dual);
    try std.testing.expectError(error.MissingFlashTensor, index.admit(a, dual, &c));
    // admitHip refuses unquantized PLE tables and mixed FP8 + MLX PLE shards
    const unquant1 = try std.mem.replaceOwned(u8, a, plain_ngram, "ngram_embedding.0.scales", "ngram_embedding.0.other_s");
    defer a.free(unquant1);
    const unquant2 = try std.mem.replaceOwned(u8, a, unquant1, "ngram_embedding.0.biases", "ngram_embedding.0.other_b");
    defer a.free(unquant2);
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHip(a, unquant2, &c));
    const hf_fused_hc = try std.mem.replaceOwned(u8, a, hf_nested, "layers.0.attn_hyper_connection.block_inject_weight.", "layers.0.attn_hyper_connection.other.");
    defer a.free(hf_fused_hc);
    try std.testing.expect((try index.admitHip(a, hf_fused_hc, &c)).required_names < prefixed.required_names);
}

test "admitHip admits MLX affine PLE alongside layer-level weight_scale while refusing ambiguous shards" {
    const a = std.testing.allocator;
    var c = try config.parse(a, @embedFile("fixtures/config.json"));
    defer c.deinit();
    const bytes = @embedFile("fixtures/index.json");
    const base_hip = try index.admitHip(a, bytes, &c);
    try std.testing.expect(!base_hip.fp8_ple);

    // 1. MLX affine PLE shards with a layer-level weight_scale stay affine under HIP admission.
    const mlx_with_shared = try std.mem.replaceOwned(
        u8,
        a,
        bytes,
        "\"weight_map\":{",
        "\"weight_map\":{\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":\"model-00001-of-00030.safetensors\",",
    );
    defer a.free(mlx_with_shared);
    const inv_mlx = try index.admitHip(a, mlx_with_shared, &c);
    try std.testing.expect(!inv_mlx.fp8_ple);
    try std.testing.expectEqual(base_hip.required_names, inv_mlx.required_names);
    try std.testing.expectEqual(index.NgramLayout.sharded, inv_mlx.ngram_layout);

    // 2. Genuine FP8 PLE shards (no per-shard scales/biases) with layer-level weight_scale admit as FP8.
    var fp8_shared = try a.dupe(u8, mlx_with_shared);
    defer a.free(fp8_shared);
    for (0..c.ngram_shards) |si| {
        var b1: [64]u8 = undefined;
        var b2: [64]u8 = undefined;
        const t1 = try std.mem.replaceOwned(u8, a, fp8_shared, try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.scales", .{si}), try std.fmt.bufPrint(&b2, "ngram_other.s_{d}", .{si}));
        defer a.free(t1);
        const t2 = try std.mem.replaceOwned(u8, a, t1, try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.biases", .{si}), try std.fmt.bufPrint(&b2, "ngram_other.b_{d}", .{si}));
        a.free(fp8_shared);
        fp8_shared = t2;
    }
    const inv_fp8 = try index.admitHip(a, fp8_shared, &c);
    try std.testing.expect(inv_fp8.fp8_ple);

    // 3. Ambiguous per-shard weight_scale or weight_scale_inv alongside MLX scales/biases is still refused.
    const ambig_sc = try std.mem.replaceOwned(
        u8,
        a,
        bytes,
        "\"weight_map\":{",
        "\"weight_map\":{\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight_scale\":\"model-00001-of-00030.safetensors\",",
    );
    defer a.free(ambig_sc);
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHip(a, ambig_sc, &c));

    const ambig_si = try std.mem.replaceOwned(
        u8,
        a,
        bytes,
        "\"weight_map\":{",
        "\"weight_map\":{\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight_scale_inv\":\"model-00001-of-00030.safetensors\",",
    );
    defer a.free(ambig_si);
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHip(a, ambig_si, &c));

    // 4. Partial MLX shard (scales without biases) alongside layer-level weight_scale is still refused.
    const half_mlx = try std.mem.replaceOwned(u8, a, mlx_with_shared, "ngram_embedding.shard_0.biases", "ngram_other.b_0");
    defer a.free(half_mlx);
    try std.testing.expectError(error.IncompleteFlashAffine, index.admitHip(a, half_mlx, &c));
}
