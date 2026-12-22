//! Host tests for CUDA Day-0 frontier primitives: unseen deepseek_v42, mamba2, paged KV, verify hooks, kernels.
const std = @import("std");
const admit = @import("day0_cuda_admit.zig");
const frontier = @import("day0_cuda_frontier.zig");
const ls = @import("launch_spec.zig");
const st = @import("day0_cuda_safetensors.zig");
const t = std.testing;

test "day0 cuda: unseen deepseek_v42 MLA+DSA+MoE+block-FP8 admits without allowlist" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "";

    const deepseek_v42 =
        \\{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v42",
        \\ "hidden_size": 7168, "intermediate_size": 18432, "moe_intermediate_size": 2048,
        \\ "num_hidden_layers": 61, "num_attention_heads": 128, "num_key_value_heads": 128,
        \\ "vocab_size": 129280, "max_position_embeddings": 163840, "rms_norm_eps": 1e-06,
        \\ "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": false,
        \\ "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        \\ "index_n_heads": 64, "index_head_dim": 128, "index_topk": 2048,
        \\ "n_routed_experts": 256, "num_experts_per_tok": 8, "first_k_dense_replace": 3,
        \\ "n_shared_experts": 1, "scoring_func": "sigmoid", "routed_scaling_factor": 2.5, "norm_topk_prob": true,
        \\ "rope_scaling": {"rope_type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096},
        \\ "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}}
    ;

    const c = (try admit.config(a, deepseek_v42, &why)) orelse {
        std.debug.print("cuda deepseek_v42 refused: {s}\n", .{why});
        return error.Refused;
    };
    try t.expectEqualStrings("deepseek_v42", c.model_type);
    try t.expectEqual(@as(u32, 192), c.head_dim);
    try t.expect(c.hasMla());
    try t.expect(c.quant.?.is_fp8_block);
    try t.expectEqual(admit.Dtype.f8_e4m3, st.parseDtype("F8_E4M3"));
    try t.expectEqual(@as(u64, 1), st.dtypeBytes(.f8_e4m3));

    const ok = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.layers.0.self_attn.q_a_proj.weight", .f8_e4m3, &.{ 1536, 7168 } },
        .{ "model.layers.0.self_attn.q_a_proj.weight_scale_inv", .f32, &.{ 12, 56 } },
        .{ "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", .f8_e4m3, &.{ 576, 7168 } },
        .{ "model.layers.0.self_attn.kv_b_proj.weight", .f8_e4m3, &.{ 32768, 512 } },
        .{ "model.layers.0.self_attn.o_proj.weight", .f8_e4m3, &.{ 7168, 16384 } },
        .{ "model.layers.0.self_attn.indexer.wq_b.weight", .f8_e4m3, &.{ 8192, 1536 } },
        .{ "model.layers.0.self_attn.indexer.wk.weight", .f8_e4m3, &.{ 128, 7168 } },
        .{ "model.layers.0.self_attn.indexer.weights_proj.weight", .bf16, &.{ 64, 7168 } },
        .{ "model.layers.3.mlp.gate.e_score_correction_bias", .f32, &.{256} },
        .{ "model.layers.3.mlp.experts.0.gate_proj.weight", .f8_e4m3, &.{ 2048, 7168 } },
        .{ "model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv", .f32, &.{ 16, 56 } },
        .{ "mtp.0.norm.weight", .bf16, &.{7168} },
    };
    for (ok) |r| {
        if (try admit.tensor(a, c, r[0], r[1], r[2])) |no| {
            std.debug.print("cuda deepseek_v42 tensor refused {s}: {s}\n", .{ r[0], no });
            return error.Refused;
        }
    }
    try t.expect(try admit.tensor(a, c, "model.layers.0.self_attn.q_a_proj.weight_scale_inv", .f32, &.{ 11, 56 }) != null);
}

test "day0 cuda: hybrid mamba2 admission, out-of-spec refusals, paged KV, verify hook and kernel validation" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "";

    const mamba_hybrid =
        \\{"model_type": "mamba2_hybrid_x", "hidden_size": 2048, "intermediate_size": 6144,
        \\ "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 4,
        \\ "vocab_size": 65536, "max_position_embeddings": 65536, "rms_norm_eps": 1e-05,
        \\ "rope_theta": 1000000.0, "hidden_act": "silu",
        \\ "layer_types": ["mamba2", "mamba2", "full_attention", "mamba2"],
        \\ "ssm_state_size": 128, "mamba_num_heads": 64, "mamba_head_dim": 64, "mamba_d_conv": 4, "mamba_n_groups": 8}
    ;
    const c = (try admit.config(a, mamba_hybrid, &why)) orelse return error.Refused;
    try t.expect(c.hasSsm());
    try t.expect(try admit.tensor(a, c, "model.layers.0.mamba.in_proj.weight", .bf16, &.{ 10304, 2048 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mamba.conv1d.weight", .bf16, &.{ 6144, 1, 4 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mamba.A_log", .f32, &.{64}) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mamba.dt_bias", .f32, &.{64}) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mamba.D", .f32, &.{64}) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mamba.norm.weight", .bf16, &.{4096}) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mamba.out_proj.weight", .bf16, &.{ 2048, 4096 }) == null);

    // Out-of-spec MLA / SSM / unimplemented configs fail closed.
    try t.expect((try admit.config(a, "{\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":2,\"num_attention_heads\":16,\"vocab_size\":32000,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-5,\"rope_theta\":10000,\"kv_lora_rank\":4096,\"qk_nope_head_dim\":128,\"qk_rope_head_dim\":64}", &why)) == null);
    try t.expect((try admit.config(a, "{\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":2,\"num_attention_heads\":16,\"vocab_size\":32000,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-5,\"rope_theta\":10000,\"ssm_state_size\":512,\"mamba_num_heads\":32}", &why)) == null);
    try t.expect((try admit.config(a, "{\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":2,\"num_attention_heads\":16,\"vocab_size\":32000,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-5,\"rope_theta\":10000,\"mhc\":true}", &why)) == null);

    // Multi-stream paged KV (16 streams, zero aliasing, fail-closed limits, full reclamation).
    var kv = try frontier.CudaPagedSlotTable.init(t.allocator, 48);
    defer kv.deinit();
    var slots: [16]u32 = undefined;
    var used: [48]bool = @splat(false);
    for (0..16) |i| {
        slots[i] = try kv.allocStream(@as(u64, i + 100), 17);
        const loc0 = kv.resolve(slots[i], 0).?;
        const loc1 = kv.resolve(slots[i], 16).?;
        try t.expect(!used[loc0.phys_page] and !used[loc1.phys_page]);
        used[loc0.phys_page] = true;
        used[loc1.phys_page] = true;
    }
    try t.expectError(error.MaxStreamsReached, kv.allocStream(9999, 1));
    for (slots) |sl| kv.releaseStream(sl);
    try t.expectEqual(@as(u32, 48), kv.free_count);

    // Speculative verify plan & HiddenTap.
    try t.expectError(error.InvalidVerifyWindow, frontier.SpecVerifyPlan.validateRows(0));
    try t.expectError(error.InvalidVerifyWindow, frontier.SpecVerifyPlan.validateRows(17));
    var clen: u32 = 16;
    try t.expectEqual(@as(u32, 5), try frontier.SpecVerifyPlan.rollbackPrefix(3, 8, &clen));
    try t.expectEqual(@as(u32, 11), clen);

    var tap = try frontier.HiddenTap.init(t.allocator, 4);
    defer tap.deinit(t.allocator);
    tap.reset(5);
    try tap.captureRow(0, &.{ 1, 2, 3, 4 });
    try t.expectEqual(@as(u32, 1), tap.rows);

    // Validate headerless CUDA frontier kernel sources via launch_spec validator.
    try t.expectEqual(@as(?[]const u8, null), ls.validateCudaSource(frontier.mla_dsa_cuda_source, "day0_mla_rope_split"));
    try t.expectEqual(@as(?[]const u8, null), ls.validateCudaSource(frontier.mla_dsa_cuda_source, "day0_dsa_index_score"));
    try t.expectEqual(@as(?[]const u8, null), ls.validateCudaSource(frontier.ssm_mamba2_cuda_source, "day0_mamba2_ssd_step"));

    // Adversarial hardening: exact softplus (no [-15, 15] clamp), NaN-preserving bf16, 64-bit idx, overflow refusal.
    try t.expectError(error.OutOfPages, kv.allocStream(777, std.math.maxInt(u32)));
    const hostile_ssm =
        \\{"model_type":"mamba_hostile","hidden_size":2000000000,"intermediate_size":4096,"num_hidden_layers":2,
        \\"num_attention_heads":16,"vocab_size":32000,"max_position_embeddings":4096,"rms_norm_eps":1e-5,
        \\"rope_theta":10000,"ssm_state_size":64,"mamba_num_heads":16,"mamba_expand":4}
    ;
    try t.expect((try admit.config(a, hostile_ssm, &why)) == null);
    try t.expect(std.mem.indexOf(u8, frontier.ssm_mamba2_cuda_source, "clamp_f(dt_raw, -15.0f, 15.0f)") == null);
    try t.expect(std.mem.indexOf(u8, frontier.ssm_mamba2_cuda_source, "log1pf(expf(dt_raw))") != null);
    try t.expect(std.mem.indexOf(u8, frontier.ssm_mamba2_cuda_source, "n_groups == 0u || num_heads < n_groups") != null);
    try t.expect(std.mem.indexOf(u8, frontier.mla_dsa_cuda_source, "0x7F800000u") != null);
    try t.expect(std.mem.indexOf(u8, frontier.mla_dsa_cuda_source, "(unsigned long long)s * head_dim") != null);
}
