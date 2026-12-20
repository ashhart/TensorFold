//! Host numerical parity oracles and unseen deepseek_v42 / mamba2 litmus tests for Day-0 frontier primitives.
const std = @import("std");
const admit = @import("day0_admit.zig");
const bg = @import("block_graph.zig");
const frontier = @import("day0_frontier.zig");
const open = @import("open_kernels.zig");
const t = std.testing;

fn fillPattern(dst: []f32, seed: u32, scale: f32) void {
    var x: u32 = seed;
    for (dst) |*v| {
        x = x *% 1664525 +% 1013904223;
        const norm = @as(f32, @floatFromInt(x >> 8)) / @as(f32, @floatFromInt(@as(u32, 1) << 24));
        v.* = (norm * 2.0 - 1.0) * scale;
    }
}

test "day0_frontier: MLA compressed KV + RoPE/nope split + DSA top-K sparse parity oracle" {
    const a = t.allocator;
    const cfg: frontier.MlaConfig = .{
        .kv_lora_rank = 6,
        .q_lora_rank = 8,
        .qk_nope_head_dim = 4,
        .qk_rope_head_dim = 4,
        .v_head_dim = 4,
        .dsa = .{ .index_n_heads = 2, .index_head_dim = 16, .index_topk = 2 },
    };
    try cfg.validate();

    const hidden: u32 = 16;
    const heads: u32 = 2;
    const seq_len: usize = 5;
    const qk_dim: usize = cfg.qkHeadDim();
    const eps: f32 = 1e-6;
    const theta: f32 = 10000.0;

    var q_a: [8 * 16]f32 = undefined;
    var q_n: [8]f32 = undefined;
    var q_b: [2 * 8 * 8]f32 = undefined;
    var kv_a: [10 * 16]f32 = undefined;
    var kv_n: [6]f32 = undefined;
    var kv_b: [2 * 8 * 6]f32 = undefined;
    var o_w: [16 * 8]f32 = undefined;
    fillPattern(&q_a, 11, 0.25);
    fillPattern(&q_n, 17, 1.0);
    fillPattern(&q_b, 23, 0.25);
    fillPattern(&kv_a, 31, 0.25);
    fillPattern(&kv_n, 37, 1.0);
    fillPattern(&kv_b, 43, 0.25);
    fillPattern(&o_w, 53, 0.25);
    for (&q_n) |*v| v.* = @abs(v.*) + 0.5;
    for (&kv_n) |*v| v.* = @abs(v.*) + 0.5;

    const w: frontier.MlaLayerWeights = .{
        .q_a_proj = &q_a,
        .q_a_norm = &q_n,
        .q_b_proj = &q_b,
        .kv_a_proj = &kv_a,
        .kv_a_norm = &kv_n,
        .kv_b_proj = &kv_b,
        .o_proj = &o_w,
    };

    var xs: [seq_len][16]f32 = undefined;
    for (0..seq_len) |s| fillPattern(&xs[s], @intCast(100 + s * 13), 0.5);

    var kv_lat_cache: [seq_len * 6]f32 = @splat(0.0);
    var k_pe_cache: [seq_len * 4]f32 = @splat(0.0);
    var dense_out: [16]f32 = undefined;
    for (0..seq_len) |s| {
        try frontier.mlaForwardStep(a, cfg, heads, hidden, eps, theta, w, &xs[s], &kv_lat_cache, &k_pe_cache, @intCast(s), null, &dense_out);
    }

    // Independent DSA indexer scores: top_k >= seq_len MUST match dense MLA 0-ULP bit-identically.
    var q_idx: [2 * 16]f32 = undefined;
    var k_idx: [seq_len * 16]f32 = undefined;
    var head_w = [_]f32{ 0.7, 1.3 };
    fillPattern(&q_idx, 201, 0.6);
    fillPattern(&k_idx, 211, 0.6);
    var scores: [seq_len]f32 = undefined;
    frontier.dsaIndexerScoresRef(&q_idx, &k_idx, &head_w, 2, 16, seq_len, &scores);

    var all_sel: [seq_len]usize = undefined;
    const all_k = try frontier.selectTopKIndices(a, &scores, 16, &all_sel);
    try t.expectEqual(seq_len, all_k);
    var kv_lat2 = kv_lat_cache;
    var k_pe2 = k_pe_cache;
    var full_sel_out: [16]f32 = undefined;
    try frontier.mlaForwardStep(a, cfg, heads, hidden, eps, theta, w, &xs[seq_len - 1], &kv_lat2, &k_pe2, @intCast(seq_len - 1), all_sel[0..all_k], &full_sel_out);
    for (dense_out, full_sel_out) |d_v, s_v| {
        try t.expectEqual(@as(u32, @bitCast(d_v)), @as(u32, @bitCast(s_v)));
    }

    // Sparse DSA top_k=2: deterministic tie-break and exact parity against brute-force reference.
    var top2: [2]usize = undefined;
    const tk = try frontier.selectTopKIndices(a, &scores, 2, &top2);
    try t.expectEqual(@as(usize, 2), tk);
    try t.expect(top2[0] < top2[1]);
    var sparse_out: [16]f32 = undefined;
    try frontier.mlaForwardStep(a, cfg, heads, hidden, eps, theta, w, &xs[seq_len - 1], &kv_lat2, &k_pe2, @intCast(seq_len - 1), top2[0..tk], &sparse_out);

    // Brute-force check over selected top-2 positions (ensuring nope slice is unrotated and rope slice is rotated).
    var q_lat: [8]f32 = undefined;
    var q_norm: [8]f32 = undefined;
    var q_ref: [2 * 8]f32 = undefined;
    frontier.matvecRef(&q_a, &xs[seq_len - 1], 8, 16, &q_lat);
    frontier.rmsNormRef(&q_lat, &q_n, eps, &q_norm);
    frontier.matvecRef(&q_b, &q_norm, 16, 8, &q_ref);
    for (0..heads) |hi| frontier.applyRopeSlice(q_ref[hi * qk_dim + 4 .. hi * qk_dim + 8], @intCast(seq_len - 1), theta);
    var concat_ref: [8]f32 = @splat(0.0);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(qk_dim)));
    for (0..heads) |hi| {
        var lgs: [2]f32 = undefined;
        var v_sel: [2][4]f32 = undefined;
        for (top2, 0..) |sp, idx| {
            var dec: [2 * 8]f32 = undefined;
            frontier.matvecRef(&kv_b, kv_lat_cache[sp * 6 .. (sp + 1) * 6], 16, 6, &dec);
            var dot: f32 = 0.0;
            for (0..4) |d| dot += q_ref[hi * 8 + d] * dec[hi * 8 + d];
            for (0..4) |d| dot += q_ref[hi * 8 + 4 + d] * k_pe_cache[sp * 4 + d];
            lgs[idx] = dot * scale;
            @memcpy(&v_sel[idx], dec[hi * 8 + 4 .. hi * 8 + 8]);
        }
        const ml = @max(lgs[0], lgs[1]);
        const e0 = @exp(lgs[0] - ml);
        const e1 = @exp(lgs[1] - ml);
        for (0..4) |d| concat_ref[hi * 4 + d] = (e0 * v_sel[0][d] + e1 * v_sel[1][d]) / (e0 + e1);
    }
    var ref_out: [16]f32 = undefined;
    frontier.matvecRef(&o_w, &concat_ref, 16, 8, &ref_out);
    for (sparse_out, ref_out) |got, want| try t.expectApproxEqAbs(want, got, 1e-5);

    // Deterministic tie-breaking: equal scores prefer smaller indices in ascending order.
    const tied = [_]f32{ 1.0, 2.0, 2.0, 2.0, 0.5 };
    var tie_out: [2]usize = undefined;
    _ = try frontier.selectTopKIndices(a, &tied, 2, &tie_out);
    try t.expectEqualSlices(usize, &.{ 1, 2 }, &tie_out);
}

test "day0_frontier: Mamba-2/SSM causal conv1d + selective scan oracle and bit-exact rollback" {
    const a = t.allocator;
    const cfg: frontier.SsmConfig = .{ .state_size = 4, .num_heads = 4, .head_dim = 4, .conv_kernel = 4, .n_groups = 2, .expand = 2 };
    try cfg.validate();

    const d_inner = cfg.innerDim();
    const conv_dim = cfg.convDim();
    const conv_w = try a.alloc(f32, conv_dim * cfg.conv_kernel);
    defer a.free(conv_w);
    const conv_b = try a.alloc(f32, conv_dim);
    defer a.free(conv_b);
    var a_log = [_]f32{ -0.4, -0.7, -0.2, -0.9 };
    var dt_bias = [_]f32{ 0.1, -0.2, 0.3, 0.0 };
    var d_skip = [_]f32{ 0.5, 0.6, 0.4, 0.7 };
    const norm_w = try a.alloc(f32, d_inner);
    defer a.free(norm_w);
    fillPattern(conv_w, 71, 0.3);
    fillPattern(conv_b, 79, 0.1);
    for (norm_w, 0..) |*v, i| v.* = 0.8 + 0.05 * @as(f32, @floatFromInt(i % 4));
    const w: frontier.SsmLayerWeights = .{
        .conv_weight = conv_w,
        .conv_bias = conv_b,
        .a_log = &a_log,
        .dt_bias = &dt_bias,
        .d_skip = &d_skip,
        .norm_weight = norm_w,
    };

    var st_clean = try frontier.SsmState.init(a, cfg);
    defer st_clean.deinit(a);
    var st_spec = try frontier.SsmState.init(a, cfg);
    defer st_spec.deinit(a);

    const z = try a.alloc(f32, d_inner);
    defer a.free(z);
    const xbc = try a.alloc(f32, conv_dim);
    defer a.free(xbc);
    var dt = [_]f32{ 0.2, 0.4, -0.1, 0.3 };
    const y_clean = try a.alloc(f32, d_inner);
    defer a.free(y_clean);
    const y_spec = try a.alloc(f32, d_inner);
    defer a.free(y_spec);

    // Step 0 & 1 identical across both states.
    for (0..2) |step| {
        fillPattern(z, @intCast(300 + step), 0.5);
        fillPattern(xbc, @intCast(400 + step), 0.5);
        try frontier.ssmForwardStep(a, &st_clean, w, z, xbc, &dt, 1e-5, y_clean);
        try frontier.ssmForwardStep(a, &st_spec, w, z, xbc, &dt, 1e-5, y_spec);
    }

    // Snapshot speculative state at step 2, inject 3 bogus draft steps, restore, then run true step 2.
    var snap = try st_spec.snapshot(a);
    defer snap.deinit(a);
    for (0..3) |draft| {
        fillPattern(z, @intCast(900 + draft), 1.2);
        fillPattern(xbc, @intCast(950 + draft), 1.2);
        try frontier.ssmForwardStep(a, &st_spec, w, z, xbc, &dt, 1e-5, y_spec);
    }
    try t.expectEqual(@as(u32, 5), st_spec.step_pos);
    try st_spec.restore(&snap);
    try t.expectEqual(@as(u32, 2), st_spec.step_pos);

    fillPattern(z, 555, 0.4);
    fillPattern(xbc, 666, 0.4);
    try frontier.ssmForwardStep(a, &st_clean, w, z, xbc, &dt, 1e-5, y_clean);
    try frontier.ssmForwardStep(a, &st_spec, w, z, xbc, &dt, 1e-5, y_spec);

    for (y_clean, y_spec) |a_v, b_v| try t.expectEqual(@as(u32, @bitCast(a_v)), @as(u32, @bitCast(b_v)));
    for (st_clean.ssm_buf, st_spec.ssm_buf) |a_v, b_v| try t.expectEqual(@as(u32, @bitCast(a_v)), @as(u32, @bitCast(b_v)));
    for (st_clean.conv_buf, st_spec.conv_buf) |a_v, b_v| try t.expectEqual(@as(u32, @bitCast(a_v)), @as(u32, @bitCast(b_v)));
}

test "day0_frontier: multi-stream paged KV slot table and universal speculative verify hook" {
    const a = t.allocator;
    var kv = try frontier.PagedKvTable.init(a, 64);
    defer kv.deinit();

    // Allocate 16 concurrent streams, verify 17th fails closed, verify zero physical page aliasing.
    var slots: [16]u32 = undefined;
    var seen_pages: [64]bool = @splat(false);
    for (0..16) |i| {
        slots[i] = try kv.allocStream(@as(u64, i + 1), 20);
        try t.expectEqual(@as(u32, 2), kv.streamPageCount(slots[i]));
        const p0 = kv.resolve(slots[i], 0).?;
        const p1 = kv.resolve(slots[i], 19).?;
        try t.expectEqual(@as(u32, 0), p0.page_offset);
        try t.expectEqual(@as(u32, 3), p1.page_offset);
        try t.expect(!seen_pages[p0.phys_page]);
        try t.expect(!seen_pages[p1.phys_page]);
        seen_pages[p0.phys_page] = true;
        seen_pages[p1.phys_page] = true;
    }
    try t.expectError(error.MaxStreamsReached, kv.allocStream(999, 1));
    try t.expectError(error.DuplicateStream, kv.allocStream(1, 1));

    // Grow stream 0 past pool limit -> fail closed without mutating stream 0 length!
    try t.expectError(error.OutOfPages, kv.growStream(slots[0], 1000));
    try t.expectEqual(@as(u32, 2), kv.streamPageCount(slots[0]));

    // Truncate stream 0 from 20 -> 10 tokens (reclaims 1 page immediately) then release all streams.
    kv.truncateStream(slots[0], 10);
    try t.expectEqual(@as(u32, 1), kv.streamPageCount(slots[0]));
    try t.expect(kv.resolve(slots[0], 10) == null);
    for (slots) |sl| kv.releaseStream(sl);
    const st = kv.stats();
    try t.expectEqual(@as(u32, 0), st.active_streams);
    try t.expectEqual(@as(u32, 64), st.free_pages);
    try t.expectEqual(@as(u32, 0), st.used_pages);

    // Universal speculative verify window (rows <= 16) + HiddenTap export + rollback.
    try t.expectError(error.InvalidVerifyWindow, frontier.SpecVerifyPlan.validateRows(0));
    try t.expectError(error.InvalidVerifyWindow, frontier.SpecVerifyPlan.validateRows(17));
    try t.expectEqual(@as(u32, 16), try frontier.SpecVerifyPlan.validateRows(16));

    var tap = try frontier.HiddenTap.init(a, 8);
    defer tap.deinit(a);
    tap.reset(10);
    const r0 = [_]u16{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const r1 = [_]u16{ 9, 10, 11, 12, 13, 14, 15, 16 };
    try tap.captureRow(0, &r0);
    try tap.captureRow(1, &r1);
    const feat = try tap.featureView(11, 1);
    try t.expectEqual(@as(u32, 1), feat.rows);
    try t.expectEqual(@as(u32, 16), feat.row_bytes);
    try t.expectEqual(@as(u64, 16), feat.offset);
    try t.expectError(error.HiddenTapOutOfRange, tap.featureView(10, 3));

    var cache_len: u32 = 26;
    const drop = try frontier.SpecVerifyPlan.rollbackPrefix(3, 6, &cache_len);
    try t.expectEqual(@as(u32, 3), drop);
    try t.expectEqual(@as(u32, 23), cache_len);
    try t.expectError(error.InvalidKeepPath, frontier.SpecVerifyPlan.rollbackPrefix(7, 6, &cache_len));
}

test "day0_frontier: unseen deepseek_v42 litmus test admits config, tensors, and BlockGraph without allowlist" {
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
        std.debug.print("deepseek_v42 refused: {s}\n", .{why});
        return error.Refused;
    };
    try t.expectEqualStrings("deepseek_v42", c.model_type);
    try t.expectEqual(@as(u32, 192), c.head_dim);
    try t.expect(c.hasMla());
    try t.expectEqual(admit.LayerKind.mla_attention, c.layerKind(0));
    try t.expectEqual(@as(u32, 512), c.mla.?.kv_lora_rank);
    try t.expectEqual(@as(u32, 1536), c.mla.?.q_lora_rank);
    try t.expectEqual(@as(u32, 2048), c.mla.?.dsa.?.index_topk);
    try t.expect(c.quant.?.is_fp8_block);
    try t.expectEqual(@as(u16, 128), c.quant.?.block_rows);
    try t.expect(!c.isMoeLayer(2));
    try t.expect(c.isMoeLayer(3));
    try t.expect(c.moe.?.sigmoid_router);

    const ok_tensors = [_]struct { []const u8, admit.Dtype, []const usize }{
        .{ "model.embed_tokens.weight", .bf16, &.{ 129280, 7168 } },
        .{ "model.layers.0.self_attn.q_a_proj.weight", .f8_e4m3, &.{ 1536, 7168 } },
        .{ "model.layers.0.self_attn.q_a_proj.weight_scale_inv", .f32, &.{ 12, 56 } },
        .{ "model.layers.0.self_attn.q_a_layernorm.weight", .bf16, &.{1536} },
        .{ "model.layers.0.self_attn.q_b_proj.weight", .f8_e4m3, &.{ 24576, 1536 } },
        .{ "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", .f8_e4m3, &.{ 576, 7168 } },
        .{ "model.layers.0.self_attn.kv_a_layernorm.weight", .bf16, &.{512} },
        .{ "model.layers.0.self_attn.kv_b_proj.weight", .f8_e4m3, &.{ 32768, 512 } },
        .{ "model.layers.0.self_attn.o_proj.weight", .f8_e4m3, &.{ 7168, 16384 } },
        .{ "model.layers.0.self_attn.indexer.wq_b.weight", .f8_e4m3, &.{ 8192, 1536 } },
        .{ "model.layers.0.self_attn.indexer.wk.weight", .f8_e4m3, &.{ 128, 7168 } },
        .{ "model.layers.0.self_attn.indexer.k_norm.weight", .bf16, &.{128} },
        .{ "model.layers.0.self_attn.indexer.weights_proj.weight", .bf16, &.{ 64, 7168 } },
        .{ "model.layers.2.mlp.gate_proj.weight", .f8_e4m3, &.{ 18432, 7168 } },
        .{ "model.layers.3.mlp.gate.weight", .bf16, &.{ 256, 7168 } },
        .{ "model.layers.3.mlp.gate.e_score_correction_bias", .f32, &.{256} },
        .{ "model.layers.3.mlp.experts.255.down_proj.weight", .f8_e4m3, &.{ 7168, 2048 } },
        .{ "model.layers.3.mlp.experts.255.down_proj.weight_scale_inv", .f32, &.{ 56, 16 } },
        .{ "model.layers.3.mlp.shared_experts.up_proj.weight", .f8_e4m3, &.{ 2048, 7168 } },
        .{ "mtp.0.embed_tokens.weight", .bf16, &.{ 129280, 7168 } },
    };
    for (ok_tensors) |r| {
        if (try admit.tensor(a, c, r[0], r[1], r[2])) |no| {
            std.debug.print("deepseek_v42 tensor refused {s}: {s}\n", .{ r[0], no });
            return error.Refused;
        }
    }
    // Wrong FP8 block scale shape or wrong MLA shape MUST fail closed.
    try t.expect(try admit.tensor(a, c, "model.layers.0.self_attn.q_a_proj.weight_scale_inv", .f32, &.{ 99, 56 }) != null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", .f8_e4m3, &.{ 512, 7168 }) != null);

    // BlockGraph auto-constructs DSA + MoE SwiGLU + FP8 + multi_stream_paged_kv + speculative_verify_hook.
    const g = try bg.parseConfigToGraph(a, deepseek_v42, false, false, false, false);
    try t.expectEqual(@as(u8, 8), g.quant_bits);
    try t.expectEqual(@as(u16, 128), g.quant_group);
    try t.expectEqual(@as(usize, 1), g.template_count);
    try t.expectEqual(bg.MixerKind.dsa, g.templates[0].mixer);
    try t.expectEqual(bg.FfnKind.moe_swiglu, g.templates[0].ffn);
    var mp: open.ModelProfile = .{};
    const js = try bg.renderGraphJson(&g, &mp, a);
    try t.expect(std.mem.indexOf(u8, js, "\"multi_stream_paged_kv\"") != null);
    try t.expect(std.mem.indexOf(u8, js, "\"speculative_verify_hook\"") != null);
}

test "day0_frontier: unseen hybrid mamba2 config + tensors + kernel source contracts" {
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
    const c = (try admit.config(a, mamba_hybrid, &why)) orelse {
        std.debug.print("mamba_hybrid refused: {s}\n", .{why});
        return error.Refused;
    };
    try t.expect(c.hasSsm());
    try t.expectEqual(admit.LayerKind.mamba_ssm, c.layerKind(0));
    try t.expectEqual(admit.LayerKind.full_attention, c.layerKind(2));
    const ssm = c.ssm.?;
    try t.expectEqual(@as(usize, 4096), ssm.innerDim());
    try t.expectEqual(@as(usize, 6144), ssm.convDim());
    try t.expectEqual(@as(usize, 10304), ssm.inProjDim());

    try t.expect(try admit.tensor(a, c, "model.layers.0.mixer.in_proj.weight", .bf16, &.{ 10304, 2048 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mixer.conv1d.weight", .bf16, &.{ 6144, 1, 4 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mixer.A_log", .f32, &.{64}) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mixer.D", .f32, &.{64}) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mixer.norm.weight", .bf16, &.{4096}) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.0.mixer.out_proj.weight", .bf16, &.{ 2048, 4096 }) == null);
    try t.expect(try admit.tensor(a, c, "model.layers.2.self_attn.q_proj.weight", .bf16, &.{ 2048, 2048 }) == null);

    // BlockGraph maps hybrid Mamba-2 + GQA cleanly.
    const g = try bg.parseConfigToGraph(a, mamba_hybrid, false, false, false, false);
    try t.expectEqual(@as(usize, 2), g.template_count);
    try t.expectEqual(bg.MixerKind.mamba2, g.templates[0].mixer);
    try t.expectEqual(@as(u32, 3), g.templates[0].layer_count);
    try t.expectEqual(bg.MixerKind.gqa, g.templates[1].mixer);
    try t.expectEqual(@as(u32, 1), g.templates[1].layer_count);

    // Kernel source contracts (Metal + headerless CUDA).
    try t.expect(std.mem.indexOf(u8, frontier.kernels.mla_dsa_metal_source, "kernel void day0_mla_rope_split") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.mla_dsa_metal_source, "kernel void day0_dsa_index_score") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.ssm_mamba2_metal_source, "kernel void day0_mamba2_ssd_step") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.mla_dsa_cuda_source, "#include") == null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.ssm_mamba2_cuda_source, "clamp_f(") != null);
}

test "day0_frontier: adversarial NaN sort, causal/empty MLA, overflow bounds, and exact GPU kernel guards" {
    const a = t.allocator;
    // 1. selectTopKIndices handles NaN scores with strict weak ordering (NaNs sort last, never UB).
    const nan_scores = [_]f32{ std.math.nan(f32), 1.5, std.math.nan(f32), 3.0, -2.0 };
    var top_nan: [2]usize = undefined;
    try t.expectEqual(@as(usize, 2), try frontier.selectTopKIndices(a, &nan_scores, 2, &top_nan));
    try t.expectEqualSlices(usize, &.{ 1, 3 }, &top_nan);

    // 2. mlaForwardStep handles empty selection without NaN and rejects non-causal positions / missing weights.
    const mcfg: frontier.MlaConfig = .{ .kv_lora_rank = 4, .q_lora_rank = 4, .qk_nope_head_dim = 4, .qk_rope_head_dim = 4, .v_head_dim = 4 };
    var zeros_64: [64]f32 = @splat(0.0);
    var ones_8: [8]f32 = @splat(1.0);
    const w_missing: frontier.MlaLayerWeights = .{ .q_b_proj = &zeros_64, .kv_a_proj = &zeros_64, .kv_a_norm = ones_8[0..4], .kv_b_proj = &zeros_64, .o_proj = &zeros_64 };
    var lat: [16]f32 = @splat(0.0);
    var pe: [16]f32 = @splat(0.0);
    var out: [8]f32 = @splat(9.0);
    try t.expectError(error.MissingMlaWeight, frontier.mlaForwardStep(a, mcfg, 1, 8, 1e-5, 10000.0, w_missing, ones_8[0..8], &lat, &pe, 0, null, &out));
    const w_ok: frontier.MlaLayerWeights = .{ .q_a_proj = &zeros_64, .q_a_norm = ones_8[0..4], .q_b_proj = &zeros_64, .kv_a_proj = &zeros_64, .kv_a_norm = ones_8[0..4], .kv_b_proj = &zeros_64, .o_proj = &zeros_64 };
    try frontier.mlaForwardStep(a, mcfg, 1, 8, 1e-5, 10000.0, w_ok, ones_8[0..8], &lat, &pe, 0, &.{}, &out);
    for (out) |v| try t.expectEqual(@as(f32, 0.0), v);
    try t.expectError(error.InvalidPosition, frontier.mlaForwardStep(a, mcfg, 1, 8, 1e-5, 10000.0, w_ok, ones_8[0..8], &lat, &pe, 0, &.{1}, &out));

    // 3. PagedKvTable and HiddenTap refuse max-int overflow cleanly without panicking.
    var kv = try frontier.PagedKvTable.init(a, 4);
    defer kv.deinit();
    try t.expectError(error.OutOfPages, kv.allocStream(42, std.math.maxInt(u32)));
    var tap = try frontier.HiddenTap.init(a, 4);
    defer tap.deinit(a);
    tap.reset(10);
    try tap.captureRow(0, &.{ 1, 2, 3, 4 });
    try t.expectError(error.HiddenTapOutOfRange, tap.featureView(std.math.maxInt(u64), 1));

    // 4. Hostile config hidden * mamba_expand > u32 fails closed without panic.
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var why: []const u8 = "";
    const hostile =
        \\{"model_type":"mamba_hostile","hidden_size":2000000000,"intermediate_size":4096,"num_hidden_layers":2,
        \\"num_attention_heads":16,"vocab_size":32000,"max_position_embeddings":4096,"rms_norm_eps":1e-5,
        \\"rope_theta":10000,"ssm_state_size":64,"mamba_num_heads":16,"mamba_expand":4}
    ;
    try t.expect((try admit.config(arena.allocator(), hostile, &why)) == null);

    // 5. GPU frontier kernels enforce exact softplus, NaN-safe bf16, conv1d/n_groups guards, and 64-bit idx.
    try t.expect(std.mem.indexOf(u8, frontier.kernels.ssm_mamba2_cuda_source, "clamp_f(dt_raw, -15.0f, 15.0f)") == null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.ssm_mamba2_cuda_source, "log1pf(expf(dt_raw))") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.ssm_mamba2_cuda_source, "n_groups == 0u || num_heads < n_groups") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.ssm_mamba2_metal_source, "(dt_raw < -20.0f) ? metal::exp(dt_raw)") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.ssm_mamba2_metal_source, "a.kernel_size < 2u") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.ssm_mamba2_metal_source, "a.n_groups == 0u || a.num_heads < a.n_groups") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.mla_dsa_cuda_source, "0x7F800000u") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.mla_dsa_cuda_source, "(unsigned long long)s * head_dim") != null);
    try t.expect(std.mem.indexOf(u8, frontier.kernels.mla_dsa_metal_source, "size_t(gid) * a.head_dim") != null);
}
