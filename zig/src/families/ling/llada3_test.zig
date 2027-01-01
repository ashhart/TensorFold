//! LLaDA3.0-Air-Preview config parsing, vocab-mask metadata, tensor map, and TP=2 cut tests.
const std = @import("std");
const config = @import("config.zig");
const names = @import("names.zig");

const t = std.testing;
const llada3_json = @embedFile("fixtures/config_llada3.json");

test "LLaDA3.0-Air-Preview config.json parses to exact 42-layer 2560-hidden hybrid geometry and vocab mask" {
    var why: config.Why = .{};
    const c = try config.parse(t.allocator, llada3_json, &why);
    try t.expect(c.is_llada3);
    try t.expect(c.hasVocabMask());
    try t.expect(c.centeredMrope());
    try t.expectEqual(@as(u32, 2560), c.hidden);
    try t.expectEqual(@as(u32, 42), c.layers);
    try t.expectEqual(@as(u32, 6), c.group);
    try t.expectEqual(@as(u32, 7), c.countKind(.mla));
    try t.expectEqual(@as(u32, 35), c.countKind(.kda));
    try t.expectEqual(@as(u32, 2), c.dense_layers);
    try t.expectEqual(@as(u32, 6144), c.dense_inter);
    try t.expectEqual(@as(u32, 768), c.moe_inter);
    try t.expectEqual(@as(u32, 768), c.shared_inter);
    try t.expectEqual(@as(u32, 512), c.experts);
    try t.expectEqual(@as(u32, 8), c.topk);
    try t.expectEqual(@as(u32, 32), c.kda_heads);
    try t.expectEqual(@as(u32, 32), c.mla_heads);
    try t.expectEqual(@as(u32, 0), c.q_lora);
    try t.expectEqual(@as(u32, 512), c.kv_lora);
    try t.expectEqual(@as(u32, 128), c.nope);
    try t.expectEqual(@as(u32, 64), c.rope_dim);
    try t.expectEqual(@as(u32, 128), c.v_dim);
    try t.expectEqual(@as(u32, 157184), c.vocab);
    try t.expectEqual(@as(u32, 157179), c.llada3_valid_vocab);
    try t.expectEqual(@as(u32, 157179), c.effectiveValidVocab());
    try t.expectEqual(@as(?u32, 156894), c.llada3_mask_token);
    try t.expectEqual(@as(u32, 32), c.llada3_block_size);
    try t.expect(c.has_soldiff and c.has_correction_head);
    try t.expectEqual(config.Quant.bf16, c.quant);
    try t.expectEqual([3]u32{ 8, 12, 12 }, c.mrope_section);
    try t.expectEqual(@as(u32, 1), c.eos_n);
    try t.expectEqual(@as(u32, 156895), c.eos[0]);
    for (0..c.layers) |i| {
        const lim = c.layerLimits(@intCast(i));
        try t.expectEqual(@as(f32, if (i >= 35) 4 else 0), lim.routed);
        const want_sh: f32 = if (i >= 40) 7 else if (i >= 34) 5 else 0;
        try t.expectEqual(want_sh, lim.shared);
    }
}

test "LLaDA3 config refuses invalid vocab mask, mask token, block size, and non-interleaved RoPE layout" {
    const cases = [_]struct { from: []const u8, to: []const u8, err: anyerror }{
        .{ .from = "\"valid_vocab_size\": 157179", .to = "\"valid_vocab_size\": 0", .err = error.BadConfig },
        .{ .from = "\"valid_vocab_size\": 157179", .to = "\"valid_vocab_size\": 157185", .err = error.BadConfig },
        .{ .from = "\"mask_token_id\": 156894,\n      \"valid_vocab_size\"", .to = "\"mask_token_id\": 157184,\n      \"valid_vocab_size\"", .err = error.BadConfig },
        .{ .from = "\"block_size\": 32,\n      \"reference_block_size\"", .to = "\"block_size\": 0,\n      \"reference_block_size\"", .err = error.BadConfig },
        .{ .from = "\"projection_layout\": \"pair_interleaved\"", .to = "\"projection_layout\": \"half_split\"", .err = error.MlaGeometry },
        .{ .from = "\"model_type\": \"llada3_moe\"", .to = "\"model_type\": \"bailing_hybrid\"", .err = error.NotLing },
    };
    for (cases) |tc| {
        const edited = try std.mem.replaceOwned(u8, t.allocator, llada3_json, tc.from, tc.to);
        defer t.allocator.free(edited);
        try t.expect(!std.mem.eql(u8, edited, llada3_json));
        var why: config.Why = .{};
        try t.expectError(tc.err, config.parse(t.allocator, edited, &why));
        try t.expect(why.text().len > 0);
    }
}

test "LLaDA3 weight map accounts for conv1d_right, p_head, and correction_head tensors" {
    var why: config.Why = .{};
    const c = try config.parse(t.allocator, llada3_json, &why);
    const Sink = struct {
        n: usize = 0,
        right_convs: usize = 0,
        p_head: usize = 0,
        corr: usize = 0,
        pub fn put(s: *@This(), name: []const u8, x: names.Tensor) !void {
            _ = x;
            s.n += 1;
            if (std.mem.indexOf(u8, name, "_conv1d_right.weight") != null) s.right_convs += 1;
            if (std.mem.startsWith(u8, name, "p_head.")) s.p_head += 1;
            if (std.mem.startsWith(u8, name, "correction_head.")) s.corr += 1;
        }
    };
    var s: Sink = .{};
    try names.all(&c, &s);
    try t.expectEqual(@as(usize, 35 * 3), s.right_convs);
    try t.expectEqual(@as(usize, 3), s.p_head);
    try t.expectEqual(@as(usize, 12), s.corr);
    // 62,683 total tensors minus 329 model.visual.* minus 4 linear_proj.* = 62,350 text + self-spec tensors.
    try t.expectEqual(@as(usize, 62350), s.n);
}

test "LLaDA3 standalone llada3_moe parses without vision wrapper" {
    const text_only =
        \\{
        \\  "model_type": "llada3_moe",
        \\  "architectures": ["LLaDA3MoeModelLM"],
        \\  "tie_word_embeddings": false,
        \\  "num_hidden_layers": 42,
        \\  "hidden_size": 2560,
        \\  "intermediate_size": 6144,
        \\  "eos_token_id": 156895,
        \\  "first_k_dense_replace": 2,
        \\  "moe_intermediate_size": 768,
        \\  "moe_shared_expert_intermediate_size": 768,
        \\  "num_shared_experts": 1,
        \\  "num_experts_per_tok": 8,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 32,
        \\  "q_lora_rank": null,
        \\  "kv_lora_rank": 512,
        \\  "qk_nope_head_dim": 128,
        \\  "qk_rope_head_dim": 64,
        \\  "v_head_dim": 128,
        \\  "num_experts": 512,
        \\  "rope_theta": 6000000,
        \\  "rms_norm_eps": 1e-6,
        \\  "head_dim": 128,
        \\  "vocab_size": 157184,
        \\  "moe_router_enable_expert_bias": true,
        \\  "routed_scaling_factor": 2.5,
        \\  "n_group": 8,
        \\  "topk_group": 4,
        \\  "score_function": "sigmoid",
        \\  "layer_group_size": 6,
        \\  "short_conv_kernel_size": 4,
        \\  "gated_attention_proj_granularity_type": "head_wise",
        \\  "no_kda_lora": true,
        \\  "kda_safe_gate": true,
        \\  "kda_lower_bound": -5.0,
        \\  "norm_topk_prob": true,
        \\  "mask_token_id": 156894
        \\}
    ;
    var why: config.Why = .{};
    const c = try config.parse(t.allocator, text_only, &why);
    try t.expect(c.is_llada3 and c.hasVocabMask());
    try t.expectEqual(@as(?u32, 156894), c.llada3_mask_token);
    try t.expectEqual(@as(u32, 157184), c.effectiveValidVocab());
}
