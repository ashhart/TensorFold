//! K3 and K3.1 release configs must not select the same attention behavior.
const std = @import("std");
const config = @import("config.zig");
const k31_fixture = @embedFile("fixtures/k31-config.json");

test "K3.1 release config cannot silently select K3 dense MLA" {
    const k3 = try config.parse(std.testing.allocator, @embedFile("fixtures/k3-config.json"));
    const k31 = try config.parse(std.testing.allocator, @embedFile("fixtures/k31-config.json"));
    try std.testing.expect(!std.meta.eql(k3, k31));
}

test "K3 release config retains every previous default" {
    const k3 = try config.parse(std.testing.allocator, @embedFile("fixtures/k3-config.json"));
    try std.testing.expectEqualDeep(config.Config{}, k3);
    const k31 = try config.parse(std.testing.allocator, k31_fixture);
    try std.testing.expectEqual(@as(u32, 32), k31.dsa.?.heads);
    try std.testing.expectEqual(@as(u32, 128), k31.dsa.?.dim);
    try std.testing.expectEqual(@as(u32, 2048), k31.dsa.?.topk);
}

test "K3 rejects full attention layer indices outside its configured depth" {
    inline for (.{ "0", "94" }) |bad| {
        const changed = try std.mem.replaceOwned(u8, std.testing.allocator, @embedFile("fixtures/k3-config.json"), "\"full_attn_layers\": [\n        4,", "\"full_attn_layers\": [\n        " ++ bad ++ ",");
        defer std.testing.allocator.free(changed);
        try std.testing.expectError(error.BadConfig, config.parse(std.testing.allocator, changed));
    }
}

test "K3.1 refuses unsupported index geometry and cadence instead of ignoring them" {
    const cases = .{
        .{ "\"index_topk\": 2048", "\"index_topk\": 2047" },
        .{ "\"index_head_dim\": 128", "\"index_head_dim\": 64" },
        .{ "\"index_num_heads\": 32", "\"index_num_heads\": 16" },
        .{ "\"index_rope_dim\": 0", "\"index_rope_dim\": 64" },
        .{ "\"index_k_norm_type\": \"layernorm\"", "\"index_k_norm_type\": \"rmsnorm\"" },
        .{ "\"index_topk_freq\": 1", "\"index_topk_freq\": 2" },
        .{ "\"index_skip_topk_offset\": 1", "\"index_skip_topk_offset\": 0" },
        .{ "\"hidden_size\": 7168", "\"hidden_size\": -1" },
        .{ "\"q_lora_rank\": 1536", "\"q_lora_rank\": 1536.5" },
        .{ "\"gate_lower_bound\": -5.0", "\"gate_lower_bound\": -4.0" },
        .{ "\"mla_use_output_gate\": true", "\"mla_use_output_gate\": false" },
    };
    inline for (cases) |pair| {
        const changed = try std.mem.replaceOwned(u8, std.testing.allocator, k31_fixture, pair[0], pair[1]);
        defer std.testing.allocator.free(changed);
        try std.testing.expect(!std.mem.eql(u8, changed, k31_fixture));
        try std.testing.expectError(error.UnsupportedK31Shape, config.parse(std.testing.allocator, changed));
    }
}

test "K3.1 dsa layers must equal full attention layers without duplicates or invalid indices" {
    inline for (.{ "0", "94", "8", "5" }) |bad| {
        const changed = try std.mem.replaceOwned(u8, std.testing.allocator, k31_fixture, "\"dsa_layers\": [\n        4,", "\"dsa_layers\": [\n        " ++ bad ++ ",");
        defer std.testing.allocator.free(changed);
        try std.testing.expect(!std.mem.eql(u8, changed, k31_fixture));
        try std.testing.expectError(error.BadK31Layers, config.parse(std.testing.allocator, changed));
    }
}

test "K3.1 requires DSA and cannot be hidden behind K3 identity or a null config" {
    const no_dsa = try std.mem.replaceOwned(u8, std.testing.allocator, k31_fixture, "\"dsa_config\"", "\"unsupported_dsa\"");
    defer std.testing.allocator.free(no_dsa);
    try std.testing.expectError(error.MissingK31Dsa, config.parse(std.testing.allocator, no_dsa));
    const disguised = try std.mem.replaceOwned(u8, std.testing.allocator, k31_fixture, "\"kimi_k31\"", "\"kimi_k3\"");
    defer std.testing.allocator.free(disguised);
    try std.testing.expectError(error.UnsupportedK31Identity, config.parse(std.testing.allocator, disguised));
    try std.testing.expectError(error.BadConfig, config.parse(std.testing.allocator, "null"));
    try std.testing.expectError(error.BadConfig, config.parse(std.testing.allocator, "{\"text_config\":null}"));
}

test "K3.1 cap includes prefix and every speculative or prompt row without overflow" {
    const c = try config.parse(std.testing.allocator, k31_fixture);
    try c.checkEnd(0, 2047);
    try c.checkEnd(2046, 1);
    try std.testing.expectError(error.K31ContextLimit, c.checkEnd(0, 2048));
    try std.testing.expectError(error.K31ContextLimit, c.checkEnd(2047, 1));
    try std.testing.expectError(error.K31ContextLimit, c.checkEnd(2000, 48));
    try std.testing.expectError(error.K31ContextLimit, c.checkEnd(std.math.maxInt(u32), 1));
    const legacy = config.Config{};
    try legacy.checkEnd(65536, 32);
}

test "K3 rejects malformed tags, negative/u32 bounds, zero attn_res_block_size, and overflow multiplies" {
    const malformed = [_][]const u8{
        "{\"hidden_size\":\"7168\"}",
        "{\"hidden_size\":7168.5}",
        "{\"hidden_size\":-1}",
        "{\"hidden_size\":4294967296}",
        "{\"attn_res_block_size\":0}",
        "{\"attn_res_block_size\":-1}",
        "{\"rms_norm_eps\":1e300}",
        "{\"num_shared_experts\":\"2\"}",
        "{\"num_shared_experts\":-1}",
        "{\"moe_intermediate_size\":100000,\"num_shared_experts\":100000}",
        "{\"linear_attn_config\":[]}",
        "{\"linear_attn_config\":{\"num_heads\":96,\"head_dim\":128,\"short_conv_kernel_size\":4}}",
        "{\"linear_attn_config\":{\"num_heads\":-1,\"head_dim\":128,\"short_conv_kernel_size\":4,\"full_attn_layers\":[]}}",
        "{\"linear_attn_config\":{\"num_heads\":100000,\"head_dim\":100000,\"short_conv_kernel_size\":4,\"full_attn_layers\":[]}}",
        "{\"linear_attn_config\":{\"num_heads\":96,\"head_dim\":128,\"short_conv_kernel_size\":4,\"gate_lower_bound\":\"bad\",\"full_attn_layers\":[]}}",
        "{\"linear_attn_config\":{\"num_heads\":96,\"head_dim\":128,\"short_conv_kernel_size\":4,\"full_attn_layers\":\"bad\"}}",
        "{\"qk_nope_head_dim\":4294967295,\"qk_rope_head_dim\":1}",
    };
    for (malformed) |bad| {
        try std.testing.expectError(error.BadConfig, config.parse(std.testing.allocator, bad));
    }
    const int_gate = try config.parse(std.testing.allocator, "{\"linear_attn_config\":{\"num_heads\":8,\"head_dim\":16,\"short_conv_kernel_size\":4,\"gate_lower_bound\":-5,\"full_attn_layers\":[1]}}");
    try std.testing.expectEqual(@as(f32, -5.0), int_gate.lower_bound);
    try std.testing.expectEqual(@as(u32, 128), int_gate.kdaWidth());
}

test "K3 rejects out-of-range AttnRes block sizes, zero layers, and configs exceeding kernel MAXE" {
    const out_of_range = [_][]const u8{
        "{\"num_hidden_layers\":0}",
        "{\"num_hidden_layers\":8,\"attn_res_block_size\":0}",
        "{\"num_hidden_layers\":93,\"attn_res_block_size\":129}",
        "{\"num_hidden_layers\":93,\"attn_res_block_size\":4294967295}",
        "{\"num_hidden_layers\":93,\"attn_res_block_size\":10}",
        "{\"num_hidden_layers\":93,\"attn_res_block_size\":1}",
        "{\"num_hidden_layers\":109,\"attn_res_block_size\":12}",
    };
    for (out_of_range) |bad| {
        try std.testing.expectError(error.BadConfig, config.parse(std.testing.allocator, bad));
    }
    try std.testing.expectError(error.TooManyLayers, config.parse(std.testing.allocator, "{\"num_hidden_layers\":129}"));

    const exact_max = try config.parse(std.testing.allocator, "{\"num_hidden_layers\":108,\"attn_res_block_size\":12}");
    try std.testing.expectEqual(@as(u32, config.max_attn_res_blocks), try exact_max.attnResBlocks());
    const ninety_three_b11 = try config.parse(std.testing.allocator, "{\"num_hidden_layers\":93,\"attn_res_block_size\":11}");
    try std.testing.expectEqual(@as(u32, config.max_attn_res_blocks), try ninety_three_b11.attnResBlocks());
}

test "K3 checked AttnRes block indices guard layer bounds, kernel MAXE, and u32 overflow" {
    const def = config.Config{};
    try std.testing.expectEqual(@as(u32, 8), try def.attnResBlocks());
    try std.testing.expectEqual(@as(u32, 8), try def.headAttnResBlocks(def.layers));
    for (0..def.layers) |li| {
        const i: u32 = @intCast(li);
        const pre = try def.attnResBlockIndex(i, true);
        const post = try def.attnResBlockIndex(i, false);
        try std.testing.expect(pre <= config.max_attn_res_blocks);
        try std.testing.expect(post <= config.max_attn_res_blocks);
        if (i % def.block == 0) try std.testing.expect(pre < config.max_attn_res_blocks);
    }
    try std.testing.expectError(error.AttnResBlockOutOfRange, def.attnResBlockIndex(def.layers, true));
    try std.testing.expectError(error.AttnResBlockOutOfRange, def.attnResBlockIndex(def.layers, false));
    try std.testing.expectError(error.AttnResBlockOutOfRange, def.attnResBlockIndex(std.math.maxInt(u32), true));
    try std.testing.expectError(error.AttnResBlockOutOfRange, def.headAttnResBlocks(0));
    try std.testing.expectError(error.AttnResBlockOutOfRange, def.headAttnResBlocks(def.layers + 1));

    var zero_block = def;
    zero_block.block = 0;
    try std.testing.expectError(error.AttnResBlockOutOfRange, zero_block.validateAttnRes());
    try std.testing.expectError(error.AttnResBlockOutOfRange, zero_block.attnResBlockIndex(0, true));

    var too_many_blocks = def;
    too_many_blocks.block = 10;
    try std.testing.expectError(error.AttnResBlockOutOfRange, too_many_blocks.validateAttnRes());
    try std.testing.expectError(error.AttnResBlockOutOfRange, too_many_blocks.headAttnResBlocks(93));

    var zero_layers = def;
    zero_layers.layers = 0;
    try std.testing.expectError(error.AttnResBlockOutOfRange, zero_layers.validateAttnRes());

    var huge_block = def;
    huge_block.block = std.math.maxInt(u32);
    try std.testing.expectEqual(@as(u32, 0), huge_block.blocksBefore(0));
    try std.testing.expectEqual(@as(u32, 1), huge_block.blocksBefore(1));
    try std.testing.expectEqual(@as(u32, 1), huge_block.blocksBefore(92));
    try std.testing.expectError(error.AttnResBlockOutOfRange, huge_block.validateAttnRes());
}

test "K3 accepts cut-down layer counts with explicit attn_res_block_size identically to omitted default" {
    const omitted = try config.parse(std.testing.allocator, "{\"num_hidden_layers\":8}");
    const explicit = try config.parse(std.testing.allocator, "{\"num_hidden_layers\":8,\"attn_res_block_size\":12}");
    try std.testing.expect(std.meta.eql(omitted, explicit));
    try std.testing.expectEqual(@as(u32, 1), try explicit.attnResBlocks());
    try std.testing.expectEqual(@as(u32, 1), try explicit.headAttnResBlocks(8));
    try std.testing.expectEqual(@as(u32, 0), try explicit.attnResBlockIndex(0, true));
    try std.testing.expectEqual(@as(u32, 1), try explicit.attnResBlockIndex(7, true));
    try std.testing.expectEqual(@as(u32, 1), try explicit.attnResBlockIndex(7, false));

    const single_block = try config.parse(std.testing.allocator, "{\"num_hidden_layers\":93,\"attn_res_block_size\":94}");
    try std.testing.expectEqual(@as(u32, 1), try single_block.attnResBlocks());
}
