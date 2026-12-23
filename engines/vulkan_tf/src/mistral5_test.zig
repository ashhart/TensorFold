//! Host tests for Mistral 5 / NemoChonk dynamic params.json, Tekken v15, and chat template.
const std = @import("std");
const config = @import("config.zig");
const tok_mod = @import("tokenizer.zig");

test "vulkan_tf: Mistral 5 / NemoChonk params.json parses dynamically without hardcoded Nano-95B dims" {
    const a = std.testing.allocator;
    const medium_params =
        \\{
        \\  "dim": 5120,
        \\  "n_layers": 48,
        \\  "n_heads": 40,
        \\  "n_kv_heads": 8,
        \\  "head_dim": 128,
        \\  "hidden_dim": 16384,
        \\  "vocab_size": 131072,
        \\  "norm_eps": 1e-5,
        \\  "rope_theta": 1000000.0,
        \\  "num_residuals": 4,
        \\  "num_mtp_heads": 2,
        \\  "hybrid_layer_pattern": "GGGGAGGGGAGGGGA",
        \\  "moe": {
        \\    "num_experts": 128,
        \\    "num_experts_per_tok": 8,
        \\    "expert_hidden_dim": 1536,
        \\    "expert_latent_dim": 1024,
        \\    "shared_expert_hidden_dim": 3072
        \\  },
        \\  "gdp": {
        \\    "num_heads": 40,
        \\    "qk_dim": 128,
        \\    "v_dim": 128,
        \\    "conv_kernel": 4,
        \\    "rank": 2
        \\  }
        \\}
    ;
    const cfg = try config.ModelConfig.parseJsonBytes(a, medium_params);
    try std.testing.expectEqual(config.Arch.nemochonk, cfg.arch);
    try std.testing.expectEqual(@as(usize, 5120), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 48), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 40), cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 4), cfg.nc_num_residuals);
    try std.testing.expectEqual(@as(usize, 2), cfg.num_nextn_predict_layers);
    try std.testing.expectEqual(@as(usize, 128), cfg.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 1024), cfg.nc_expert_latent_dim);
    try std.testing.expectEqual(@as(usize, 40), cfg.nc_gdp_heads);
    try std.testing.expectEqual(config.LayerKind.linear, cfg.layer_kinds[0]);
    try std.testing.expectEqual(config.LayerKind.full, cfg.layer_kinds[4]);
    try std.testing.expect(cfg.isEos(2));
}

test "vulkan_tf: Tekken v15 loader + Mistral 5 chat template (enable_thinking=false + [TOOL_RESULTS])" {
    const a = std.testing.allocator;
    const tekken_json =
        \\{
        \\  "config": {"default_num_special_tokens": 1000, "default_vocab_size": 1024},
        \\  "special_tokens": [
        \\    {"rank": 1, "token_str": "<s>"},
        \\    {"rank": 2, "token_str": "</s>"},
        \\    {"rank": 3, "token_str": "[INST]"},
        \\    {"rank": 4, "token_str": "[/INST]"},
        \\    {"rank": 5, "token_str": "[TOOL_CALLS]"},
        \\    {"rank": 6, "token_str": "[TOOL_RESULTS]"},
        \\    {"rank": 7, "token_str": "[CALL_ID]"},
        \\    {"rank": 8, "token_str": "[TOOL_CONTENT]"},
        \\    {"rank": 17, "token_str": "[SYSTEM_PROMPT]"},
        \\    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]"},
        \\    {"rank": 35, "token_str": "[THINK]"},
        \\    {"rank": 36, "token_str": "[/THINK]"},
        \\    {"rank": 40, "token_str": "[MODEL_SETTINGS]"},
        \\    {"rank": 41, "token_str": "[/MODEL_SETTINGS]"}
        \\  ],
        \\  "vocab": [
        \\    {"rank": 0, "token_bytes": "SGk="},
        \\    {"rank": 1, "token_bytes": "IQ=="}
        \\  ]
        \\}
    ;
    var tok = try tok_mod.Tokenizer.loadTekkenJson(a, tekken_json);
    defer tok.deinit();
    try std.testing.expectEqual(tok_mod.ChatStyle.mistral5, tok.chat_style);
    try std.testing.expectEqual(@as(?u32, 35), tok.specialId("[THINK]"));
    try std.testing.expectEqualStrings("Hi", tok.decodeToken(1000));
    try std.testing.expectEqualStrings("!", tok.decodeToken(1001));

    const msgs = [_]tok_mod.Tokenizer.ChatMessage{
        .{ .role = "system", .content = "Be brief." },
        .{ .role = "user", .content = "Run tool" },
        .{ .role = "assistant", .content = "[TOOL_CALLS]ls[ARGS]{}" },
        .{ .role = "tool", .content = "ok", .tool_call_id = "c1" },
    };
    const no_think = try tok.formatChatStyleMessages(a, &msgs, true, false);
    defer a.free(no_think);
    try std.testing.expect(std.mem.indexOf(u8, no_think, "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]") != null);
    try std.testing.expect(std.mem.indexOf(u8, no_think, "[TOOL_RESULTS]ok[/TOOL_RESULTS]") != null);
    try std.testing.expect(std.mem.indexOf(u8, no_think, "[TOOL_CONTENT]") == null);
    try std.testing.expect(std.mem.endsWith(u8, no_think, "[THINK][/THINK]"));

    const with_think = try tok.formatChatStyleMessages(a, &msgs, true, true);
    defer a.free(with_think);
    try std.testing.expect(std.mem.indexOf(u8, with_think, "[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]") != null);
    try std.testing.expect(!std.mem.endsWith(u8, with_think, "[THINK][/THINK]"));
}

test "vulkan_tf: Tekken v15 encode matches specials, merges BPE pairs, and refuses bad hybrid patterns" {
    const a = std.testing.allocator;
    const tekken_json =
        \\{
        \\  "config": {"default_num_special_tokens": 1000, "default_vocab_size": 1024},
        \\  "special_tokens": [
        \\    {"rank": 1, "token_str": "<s>"},
        \\    {"rank": 2, "token_str": "</s>"},
        \\    {"rank": 3, "token_str": "[INST]"},
        \\    {"rank": 35, "token_str": "[THINK]"}
        \\  ],
        \\  "vocab": [
        \\    {"rank": 0, "token_bytes": "SA=="},
        \\    {"rank": 1, "token_bytes": "aQ=="},
        \\    {"rank": 2, "token_bytes": "IQ=="},
        \\    {"rank": 3, "token_bytes": "SGk="}
        \\  ]
        \\}
    ;
    var tok = try tok_mod.Tokenizer.loadTekkenJson(a, tekken_json);
    defer tok.deinit();
    try std.testing.expectEqual(@as(?u32, 1), tok.bos_id);
    try std.testing.expectEqual(@as(?u32, 2), tok.eos_id);
    try std.testing.expect(tok.has_think_token);
    const ids = try tok.encode(a, "[INST]Hi![THINK]");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 3, 1003, 1002, 35 }, ids);

    const empty_pat =
        \\{"dim": 512, "n_layers": 4, "n_heads": 8, "vocab_size": 1024, "hybrid_layer_pattern": ""}
    ;
    try std.testing.expectError(error.InvalidConfig, config.ModelConfig.parseJsonBytes(a, empty_pat));
    const bad_pat =
        \\{"dim": 512, "n_layers": 4, "n_heads": 8, "vocab_size": 1024, "hybrid_layer_pattern": "GXZ"}
    ;
    try std.testing.expectError(error.InvalidConfig, config.ModelConfig.parseJsonBytes(a, bad_pat));
}

fn loadDupTekken(a: std.mem.Allocator) !void {
    const dup_json =
        \\{
        \\  "config": {"default_num_special_tokens": 8, "default_vocab_size": 16},
        \\  "special_tokens": [
        \\    {"rank": 1, "token_str": "<s>"},
        \\    {"rank": 1, "token_str": "<s2>"},
        \\    {"rank": 2, "token_str": "</s>"}
        \\  ],
        \\  "vocab": [
        \\    {"rank": 0, "token_bytes": "SA=="},
        \\    {"rank": 0, "token_bytes": "SGk="},
        \\    {"rank": 9223372036854775807, "token_bytes": "IQ=="}
        \\  ]
        \\}
    ;
    var tok = try tok_mod.Tokenizer.loadTekkenJson(a, dup_json);
    defer tok.deinit();
    try std.testing.expectEqualStrings("<s2>", tok.decodeToken(1));
    try std.testing.expectEqualStrings("Hi", tok.decodeToken(8));
}

test "vulkan_tf: Tekken v15 duplicate-rank OOM safety and overflowing rank/vocab refusal" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, loadDupTekken, .{});

    const a = std.testing.allocator;
    const huge_special =
        \\{"config": {"default_num_special_tokens": 9223372036854775807, "default_vocab_size": 16}, "vocab": [{"rank": 0, "token_bytes": "SA=="}]}
    ;
    try std.testing.expectError(error.InvalidTokenizer, tok_mod.Tokenizer.loadTekkenJson(a, huge_special));
    const huge_special_only =
        \\{"config": {"default_num_special_tokens": 9223372036854775807, "default_vocab_size": 16}}
    ;
    try std.testing.expectError(error.InvalidTokenizer, tok_mod.Tokenizer.loadTekkenJson(a, huge_special_only));
}

test "vulkan_tf: Mistral 5 config refuses overflow, invalid floats, and invalid attention geometry" {
    const a = std.testing.allocator;
    const malformed = [_][]const u8{
        "{\"model_type\":\"mistral5\",\"dim\":9223372036854775807,\"n_layers\":1,\"n_heads\":1,\"vocab_size\":1}",
        "{\"model_type\":\"mistral5\",\"dim\":4,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":0,\"vocab_size\":16,\"norm_eps\":\"bad\"}",
        "{\"model_type\":\"mistral5\",\"dim\":4,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":1,\"vocab_size\":16}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"head_dim\":0,\"n_kv_heads\":2,\"vocab_size\":16}",
        "{\"model_type\":\"mistral5\",\"dim\":512,\"n_layers\":1,\"n_heads\":1,\"head_dim\":513,\"n_kv_heads\":1,\"vocab_size\":16}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":0,\"vocab_size\":16}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":3,\"vocab_size\":16}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":2,\"vocab_size\":16,\"norm_eps\":\"bad\"}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":2,\"vocab_size\":16,\"norm_eps\":0}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":2,\"vocab_size\":16,\"rope_theta\":0}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":2,\"vocab_size\":16,\"rope_theta\":-1}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":2,\"vocab_size\":16,\"rope_theta\":\"bad\"}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":1,\"n_heads\":8,\"n_kv_heads\":2,\"hidden_dim\":0,\"vocab_size\":16}",
        "{\"model_type\":\"mistral5\",\"dim\":128,\"n_layers\":\"bad\",\"n_heads\":8,\"n_kv_heads\":2,\"vocab_size\":16}",
    };
    for (malformed) |body| {
        try std.testing.expectError(error.InvalidConfig, config.ModelConfig.parseJsonBytes(a, body));
    }
}

test "vulkan_tf: EmitCtx default-off loop_mode never stops repeating tokens or buffers out_ids" {
    const a = std.testing.allocator;
    const tekken_json =
        \\{"config":{"default_num_special_tokens":4,"default_vocab_size":8},"vocab":[{"rank":0,"token_bytes":"YQ=="}]}
    ;
    var tok = try tok_mod.Tokenizer.loadTekkenJson(a, tekken_json);
    defer tok.deinit();

    const EmitCtx = @import("server_emit.zig").Emitter.Context();
    var off_ctx = EmitCtx{
        .a = a,
        .sock = undefined,
        .tok = &tok,
        .model_name = "m",
        .is_chat = true,
        .is_inkling2 = false,
        .stream = false,
        .stops = .{},
    };
    defer off_ctx.deinit();
    for (0..600) |_| {
        try std.testing.expect(EmitCtx.onTok(&off_ctx, 4));
    }
    try std.testing.expect(!off_ctx.hit_stop);
    try std.testing.expectEqual(@as(usize, 0), off_ctx.out_ids.items.len);
    try std.testing.expectEqual(@as(usize, 600), off_ctx.full_text.items.len);

    var strict_ctx = EmitCtx{
        .a = a,
        .sock = undefined,
        .tok = &tok,
        .model_name = "m",
        .is_chat = true,
        .is_inkling2 = false,
        .stream = false,
        .stops = .{},
        .loop_mode = .strict,
    };
    defer strict_ctx.deinit();
    var stopped = false;
    for (0..200) |_| {
        if (!EmitCtx.onTok(&strict_ctx, 4)) {
            stopped = true;
            break;
        }
    }
    try std.testing.expect(stopped);
    try std.testing.expect(strict_ctx.hit_stop);
    try std.testing.expect(strict_ctx.out_ids.items.len > 0);
}
