//! Fail-closed admission and negative configuration tests for Muse Glimmer 1.5 and DFlash-2.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const Config = mg.config.Config;
const DConfig = mg.dflash2.DConfig;

const valid_cfg =
    \\{"model_type": "muse_glimmer", "text_config": {
    \\  "attention_bias": false, "tie_word_embeddings": false, "hidden_activation": "silu",
    \\  "num_hidden_layers": 4, "hidden_size": 256, "intermediate_size": 512,
    \\  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
    \\  "vocab_size": 202048, "max_position_embeddings": 1048576, "sliding_window": 2048,
    \\  "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
    \\  "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
    \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    \\  "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
    \\  "eos_token_id": 200001
    \\}}
;

const valid_dflash =
    \\{"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 5, "hidden_size": 6656,
    \\ "intermediate_size": 19968, "num_attention_heads": 32, "num_key_value_heads": 8,
    \\ "head_dim": 128, "vocab_size": 202048, "sliding_window": 2048, "rope_theta": 500000.0,
    \\ "dflash_config": {"block_size": 16, "mask_token_id": 201818, "conv_kernel_size": 2,
    \\   "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
    \\   "target_layer_ids": [1, 13, 25, 37, 50]}}
;

fn replaceOnce(a: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, src, needle) orelse return error.NeedleNotFound;
    var out = try a.alloc(u8, src.len - needle.len + repl.len);
    @memcpy(out[0..idx], src[0..idx]);
    @memcpy(out[idx .. idx + repl.len], repl);
    @memcpy(out[idx + repl.len ..], src[idx + needle.len ..]);
    return out;
}

test "Config.parse admits bare muse_glimmer_text and rejects invalid mutations fail-closed" {
    const a = std.testing.allocator;
    const bare =
        \\{"model_type": "muse_glimmer_text", "attention_bias": false, "tie_word_embeddings": false,
        \\ "hidden_activation": "silu", "num_hidden_layers": 2, "hidden_size": 256, "intermediate_size": 512,
        \\ "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 1024,
        \\ "max_position_embeddings": 8192, "layer_types": ["sliding_attention", "full_attention"]}
    ;
    const ok = try Config.parse(a, bare, null);
    try std.testing.expectEqual(mg.config.Quant.bf16, ok.quant);
    try std.testing.expectEqual(@as(u32, 1), ok.full_count);
    try std.testing.expectEqual(@as(u32, 1), ok.sliding_count);
    try std.testing.expectEqual(@as(f32, 500000.0), ok.rope_theta[0]);
    try std.testing.expectEqual(@as(f32, 0.0), ok.rope_theta[1]);

    const cases = [_]struct { needle: []const u8, repl: []const u8, err: anyerror }{
        .{ .needle = "\"muse_glimmer\"", .repl = "\"muse_spark\"", .err = error.NotMuseGlimmer },
        .{ .needle = "\"text_config\": {", .repl = "\"quantization_config\": {\"quant_method\": \"modelopt\"}, \"text_config\": {", .err = error.UnsupportedQuantization },
        .{ .needle = "\"attention_bias\": false", .repl = "\"quantization_config\": {\"quant_method\": \"fractional_q4\"}, \"attention_bias\": false", .err = error.UnsupportedQuantization },
        .{ .needle = "\"attention_bias\": false", .repl = "\"attention_bias\": true", .err = error.UnsupportedConfig },
        .{ .needle = "\"tie_word_embeddings\": false", .repl = "\"tie_word_embeddings\": true", .err = error.UnsupportedConfig },
        .{ .needle = "\"silu\"", .repl = "\"gelu\"", .err = error.UnsupportedActivation },
        .{ .needle = "\"head_dim\": 128", .repl = "\"head_dim\": 64", .err = error.UnsupportedHeadDim },
        .{ .needle = "\"hidden_size\": 256", .repl = "\"hidden_size\": 250", .err = error.BadGeometry },
        .{ .needle = "\"num_attention_heads\": 4", .repl = "\"num_attention_heads\": 6", .err = error.BadGeometry },
        .{ .needle = "\"full_attention\"", .repl = "\"linear_attention\"", .err = error.UnsupportedLayerType },
        .{ .needle = "[500000.0, 500000.0, 500000.0, 0]", .repl = "[500000.0, 0]", .err = error.BadRopeTheta },
    };
    for (cases) |tc| {
        const mutated = try replaceOnce(a, valid_cfg, tc.needle, tc.repl);
        defer a.free(mutated);
        try std.testing.expectError(tc.err, Config.parse(a, mutated, null));
    }
}

test "Config.parse admits EXL3 quantization_config and rejects unsupported or malformed quant configs" {
    const a = std.testing.allocator;
    const top_exl3 = try replaceOnce(
        a,
        valid_cfg,
        "\"text_config\": {",
        "\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4.0, \"codebook\": \"mul1\"}, \"text_config\": {",
    );
    defer a.free(top_exl3);
    const c_top = try Config.parse(a, top_exl3, null);
    try std.testing.expectEqual(mg.config.Quant.exl3, c_top.quant);

    const text_exl3 = try replaceOnce(
        a,
        valid_cfg,
        "\"attention_bias\": false",
        "\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 3.5}, \"attention_bias\": false",
    );
    defer a.free(text_exl3);
    const c_text = try Config.parse(a, text_exl3, null);
    try std.testing.expectEqual(mg.config.Quant.exl3, c_text.quant);

    // Non-128-multiple geometry must be rejected for EXL3.
    const bad_geom = try replaceOnce(a, top_exl3, "\"hidden_size\": 256", "\"hidden_size\": 192");
    defer a.free(bad_geom);
    try std.testing.expectError(error.BadGeometry, Config.parse(a, bad_geom, null));

    // Malformed or unknown quantization_config must fail closed.
    const bad_cases = [_]struct { needle: []const u8, repl: []const u8 }{
        .{ .needle = "\"text_config\": {", .repl = "\"quantization_config\": \"exl3\", \"text_config\": {" },
        .{ .needle = "\"text_config\": {", .repl = "\"quantization_config\": {\"bits\": 4}, \"text_config\": {" },
        .{ .needle = "\"text_config\": {", .repl = "\"quantization_config\": {\"quant_method\": \"fp8\"}, \"text_config\": {" },
        .{ .needle = "\"text_config\": {", .repl = "\"quantization_config\": {\"quant_method\": \"awq\"}, \"text_config\": {" },
    };
    for (bad_cases) |tc| {
        const mut = try replaceOnce(a, valid_cfg, tc.needle, tc.repl);
        defer a.free(mut);
        try std.testing.expectError(error.UnsupportedQuantization, Config.parse(a, mut, null));
    }
}

test "DConfig.parse validates DFlash-2 geometry and enforces topk vocab ceiling" {
    const a = std.testing.allocator;
    const ok = try DConfig.parse(a, valid_dflash);
    try std.testing.expectEqual(@as(u32, 5), ok.layers);
    try std.testing.expectEqual(@as(u32, 5), ok.ntaps);
    try std.testing.expectEqual(@as(u32, 16), ok.block_size);

    const cases = [_]struct { needle: []const u8, repl: []const u8, err: anyerror }{
        .{ .needle = "DFlash2DraftModel", .repl = "LlamaForCausalLM", .err = error.NotDFlash2 },
        .{ .needle = "\"vocab_size\": 202048", .repl = "\"vocab_size\": 262145", .err = error.UnsupportedDrafterVocab },
        .{ .needle = "\"block_size\": 16", .repl = "\"block_size\": 32", .err = error.UnsupportedDrafterBlock },
        .{ .needle = "\"head_dim\": 128", .repl = "\"head_dim\": 64", .err = error.UnsupportedDrafterGeometry },
        .{ .needle = "\"selector_rank\": 256", .repl = "\"selector_rank\": 128", .err = error.UnsupportedDrafterGeometry },
        .{ .needle = "\"selector_top_k\": 16", .repl = "\"selector_top_k\": 32", .err = error.UnsupportedDrafterGeometry },
    };
    for (cases) |tc| {
        const mutated = try replaceOnce(a, valid_dflash, tc.needle, tc.repl);
        defer a.free(mutated);
        try std.testing.expectError(tc.err, DConfig.parse(a, mutated));
    }
}

test "DConfig.parse: the assistant's logit scale is 1.0 with no softcap unless its config sets one" {
    const a = std.testing.allocator;
    const plain = try DConfig.parse(a, valid_dflash);
    try std.testing.expectEqual(@as(f32, 1.0), plain.out_mult);
    try std.testing.expectEqual(@as(f32, 0.0), plain.softcap);
    const own_json = try replaceOnce(a, valid_dflash, "\"rope_theta\": 500000.0,",
        \\"rope_theta": 500000.0, "output_multiplier": 0.5, "final_logit_softcapping": 30,
    );
    defer a.free(own_json);
    const own = try DConfig.parse(a, own_json);
    try std.testing.expectEqual(@as(f32, 0.5), own.out_mult);
    try std.testing.expectEqual(@as(f32, 30.0), own.softcap);
}

test "streamRepackMatrix validates integer and half-bit EXL3 NAX widths" {
    const dummy: mtl.Buffer = .{ .id = @ptrFromInt(8) };
    for ([_]u16{ 4, 5, 6, 7, 8, 10, 12, 14, 16 }) |halves| {
        const mat = mg.exl3.Gpu.streamRepackMatrix(dummy, .{
            .src_off = 0,
            .dst_off = 0,
            .k = 128,
            .n = 128,
            .halves = halves,
        });
        try std.testing.expectEqual(@as(usize, 64) * halves * 16, try mat.storageBytes());
    }
}
