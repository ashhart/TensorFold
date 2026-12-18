//! Admission tests for the causal Qwen4 profile.
const std = @import("std");
const cfg = @import("config.zig");

/// The causal Qwen4 profile's config text; Qwen4's --drafter binding tests reuse it.
pub const qwen4_fixture =
    \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
    \\"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":5,"vocab_size":248320,"draft_vocab_size":248320,
    \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"num_target_layers":null,"rms_norm_eps":1e-6,
    \\"is_causal":true,"attention_bias":false,"tie_word_embeddings":false,"has_embed_tokens":false,
    \\"use_gemma_norm":false,"attention_sink_bias":false,"attention_dropout":0,"is_neox_style":true,
    \\"rope_is_neox_style":true,"use_sliding_window":true,"sliding_window":2048,"max_window_layers":5,"block_size":8,
    \\"rope_theta":10000000,"partial_rotary_factor":1.0,
    \\"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":1.0,"use_fope":false},
    \\"rope_scaling":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":1.0,"use_fope":false},
    \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
    \\"dflash_config":{"num_target_layers":null,"block_size":8,"mask_token_id":248077,"attention_mode":"gqa",
    \\"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"selector_top_k":16,"target_layer_ids":[19,23,27,31,35],
    \\"output_multiplier":1.0,"attention_sink_bias":false,"projector_type":null,"attention_value_scale":null,
    \\"final_logit_softcapping":null}}
;

test "causal Qwen4 binds to 40 target layers and stays out of stock draft admission" {
    const a = std.testing.allocator;
    const c = try cfg.parseQwen4(a, qwen4_fixture, .{ .layers = 40 });
    try c.bind(2048, 248320, 40);
    try std.testing.expect(c.causal);
    try std.testing.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, c.tapIds());
    try std.testing.expectEqual(@as(u32, 10240), c.tapWidth());
    try std.testing.expectError(error.NotStockDFlash2, c.requireStock());
    try std.testing.expectError(error.BadDraftConfig, cfg.parseWith(a, qwen4_fixture, .{ .layers = 40 }));
    try std.testing.expectError(error.UnsupportedQwen4Draft, cfg.parseQwen4(a, qwen4_fixture, .{ .layers = 48 }));
}

test "causal Qwen4 rejects wrong taps, noncausal attention and conflicting RoPE declarations" {
    const a = std.testing.allocator;
    const edits = [_]struct { from: []const u8, to: []const u8, err: anyerror }{
        .{ .from = "19,23,27,31,35", .to = "18,23,27,31,35", .err = error.UnsupportedQwen4Draft },
        .{ .from = "\"is_causal\":true", .to = "\"is_causal\":false", .err = error.BadDraftConfig },
        .{ .from = "\"rope_scaling\":{\"rope_type\":\"default\"", .to = "\"rope_scaling\":{\"rope_type\":\"yarn\"", .err = error.BadDraftConfig },
    };
    for (edits) |edit| {
        const changed = try std.mem.replaceOwned(u8, a, qwen4_fixture, edit.from, edit.to);
        defer a.free(changed);
        try std.testing.expectError(edit.err, cfg.parseQwen4(a, changed, .{ .layers = 40 }));
    }
}

pub const flashnext_fixture =
    \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
    \\"hidden_size":2560,"intermediate_size":7680,"num_hidden_layers":5,"vocab_size":248320,
    \\"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"num_target_layers":48,
    \\"is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"attention_dropout":0.0,
    \\"use_sliding_window":true,"sliding_window":2048,"rms_norm_eps":1e-6,
    \\"rope_parameters":{"rope_type":"default","rope_theta":10000},
    \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
    \\"dflash_config":{"block_size":8,"mask_token_id":248077,"conv_group_size":16,"conv_kernel_size":2,
    \\"selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,15,25,35,45]}}
;

test "Flash-Next DFlash2 binds to 48 target layers as non-causal and stays out of stock admission" {
    const a = std.testing.allocator;
    const c = try cfg.parseQwen4(a, flashnext_fixture, .{ .layers = 48 });
    try c.bind(2560, 248320, 48);
    try std.testing.expect(!c.causal);
    try std.testing.expectEqualSlices(u32, &.{ 5, 15, 25, 35, 45 }, c.tapIds());
    try std.testing.expectEqual(@as(u32, 12800), c.tapWidth());
    try std.testing.expectError(error.NotStockDFlash2, c.requireStock());
    try std.testing.expectError(error.NotStockDFlash2, cfg.parseWith(a, flashnext_fixture, .{ .layers = 48 }));
    try std.testing.expectError(error.BadDraftConfig, cfg.parseQwen4(a, flashnext_fixture, .{ .layers = 40 }));
}
