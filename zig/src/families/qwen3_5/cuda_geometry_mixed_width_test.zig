const std = @import("std");
const parse = @import("cuda_geometry.zig").parse;

test "a mixed checkpoint's widths by module, under any spelling; other groups and modes refused" {
    const text =
        \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":2,"mode":"affine",
        \\   "language_model.model.embed_tokens":{"group_size":64,"bits":8},
        \\   "language_model.model.layers.0.linear_attn.in_proj_a":{"group_size":64,"bits":5},
        \\   "model.layers.1.self_attn.v_proj":{"group_size":64,"bits":6},
        \\   "language_model.model.layers.1.mlp.down_proj":{"group_size":64,"bits":3}},
        \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
        \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\ "hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":2,"vocab_size":248320,"linear_num_key_heads":16,
        \\ "linear_num_value_heads":16,"num_attention_heads":8,"num_key_value_heads":2,"rms_norm_eps":1e-06,
        \\ "max_position_embeddings":262144,"tie_word_embeddings":true,
        \\ "layer_types":["linear_attention","full_attention"],
        \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
    ;
    const g = try parse(std.testing.allocator, text);
    try std.testing.expectEqual(@as(u8, 8), g.bits.embed);
    try std.testing.expectEqual(@as(u8, 8), g.bits.head); // tied: the embedding's width
    try std.testing.expectEqual(@as(u8, 5), g.bits.of(0, .a));
    try std.testing.expectEqual(@as(u8, 2), g.bits.of(0, .qkv));
    try std.testing.expectEqual(@as(u8, 6), g.bits.of(1, .v));
    try std.testing.expectEqual(@as(u8, 3), g.bits.of(1, .down));
    try std.testing.expectEqual(@as(u8, 2), g.bits.of(1, .gate));
    try std.testing.expect(g.bits.mixed(g.layers));
    const g32 = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"group_size\":64,\"bits\":3", "\"group_size\":32,\"bits\":3");
    defer std.testing.allocator.free(g32);
    try std.testing.expectError(error.UnsupportedQwenQuantization, parse(std.testing.allocator, g32));
    const gptq = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"mode\":\"affine\"", "\"mode\":\"gptq\"");
    defer std.testing.allocator.free(gptq);
    try std.testing.expectError(error.UnsupportedQwenQuantization, parse(std.testing.allocator, gptq));
}
