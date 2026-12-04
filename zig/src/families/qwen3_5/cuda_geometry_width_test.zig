const std = @import("std");
const parse = @import("cuda_geometry.zig").parse;

test "the 27B's widths: 48 value heads over 16 key heads, 24 query heads over 4" {
    const text =
        \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
        \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
        \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\ "hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
        \\ "linear_num_value_heads":48,"num_attention_heads":24,"num_key_value_heads":4,"rms_norm_eps":1e-06,
        \\ "max_position_embeddings":262144,"tie_word_embeddings":false,
        \\ "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
    ;
    const g = try parse(std.testing.allocator, text);
    try std.testing.expectEqual(@as(usize, 3), g.deltas());
    try std.testing.expectEqual(@as(usize, 10240), g.convWidth());
    try std.testing.expectEqual(@as(usize, 6144), g.attnWidth());
    try std.testing.expectEqual(@as(usize, 48 * 128 * 128 * 4), g.recBytes());
    try std.testing.expect(!g.tied);
    try std.testing.expect(!g.bits.mixed(g.layers)); // uniform 4-bit: every module the global width
    const wide = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"head_dim\":256", "\"head_dim\":128");
    defer std.testing.allocator.free(wide);
    try std.testing.expectError(error.UnsupportedQwenConfig, parse(std.testing.allocator, wide));
}
