//! The XPU Flash Next geometry gate: the official Qwen4 FP8 config stays admitted and each wrong field is refused.
const std = @import("std");
const shape = @import("xpu_shape.zig");

const t = std.testing;

const shape_wrong = error.UnsupportedXpuFlashNextShape;
const quant_wrong = error.UnsupportedQwen4XpuFormat;
/// The official Qwen4-35B-A3B-FP8 config.json: qwen4_moe, fp8, [128,128] blocks, shape and pattern.
const official =
    \\{"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]},"text_config":{
    \\"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,
    \\"num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32,
    \\"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
    \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,
    \\"shared_expert_intermediate_size":512,"hc_count":4,"hc_lowrank":256,"vocab_size":248320,
    \\"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":2048,
    \\"indexer_compress_ratio":4,"ngram_size":3,"heads_per_ngram":8,"ple_embed_dim":2048,
    \\"ple_conv_kernel_size":4,"ple_layer_ids":[2],"layer_types":[
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention",
    \\"linear_attention","linear_attention","linear_attention","full_attention"]}
    \\}
;

fn sub(a: std.mem.Allocator, needle: []const u8, replacement: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, a, official, needle, replacement);
}

test "the official Qwen4-35B-A3B FP8 config is admitted by the XPU geometry gate" {
    const s = try shape.parse(t.allocator, official);
    try t.expectEqual(@as(usize, 40), s.layers);
    try t.expectEqual(@as(u32, 2048), s.hidden);
    try t.expectEqual(shape.Format.fp8, s.format);
}

test "one wrong field of each kind is refused with its named error" {
    const Case = struct { needle: []const u8, replacement: []const u8, expected: anyerror };
    const cases = [_]Case{
        // hidden size
        .{ .needle = "\"hidden_size\":2048", .replacement = "\"hidden_size\":2560", .expected = shape_wrong },
        // layer count
        .{ .needle = "\"num_hidden_layers\":40", .replacement = "\"num_hidden_layers\":48", .expected = shape_wrong },
        // expert count
        .{ .needle = "\"num_experts\":256", .replacement = "\"num_experts\":512", .expected = shape_wrong },
        // experts per token
        .{ .needle = "\"num_experts_per_tok\":8", .replacement = "\"num_experts_per_tok\":10", .expected = shape_wrong },
        // attention heads
        .{ .needle = "\"num_attention_heads\":16", .replacement = "\"num_attention_heads\":24", .expected = shape_wrong },
        // key-value heads
        .{ .needle = "\"num_key_value_heads\":2", .replacement = "\"num_key_value_heads\":4", .expected = shape_wrong },
        // head_dim
        .{ .needle = "\"head_dim\":256", .replacement = "\"head_dim\":128", .expected = shape_wrong },
        // the embedding width of the PLE table
        .{ .needle = "\"ple_embed_dim\":2048", .replacement = "\"ple_embed_dim\":2560", .expected = shape_wrong },
    };
    for (cases) |case| {
        // the edit replaces the official value in place; the gate must refuse it by name
        const text = try sub(t.allocator, case.needle, case.replacement);
        defer t.allocator.free(text);
        try t.expectError(case.expected, shape.parse(t.allocator, text));
    }
    // the FP8 block size
    const block = try sub(t.allocator, "weight_block_size\":[128,128]", "weight_block_size\":[64,128]");
    defer t.allocator.free(block);
    try t.expectError(quant_wrong, shape.parse(t.allocator, block));
    // the quantization method
    const method = try sub(t.allocator, "\"quant_method\":\"fp8\"", "\"quant_method\":\"affine\"");
    defer t.allocator.free(method);
    try t.expectError(quant_wrong, shape.parse(t.allocator, method));
    // the layer pattern: one full-attention slot turned linear
    const pattern = try sub(t.allocator, "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",", "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"linear_attention\",");
    defer t.allocator.free(pattern);
    try t.expectError(shape_wrong, shape.parse(t.allocator, pattern));
    // the PLE field: the embedded layer id
    const ple_id = try sub(t.allocator, "\"ple_layer_ids\":[2]", "\"ple_layer_ids\":[3]");
    defer t.allocator.free(ple_id);
    try t.expectError(shape_wrong, shape.parse(t.allocator, ple_id));
    // a model type the gate does not serve
    const other = try sub(t.allocator, "qwen4_moe", "qwen4_moe_draft");
    defer t.allocator.free(other);
    try t.expectError(shape_wrong, shape.parse(t.allocator, other));
}

test "the quantization block's presence and arity are part of the gate" {
    // a config without quantization_config takes the qwen4_exp shape path
    const qwen4_exp = "{\"model_type\":\"qwen4_exp\",\"text_config\":{\"hidden_size\":2560,\"num_hidden_layers\":48}}";
    const s = try shape.parse(t.allocator, qwen4_exp);
    try t.expectEqual(shape.Format.mlx_q4, s.format);
    // a qwen4_moe config without it is refused by the quantization error
    const no_quant = try sub(t.allocator, ",\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}", "");
    defer t.allocator.free(no_quant);
    try t.expectError(quant_wrong, shape.parse(t.allocator, no_quant));
    // a wrong block arity is refused the same way
    const three = try sub(t.allocator, "weight_block_size\":[128,128]", "weight_block_size\":[128,128,128]");
    defer t.allocator.free(three);
    try t.expectError(quant_wrong, shape.parse(t.allocator, three));
}

test "the layer pattern's length and membership are both checked" {
    // a pattern one layer short is refused
    const short = try sub(t.allocator, "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"]", "\"linear_attention\",\"linear_attention\",\"full_attention\"]");
    defer t.allocator.free(short);
    try t.expectError(shape_wrong, shape.parse(t.allocator, short));
    // a pattern of the right length with the wrong kinds is refused
    const wrong = try sub(t.allocator, "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",", "\"linear_attention\",\"linear_attention\",\"full_attention\",\"full_attention\",");
    defer t.allocator.free(wrong);
    try t.expectError(shape_wrong, shape.parse(t.allocator, wrong));
}
