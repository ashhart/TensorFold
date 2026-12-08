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
    \\"hidden_act":"silu","attention_bias":false,"rms_norm_eps":1e-6,"output_gate_type":"sigmoid",
    \\"partial_rotary_factor":0.25,"mamba_ssm_dtype":"float32","tie_word_embeddings":false,
    \\"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25},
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

fn subFrom(a: std.mem.Allocator, base: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, a, base, needle, replacement);
}

test "the official Qwen4-35B-A3B FP8 config is admitted by the XPU geometry gate" {
    const s = try shape.parse(t.allocator, official);
    try t.expectEqual(@as(usize, 40), s.layers);
    try t.expectEqual(@as(u32, 2048), s.hidden);
    try t.expectEqual(shape.Format.fp8, s.format);
}

test "the Qwen4-35B-A3B Q4 group-32 config is admitted as qwen4_q4g32" {
    const fp8_q = "\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}";
    const q4_q = "\"quantization_config\":{\"mode\":\"affine\",\"bits\":4,\"group_size\":32}";
    const mlx_q4g32 = try sub(t.allocator, fp8_q, q4_q);
    defer t.allocator.free(mlx_q4g32);
    const s = try shape.parse(t.allocator, mlx_q4g32);
    try t.expectEqual(shape.qwen4_q4g32, s);
    try t.expectEqual(shape.Format.mlx_q4, s.format);
    try t.expectEqual(@as(usize, 2048), s.hidden);
    const mlx_alt = try subFrom(t.allocator, mlx_q4g32, "\"quantization_config\":", "\"quantization\":");
    defer t.allocator.free(mlx_alt);
    try t.expectEqual(shape.qwen4_q4g32, try shape.parse(t.allocator, mlx_alt));
    const g64 = try subFrom(t.allocator, mlx_q4g32, "\"group_size\":32", "\"group_size\":64");
    defer t.allocator.free(g64);
    try t.expectError(quant_wrong, shape.parse(t.allocator, g64));
    const b8 = try subFrom(t.allocator, mlx_q4g32, "\"bits\":4", "\"bits\":8");
    defer t.allocator.free(b8);
    try t.expectError(quant_wrong, shape.parse(t.allocator, b8));
    const wrongmode = try subFrom(t.allocator, mlx_q4g32, "\"mode\":\"affine\"", "\"mode\":\"groupwise\"");
    defer t.allocator.free(wrongmode);
    try t.expectError(quant_wrong, shape.parse(t.allocator, wrongmode));
    const hidden = try subFrom(t.allocator, mlx_q4g32, "\"hidden_size\":2048", "\"hidden_size\":2560");
    defer t.allocator.free(hidden);
    try t.expectError(shape_wrong, shape.parse(t.allocator, hidden));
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

const geometry = @import("xpu_shape.zig");
const fixture = struct { // zig/tests/fixtures/qwen4_fp8: the published config.json and the facts extract
    const config = @embedFile("qwen4_fp8_config");
    const facts = @embedFile("qwen4_fp8_facts");
};

/// The published config with `edit` applied to its text_config, serialized again.
fn varied(a: std.mem.Allocator, edit: *const fn (std.mem.Allocator, *std.json.ObjectMap) anyerror!void) ![]const u8 {
    var root = try std.json.parseFromSliceLeaky(std.json.Value, a, fixture.config, .{});
    try edit(a, &root.object.getPtr("text_config").?.object);
    return std.json.Stringify.valueAlloc(a, root, .{});
}

fn refused(edit: *const fn (std.mem.Allocator, *std.json.ObjectMap) anyerror!void) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    try t.expectError(error.UnsupportedXpuFlashNextShape, geometry.parse(t.allocator, try varied(arena.allocator(), edit)));
}

test "Qwen4 FP8 geometry: the published config.json (its digest in facts.json) parses to the FP8 shape" {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(fixture.config, &digest, .{});
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator, fixture.facts, .{});
    defer doc.deinit();
    const want = doc.value.object.get("sha256").?.object.get("config.json").?.string;
    try t.expectEqualStrings(want, &std.fmt.bytesToHex(digest, .lower));
    try t.expectEqual(geometry.qwen4_fp8, try geometry.parse(t.allocator, fixture.config));
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const same = try varied(arena.allocator(), struct {
        fn f(_: std.mem.Allocator, _: *std.json.ObjectMap) !void {}
    }.f);
    // re-serialized unedited: the base every refusal below varies in one field
    try t.expectEqual(geometry.qwen4_fp8, try geometry.parse(t.allocator, same));
}

test "Qwen4 FP8 geometry: a missing head_dim is refused" {
    try refused(struct {
        fn f(_: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            _ = o.orderedRemove("head_dim");
        }
    }.f);
}

test "Qwen4 FP8 geometry: a vocab_size one past the published is refused" {
    try refused(struct {
        fn f(a: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            try o.put(a, "vocab_size", .{ .integer = 248321 });
        }
    }.f);
}

test "Qwen4 FP8 geometry: layer_types missing, or one short, is refused" {
    try refused(struct {
        fn f(_: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            _ = o.orderedRemove("layer_types");
        }
    }.f);
    try refused(struct {
        fn f(_: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            _ = o.getPtr("layer_types").?.array.pop();
        }
    }.f);
}

test "Qwen4 FP8 geometry: a field that is not an integer is refused" {
    try refused(struct {
        fn f(a: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            try o.put(a, "num_experts", .{ .string = "256" });
        }
    }.f);
}

test "Qwen4 FP8 geometry: a PLE layer list other than [2] is refused" {
    try refused(struct {
        fn f(a: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            var ids = std.json.Array.init(a);
            try ids.append(.{ .integer = 3 });
            try o.put(a, "ple_layer_ids", .{ .array = ids });
        }
    }.f);
}

test "Qwen4 FP8 geometry: fixed kernel arithmetic cannot silently ignore config overrides" {
    const Case = struct { field: []const u8, value: []const u8 };
    const cases = [_]Case{
        .{ .field = "hidden_act", .value = "\"gelu\"" },
        .{ .field = "attention_bias", .value = "true" },
        .{ .field = "rms_norm_eps", .value = "0.00001" },
        .{ .field = "output_gate_type", .value = "\"tanh\"" },
        .{ .field = "partial_rotary_factor", .value = "0.5" },
        .{ .field = "mamba_ssm_dtype", .value = "\"bfloat16\"" },
        .{ .field = "tie_word_embeddings", .value = "true" },
        .{ .field = "rope_parameters", .value = "null" },
        .{ .field = "rope_parameters", .value = "{\"rope_type\":\"linear\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}" },
        .{ .field = "rope_parameters", .value = "{\"rope_type\":\"default\",\"rope_theta\":10000,\"partial_rotary_factor\":0.25}" },
        .{ .field = "rope_parameters", .value = "{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.5}" },
    };
    for (cases) |case| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var root = try std.json.parseFromSliceLeaky(std.json.Value, a, fixture.config, .{});
        const value = try std.json.parseFromSliceLeaky(std.json.Value, a, case.value, .{});
        try root.object.getPtr("text_config").?.object.put(a, case.field, value);
        const bytes = try std.json.Stringify.valueAlloc(a, root, .{});
        try t.expectError(shape_wrong, geometry.parse(t.allocator, bytes));
    }
}

test "Qwen4 FP8 geometry: missing arithmetic and malformed scalar types are refused" {
    try refused(struct {
        fn f(_: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            _ = o.orderedRemove("rms_norm_eps");
        }
    }.f);
    try refused(struct {
        fn f(a: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            try o.put(a, "attention_bias", .{ .string = "false" });
        }
    }.f);
}

test "Qwen4 TFQ pack admission: sidecar configs without quantization_config admit fixed geometry and refuse null or present quantization keys" {
    const Pack = @import("xpu_tfqpacks.zig").Pack;
    const fp8_key = "\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]},";
    const sidecar_cfg = try sub(t.allocator, fp8_key, "");
    defer t.allocator.free(sidecar_cfg);
    const null_qcfg = try sub(t.allocator, fp8_key, "\"quantization_config\":null,");
    defer t.allocator.free(null_qcfg);
    const null_qalt = try sub(t.allocator, fp8_key, "\"quantization\":null,");
    defer t.allocator.free(null_qalt);
    const bad_hidden = try subFrom(t.allocator, sidecar_cfg, "\"hidden_size\":2048", "\"hidden_size\":2560");
    defer t.allocator.free(bad_hidden);

    for ([_]Pack{ .ultra, .pro, .balanced, .compact, .micro }) |pack| {
        const s = try shape.parseWithSidecar(t.allocator, sidecar_cfg, pack);
        try t.expectEqual(shape.Format.tfq, s.format);
        try t.expectEqual(pack, s.pack);
        try t.expectEqual(@as(usize, 40), s.layers);
        try t.expectEqual(@as(u32, 2048), s.hidden);
        try t.expectEqual(@as(u32, 256), s.experts);
        try t.expectEqual(@as(u32, 8), s.topk);
        try t.expectEqualStrings(pack.name(), s.name());
        try t.expectError(quant_wrong, shape.parseWithSidecar(t.allocator, official, pack));
        try t.expectError(quant_wrong, shape.parseWithSidecar(t.allocator, null_qcfg, pack));
        try t.expectError(quant_wrong, shape.parseWithSidecar(t.allocator, null_qalt, pack));
        try t.expectError(shape_wrong, shape.parseWithSidecar(t.allocator, bad_hidden, pack));
    }
}
