//! Ergo geometry checks run without a Metal device.
const std = @import("std");
const config = @import("config.zig");
fn parse(json: []const u8) !config.ModelConfig {
    return config.ModelConfig.parseJson(std.testing.allocator, json);
}
fn changed(key: []const u8, value: std.json.Value) ![]u8 {
    const a = std.testing.allocator;
    var doc = try std.json.parseFromSlice(std.json.Value, a, sample_json, .{});
    defer doc.deinit();
    try doc.value.object.put(doc.arena.allocator(), key, value);
    return std.json.Stringify.valueAlloc(a, doc.value, .{});
}
const sample_json =
    \\{
    \\ "model_type":"ergo", "architectures":["ErgoForCausalLM"],
    \\ "num_hidden_layers":64, "hidden_size":8192, "vocab_size":262144,
    \\ "max_position_embeddings":1048576, "num_attention_heads":64,
    \\ "num_key_value_heads":8, "head_dim":128,
    \\ "local_attention_window":512, "global_attention_every_n_layers":4,
    \\ "rope_theta":1000000.0, "global_attention_scale":1.0, "rms_norm_eps":1e-12,
    \\ "first_dense_intermediate_size":32768, "intermediate_size":4096,
    \\ "num_experts":256, "num_experts_per_tok":8, "moe_intermediate_size":4096,
    \\ "shared_intermediate_size":8192, "moe_routed_scaling_factor":2.8284271247461903,
    \\ "moe_expert_output_rms_norm":true, "num_dense_blocks":1,
    \\ "moe_routing_method":"sigmoid_topk"
    \\}
;

test "Ergo config: published geometry and policy fields remain unchanged" {
    const c = try parse(sample_json);
    try std.testing.expectEqual(config.Arch.ergo, c.arch);
    try std.testing.expectEqual(@as(usize, 8192), c.hidden_size);
    try std.testing.expectEqual(@as(usize, 64), c.num_heads);
    try std.testing.expectEqual(@as(usize, 8), c.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), c.head_dim);
    try std.testing.expectEqual(@as(usize, 32768), c.first_dense_intermediate_size);
    try std.testing.expectEqual(@as(usize, 256), c.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 4096), c.moe_intermediate_size);
    try std.testing.expectEqual(@as(usize, 8192), c.moe_shared_intermediate_size);
    try std.testing.expectEqual(@as(usize, 512), c.local_attention_window);
    try std.testing.expectEqual(@as(usize, 4), c.global_attention_every_n_layers);
    try std.testing.expectEqual(@as(usize, 48), c.numErgoLocalLayers());
    try std.testing.expectEqual(@as(usize, 16), c.numErgoGlobalLayers());
    try std.testing.expectEqual(@as(f32, 2.8284271247461903), c.routed_scaling_factor);
    try std.testing.expectEqual(@as(f32, 1e-12), c.rms_eps);
    try std.testing.expectEqual(@as(f64, 1000000), c.rope_theta);
    try std.testing.expect(c.moe_expert_output_rms_norm);
    try std.testing.expect(c.rope_interleaved);
    try std.testing.expect(!c.layer_is_moe[0]);
    try std.testing.expect(c.layer_is_moe[63]);
}

test "Ergo config: aligned hidden size and integral GQA ratios are accepted" {
    for ([_]i64{ 8, 16, 64 }) |heads| {
        const json = try changed("num_attention_heads", .{ .integer = heads });
        defer std.testing.allocator.free(json);
        try std.testing.expectEqual(@as(usize, @intCast(heads)), (try parse(json)).num_heads);
    }
    const json = try changed("hidden_size", .{ .integer = 128 });
    defer std.testing.allocator.free(json);
    try std.testing.expectEqual(@as(usize, 128), (try parse(json)).hidden_size);
}

test "Ergo config: nine heads over eight KV heads is refused by field name" {
    const json = try changed("num_attention_heads", .{ .integer = 9 });
    defer std.testing.allocator.free(json);
    try std.testing.expectError(error.InvalidErgoConfig_num_key_value_heads, parse(json));
}

test "Ergo config: unaligned hidden size is refused by field name" {
    for ([_]i64{ 1, 127, 8191, 8193 }) |size| {
        const json = try changed("hidden_size", .{ .integer = size });
        defer std.testing.allocator.free(json);
        try std.testing.expectError(error.InvalidErgoConfig_hidden_size, parse(json));
    }
}

test "Ergo config: fewer heads than KV heads is refused by field name" {
    for ([_]i64{ 1, 4 }) |heads| {
        const json = try changed("num_attention_heads", .{ .integer = heads });
        defer std.testing.allocator.free(json);
        try std.testing.expectError(error.InvalidErgoConfig_num_key_value_heads, parse(json));
    }
}

test "Ergo config: architecture detection also enforces geometry" {
    const json = try changed("model_type", .{ .string = "other" });
    defer std.testing.allocator.free(json);
    try std.testing.expectEqual(config.Arch.ergo, (try parse(json)).arch);
    var doc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer doc.deinit();
    try doc.value.object.put(doc.arena.allocator(), "num_attention_heads", .{ .integer = 9 });
    const bad = try std.json.Stringify.valueAlloc(std.testing.allocator, doc.value, .{});
    defer std.testing.allocator.free(bad);
    try std.testing.expectError(error.InvalidErgoConfig_num_key_value_heads, parse(bad));
}

test "Ergo config: nested text config enforces geometry" {
    const good = try std.fmt.allocPrint(std.testing.allocator, "{{\"text_config\":{s}}}", .{sample_json});
    defer std.testing.allocator.free(good);
    try std.testing.expectEqual(config.Arch.ergo, (try parse(good)).arch);
    const bad = try changed("hidden_size", .{ .integer = 8193 });
    defer std.testing.allocator.free(bad);
    const nested = try std.fmt.allocPrint(std.testing.allocator, "{{\"text_config\":{s}}}", .{bad});
    defer std.testing.allocator.free(nested);
    try std.testing.expectError(error.InvalidErgoConfig_hidden_size, parse(nested));
}

test "Ergo config: zero hidden size or KV heads is refused by field name" {
    const hidden = try changed("hidden_size", .{ .integer = 0 });
    defer std.testing.allocator.free(hidden);
    try std.testing.expectError(error.InvalidErgoConfig_hidden_size, parse(hidden));
    const kv = try changed("num_key_value_heads", .{ .integer = 0 });
    defer std.testing.allocator.free(kv);
    try std.testing.expectError(error.InvalidErgoConfig_num_key_value_heads, parse(kv));
}

test "Ergo config: zero query heads is refused before the default head dimension divides" {
    const json = try changed("num_attention_heads", .{ .integer = 0 });
    defer std.testing.allocator.free(json);
    try std.testing.expectError(error.InvalidErgoConfig_num_attention_heads, parse(json));
}

test "Ergo config: negative and malformed geometry counts are refused by field name" {
    inline for (.{ "hidden_size", "num_attention_heads", "num_key_value_heads" }) |key| {
        const fault = @field(anyerror, "InvalidErgoConfig_" ++ key);
        for ([_]std.json.Value{ .{ .integer = -1 }, .{ .float = 8.5 }, .{ .string = "8" } }) |value| {
            const json = try changed(key, value);
            defer std.testing.allocator.free(json);
            try std.testing.expectError(fault, parse(json));
        }
    }
}

test "Ergo config: missing KV heads keeps the existing query-head default" {
    var doc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, sample_json, .{});
    defer doc.deinit();
    try std.testing.expect(doc.value.object.swapRemove("num_key_value_heads"));
    const json = try std.json.Stringify.valueAlloc(std.testing.allocator, doc.value, .{});
    defer std.testing.allocator.free(json);
    try std.testing.expectEqual(@as(usize, 64), (try parse(json)).num_kv_heads);
    const null_kv = try changed("num_key_value_heads", .null);
    defer std.testing.allocator.free(null_kv);
    try std.testing.expectEqual(@as(usize, 64), (try parse(null_kv)).num_kv_heads);
}

test "Ergo config: geometry checks leave other model families unchanged" {
    var doc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, sample_json, .{});
    defer doc.deinit();
    const a = doc.arena.allocator();
    doc.value.object.getPtr("architectures").?.array.clearRetainingCapacity();
    try doc.value.object.put(a, "model_type", .{ .string = "qwen2" });
    try doc.value.object.put(a, "hidden_size", .{ .integer = 8193 });
    try doc.value.object.put(a, "num_attention_heads", .{ .integer = 9 });
    const json = try std.json.Stringify.valueAlloc(std.testing.allocator, doc.value, .{});
    defer std.testing.allocator.free(json);
    const cfg = try parse(json);
    try std.testing.expectEqual(config.Arch.qwen2_dense, cfg.arch);
    try std.testing.expectEqual(@as(usize, 8193), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 9), cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_kv_heads);
}
