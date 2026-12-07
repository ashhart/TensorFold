//! Published Ergo key names, required-field refusals and non-default synthetic config controls.
const std = @import("std");
const Config = @import("ergo.zig").ErgoConfig;
fn parse(json: []const u8) !Config {
    return Config.parseJson(std.testing.allocator, json);
}

pub const sample_json =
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

const required = [_][]const u8{ "model_type", "num_hidden_layers", "hidden_size", "vocab_size", "max_position_embeddings", "num_attention_heads", "num_key_value_heads", "head_dim", "local_attention_window", "global_attention_every_n_layers", "rope_theta", "global_attention_scale", "rms_norm_eps", "first_dense_intermediate_size", "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_intermediate_size", "moe_routed_scaling_factor", "moe_expert_output_rms_norm", "num_dense_blocks", "moe_routing_method" };
fn refused(json: []const u8, key: []const u8) !void {
    if (parse(json)) |_| return error.AcceptedMissingOrMalformedErgoField else |err| {
        try std.testing.expect(std.mem.indexOf(u8, @errorName(err), key) != null);
    }
}
fn changed(key: []const u8, value: ?std.json.Value) ![]u8 {
    const a = std.testing.allocator;
    var doc = try std.json.parseFromSlice(std.json.Value, a, sample_json, .{});
    defer doc.deinit();
    if (value) |v| try doc.value.object.put(doc.arena.allocator(), key, v) else try std.testing.expect(doc.value.object.swapRemove(key));
    return std.json.Stringify.valueAlloc(a, doc.value, .{});
}

test "CUDA Ergo: published fields distinguish dense and routed widths" {
    const cfg = try parse(sample_json);
    try std.testing.expectEqual(@as(u32, 64), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 8192), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 262144), cfg.vocab_size);
    try std.testing.expectEqual(@as(u32, 1048576), cfg.max_position_embeddings);
    try std.testing.expectEqual(@as(u32, 64), cfg.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 8), cfg.num_key_value_heads);
    try std.testing.expectEqual(@as(u32, 128), cfg.head_dim);
    try std.testing.expectEqual(@as(u32, 256), cfg.num_experts);
    try std.testing.expectEqual(@as(u32, 8), cfg.top_k);
    try std.testing.expectEqual(@as(u32, 8192), cfg.shared_intermediate_size);
    try std.testing.expectEqual(@as(u32, 32768), cfg.dense_intermediate_size);
    try std.testing.expectEqual(@as(u32, 4096), cfg.moe_intermediate_size);
    try std.testing.expectEqual(@as(u32, 512), cfg.sliding_window);
    try std.testing.expectEqual(@as(u32, 48), cfg.localLayerCount());
    try std.testing.expectEqual(@as(u32, 16), cfg.globalLayerCount());
    try std.testing.expectEqual(@as(f32, 2.8284271247461903), cfg.routed_scaling_factor);
    try std.testing.expectEqual(@as(f32, 1e-12), cfg.rms_norm_eps);
    try std.testing.expectEqual(@as(f32, 1000000.0), cfg.rope_theta);
}

test "CUDA Ergo: non-default published scalars and topology are read rather than defaulted" {
    const a = std.testing.allocator;
    const edits = .{
        .{ "local_attention_window", std.json.Value{ .integer = 768 } },
        .{ "global_attention_every_n_layers", std.json.Value{ .integer = 5 } },
        .{ "moe_routed_scaling_factor", std.json.Value{ .float = 2.25 } },
        .{ "first_dense_intermediate_size", std.json.Value{ .integer = 16384 } },
        .{ "num_dense_blocks", std.json.Value{ .integer = 2 } },
        .{ "global_attention_scale", std.json.Value{ .float = -0.5 } },
        .{ "moe_routed_scaling_factor", std.json.Value{ .float = 0 } },
    };
    inline for (edits, 0..) |edit, i| {
        const json = try changed(edit[0], edit[1]);
        defer a.free(json);
        const cfg = try parse(json);
        switch (i) {
            0 => try std.testing.expectEqual(@as(u32, 768), cfg.sliding_window),
            1 => {
                try std.testing.expectEqual(@as(u32, 12), cfg.globalLayerCount());
                try std.testing.expect(cfg.isLocalLayer(3));
                try std.testing.expect(cfg.isGlobalLayer(4));
            },
            2 => try std.testing.expectEqual(@as(f32, 2.25), cfg.routed_scaling_factor),
            3 => try std.testing.expectEqual(@as(u32, 16384), cfg.dense_intermediate_size),
            4 => {
                try std.testing.expect(!cfg.isMoeLayer(1));
                try std.testing.expect(cfg.isMoeLayer(2));
            },
            5 => try std.testing.expectEqual(@as(f32, -0.5), cfg.global_attention_scale),
            6 => try std.testing.expectEqual(@as(f32, 0), cfg.routed_scaling_factor),
            else => unreachable,
        }
    }
}

test "CUDA Ergo: every required published field rejects absence null and wrong type by name" {
    const a = std.testing.allocator;
    for (required) |key| {
        for ([_]?std.json.Value{ null, .null, .{ .string = "wrong type" } }) |value| {
            if (std.mem.eql(u8, key, "global_attention_scale") and value != null and value.? == .null) continue; // below
            const malformed: ?std.json.Value = if (std.mem.eql(u8, key, "model_type") and value != null and value.? == .string) .{ .integer = 7 } else value;
            const json = try changed(key, malformed);
            defer a.free(json);
            try refused(json, key);
        }
    }
}

test "CUDA Ergo: unsupported routing normalization and dense-count policies name the field" {
    const a = std.testing.allocator;
    const edits = .{
        .{ "moe_routing_method", std.json.Value{ .string = "softmax" } },
        .{ "moe_expert_output_rms_norm", std.json.Value{ .bool = false } },
        .{ "num_dense_blocks", std.json.Value{ .integer = 65 } },
        .{ "moe_routed_scaling_factor", std.json.Value{ .float = 1e100 } },
        .{ "global_attention_every_n_layers", std.json.Value{ .integer = 0 } },
    };
    inline for (edits) |edit| {
        const json = try changed(edit[0], edit[1]);
        defer a.free(json);
        try refused(json, edit[0]);
    }
}

test "CUDA Ergo: legacy names cannot satisfy required published keys" {
    const a = std.testing.allocator;
    const aliases = .{
        .{ "local_attention_window", "sliding_window" },
        .{ "global_attention_every_n_layers", "local_layer_period" },
        .{ "moe_routed_scaling_factor", "routed_scaling_factor" },
        .{ "num_experts", "num_routed_experts" },
        .{ "num_experts_per_tok", "top_k" },
        .{ "shared_intermediate_size", "shared_expert_intermediate_size" },
    };
    inline for (aliases) |pair| {
        var doc = try std.json.parseFromSlice(std.json.Value, a, sample_json, .{});
        defer doc.deinit();
        const val = doc.value.object.get(pair[0]).?;
        try std.testing.expect(doc.value.object.swapRemove(pair[0]));
        try doc.value.object.put(doc.arena.allocator(), pair[1], val);
        const json = try std.json.Stringify.valueAlloc(a, doc.value, .{});
        defer a.free(json);
        try refused(json, pair[0]);
    }
    const json = try changed("first_dense_intermediate_size", null);
    defer a.free(json);
    try refused(json, "first_dense_intermediate_size");
}

test "CUDA Ergo: validate bounds expert count before router use" {
    var cfg: Config = .{};
    cfg.num_experts = 256;
    try cfg.validate();
    for ([_]u32{ 0, 257, std.math.maxInt(u32) }) |count| {
        cfg.num_experts = count;
        try std.testing.expectError(error.InvalidErgoConfig_num_experts, cfg.validate());
    }
}

test "CUDA Ergo: validate bounds layers before schedule traversal" {
    var cfg: Config = .{};
    cfg.num_hidden_layers = 128;
    try cfg.validate();
    try std.testing.expectEqual(@as(u32, 96), cfg.localLayerCount());
    try std.testing.expectEqual(@as(u32, 32), cfg.globalLayerCount());
    for ([_]u32{ 0, 129, std.math.maxInt(u32) }) |count| {
        cfg.num_hidden_layers = count;
        try std.testing.expectError(error.InvalidErgoConfig_num_hidden_layers, cfg.validate());
    }
}

test "CUDA Ergo: JSON parsing enforces expert and layer bounds by name" {
    const a = std.testing.allocator;
    inline for (.{ .{ "num_experts", 256 }, .{ "num_hidden_layers", 128 } }) |limit| {
        const json = try changed(limit[0], .{ .integer = limit[1] });
        defer a.free(json);
        _ = try parse(json);
        for ([_]i64{ limit[1] + 1, std.math.maxInt(u32) }) |count| {
            const oversized = try changed(limit[0], .{ .integer = count });
            defer a.free(oversized);
            try refused(oversized, limit[0]);
        }
    }
}

test "CUDA Ergo: a null global_attention_scale, as the published configs write it, is no extra scale (1.0)" {
    const a = std.testing.allocator;
    const json = try changed("global_attention_scale", .null);
    defer a.free(json);
    const cfg = try Config.parseJson(a, json);
    try std.testing.expectEqual(@as(f32, 1.0), cfg.global_attention_scale);
    var globals: usize = 0;
    for (0..cfg.num_hidden_layers) |layer| if (cfg.isGlobalLayer(@intCast(layer))) {
        try std.testing.expectEqual(@as(f32, 1.0), try cfg.qkScale(@intCast(layer))); // Q and K times exactly 1
        globals += 1;
    };
    try std.testing.expect(globals > 0);
}
