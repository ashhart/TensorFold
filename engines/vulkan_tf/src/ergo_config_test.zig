//! Published Ergo key names, required-field refusals and non-default synthetic config controls.
const std = @import("std");
const config = @import("config.zig");
const Config = config.ModelConfig;
const ModelConfig = Config;
const Arch = config.Arch;
const QuantFormat = config.QuantFormat;
const MoeStyle = config.MoeStyle;
const LayerKind = config.LayerKind;
fn parse(json: []const u8) !Config {
    return Config.parseJsonBytes(std.testing.allocator, json);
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

test "Ergo config: published fields distinguish dense and routed widths" {
    const cfg = try parse(sample_json);
    try std.testing.expectEqual(@as(usize, 64), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 8192), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 262144), cfg.vocab_size);
    try std.testing.expectEqual(@as(usize, 1048576), cfg.max_position);
    try std.testing.expectEqual(@as(usize, 64), cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), cfg.head_dim);
    try std.testing.expectEqual(@as(usize, 256), cfg.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 8192), cfg.moe_shared_intermediate_size);
    try std.testing.expectEqual(@as(usize, 32768), cfg.intermediate_size);
    try std.testing.expectEqual(@as(usize, 4096), cfg.moe_intermediate_size);
    try std.testing.expectEqual(@as(usize, 512), cfg.sliding_window);
    try std.testing.expectEqual(@as(usize, 48), localCount(cfg));
    try std.testing.expectEqual(@as(usize, 16), (cfg.num_layers - localCount(cfg)));
    try std.testing.expectEqual(@as(f32, 2.8284271247461903), cfg.routed_scaling_factor);
    try std.testing.expectEqual(@as(f32, 1e-12), cfg.rms_eps);
    try std.testing.expectEqual(@as(f64, 1000000.0), cfg.rope_theta);
}

test "Ergo config: non-default published scalars and topology are read rather than defaulted" {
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
            0 => try std.testing.expectEqual(@as(usize, 768), cfg.sliding_window),
            1 => {
                try std.testing.expectEqual(@as(usize, 12), (cfg.num_layers - localCount(cfg)));
                try std.testing.expect(cfg.layer_is_sliding[3]);
                try std.testing.expect(cfg.layer_has_nope[4]);
            },
            2 => try std.testing.expectEqual(@as(f32, 2.25), cfg.routed_scaling_factor),
            3 => try std.testing.expectEqual(@as(usize, 16384), cfg.intermediate_size),
            4 => {
                try std.testing.expect(!cfg.layer_is_moe[1]);
                try std.testing.expect(cfg.layer_is_moe[2]);
            },
            5 => try std.testing.expectEqual(@as(f32, -0.5), cfg.global_attention_scale),
            6 => try std.testing.expectEqual(@as(f32, 0), cfg.routed_scaling_factor),
            else => unreachable,
        }
    }
}

test "Ergo config: every required published field rejects absence null and wrong type by name" {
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

test "Ergo config: unsupported routing normalization and dense-count policies name the field" {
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

test "Ergo config: legacy names cannot satisfy required published keys" {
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

fn localCount(cfg: Config) usize {
    var n: usize = 0;
    for (cfg.layer_is_sliding[0..cfg.num_layers]) |v| if (v) {
        n += 1;
    };
    return n;
}

test "parseJsonBytes parses Amazon-FMR/Ergo config with 3:1 local/global schedule and TFQ quant" {
    const a = std.testing.allocator;
    const ergo_json =
        \\{
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "model_type": "ergo",
        \\  "hidden_size": 8192,
        \\  "first_dense_intermediate_size": 32768,
        \\  "intermediate_size": 4096,
        \\  "num_hidden_layers": 64,
        \\  "vocab_size": 262144,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "max_position_embeddings": 1048576,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "local_attention_window": 512,
        \\  "global_attention_every_n_layers": 4,
        \\  "num_dense_blocks": 1,
        \\  "moe_expert_output_rms_norm": true,
        \\  "moe_routing_method": "sigmoid_topk",
        \\  "num_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 4096,
        \\  "shared_intermediate_size": 8192,
        \\  "moe_routed_scaling_factor": 2.8284271247461903,
        \\  "global_attention_scale": 1.25,
        \\  "bos_token_id": 2,
        \\  "eos_token_id": [1, 248],
        \\  "quantization_config": { "mode": "tfq5", "bits": 3 }
        \\}
    ;
    const cfg = try ModelConfig.parseJsonBytes(a, ergo_json);
    try std.testing.expectEqual(Arch.ergo, cfg.arch);
    try std.testing.expect(cfg.is_ergo);
    try std.testing.expectEqual(QuantFormat.tfq5, cfg.quant_format);
    try std.testing.expectEqual(@as(usize, 64), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 8192), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 32768), cfg.intermediate_size);
    try std.testing.expectEqual(@as(usize, 262144), cfg.vocab_size);
    try std.testing.expectEqual(@as(usize, 1048576), cfg.max_position);
    try std.testing.expectEqual(@as(usize, 64), cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), cfg.head_dim);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-12), cfg.rms_eps, 1e-15);
    try std.testing.expectEqual(@as(f64, 1_000_000.0), cfg.rope_theta);
    try std.testing.expect(cfg.rope_interleaved);
    try std.testing.expect(cfg.has_qk_norm);
    try std.testing.expect(cfg.has_post_norms);
    try std.testing.expect(!cfg.attn_output_gate);
    try std.testing.expectEqual(@as(usize, 512), cfg.sliding_window);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), cfg.global_attention_scale, 1e-6);
    try std.testing.expectEqual(MoeStyle.relu2_sigmoid, cfg.moe_style);
    try std.testing.expect(cfg.moe_use_sigmoid);
    try std.testing.expectEqual(@as(usize, 256), cfg.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), cfg.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 4096), cfg.moe_intermediate_size);
    try std.testing.expectEqual(@as(usize, 8192), cfg.moe_shared_intermediate_size);
    try std.testing.expect(cfg.has_shared_expert);
    try std.testing.expect(!cfg.shared_expert_gated);
    try std.testing.expectApproxEqAbs(@as(f32, 2.8284271247461903), cfg.routed_scaling_factor, 1e-5);
    try std.testing.expectEqual(@as(?u32, 2), cfg.bos_token_id);
    try std.testing.expect(cfg.isEos(1));
    try std.testing.expect(cfg.isEos(248));

    // Verify Layer 0 dense / Layers 1..63 MoE and 3:1 local SWA / global NoPE schedule
    var n_local: usize = 0;
    var n_global: usize = 0;
    for (0..64) |li| {
        try std.testing.expectEqual(LayerKind.full, cfg.layer_kinds[li]);
        try std.testing.expectEqual(li > 0, cfg.layer_is_moe[li]);
        const exp_local = ((li + 1) % 4 != 0);
        try std.testing.expectEqual(exp_local, cfg.layer_is_sliding[li]);
        try std.testing.expectEqual(!exp_local, cfg.layer_has_nope[li]);
        if (cfg.layer_is_sliding[li]) n_local += 1 else n_global += 1;
    }
    try std.testing.expectEqual(@as(usize, 48), n_local);
    try std.testing.expectEqual(@as(usize, 16), n_global);
}

test "Ergo config: expert and layer limits are accepted at the boundary" {
    const a = std.testing.allocator;
    const experts = try changed("num_experts", .{ .integer = 256 });
    defer a.free(experts);
    try std.testing.expectEqual(@as(usize, 256), (try parse(experts)).n_routed_experts);
    const layers = try changed("num_hidden_layers", .{ .integer = 128 });
    defer a.free(layers);
    const cfg = try parse(layers);
    try std.testing.expectEqual(@as(usize, 128), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 96), localCount(cfg));
    try std.testing.expect(cfg.layer_has_nope[127]);
}

test "Ergo config: oversized expert and layer counts are refused by name" {
    const a = std.testing.allocator;
    inline for (.{ .{ "num_experts", 257 }, .{ "num_hidden_layers", 129 } }) |limit| {
        for ([_]i64{ limit[1], std.math.maxInt(u32) }) |count| {
            const json = try changed(limit[0], .{ .integer = count });
            defer a.free(json);
            try refused(json, limit[0]);
        }
    }
}

test "Ergo config: aligned hidden size and integral GQA ratios are accepted" {
    const a = std.testing.allocator;
    const published = try parse(sample_json);
    try std.testing.expectEqual(@as(usize, 8192), published.hidden_size);
    try std.testing.expectEqual(@as(usize, 64), published.num_heads);
    try std.testing.expectEqual(@as(usize, 8), published.num_kv_heads);
    for ([_]i64{ 8, 16, 64 }) |heads| {
        const json = try changed("num_attention_heads", .{ .integer = heads });
        defer a.free(json);
        try std.testing.expectEqual(@as(usize, @intCast(heads)), (try parse(json)).num_heads);
    }
    const aligned = try changed("hidden_size", .{ .integer = 128 });
    defer a.free(aligned);
    try std.testing.expectEqual(@as(usize, 128), (try parse(aligned)).hidden_size);
}

test "Ergo config: nine heads over eight KV heads is refused by field name" {
    const json = try changed("num_attention_heads", .{ .integer = 9 });
    defer std.testing.allocator.free(json);
    try refused(json, "num_key_value_heads");
}

test "Ergo config: unaligned hidden size is refused by field name" {
    for ([_]i64{ 1, 127, 8191, 8193 }) |size| {
        const json = try changed("hidden_size", .{ .integer = size });
        defer std.testing.allocator.free(json);
        try refused(json, "hidden_size");
    }
}

test "Ergo config: zero counts and fewer heads than KV heads are refused by field name" {
    inline for (.{
        .{ "num_attention_heads", 0, "num_attention_heads" },
        .{ "num_attention_heads", 4, "num_key_value_heads" },
        .{ "num_key_value_heads", 0, "num_key_value_heads" },
        .{ "num_key_value_heads", 128, "num_key_value_heads" },
        .{ "hidden_size", 0, "hidden_size" },
    }) |edit| {
        const json = try changed(edit[0], .{ .integer = edit[1] });
        defer std.testing.allocator.free(json);
        try refused(json, edit[2]);
    }
}

test "Ergo config: a null global_attention_scale, as the published configs write it, is no extra scale (1.0)" {
    const a = std.testing.allocator;
    const json = try changed("global_attention_scale", .null);
    defer a.free(json);
    const cfg = try parse(json);
    try std.testing.expectEqual(@as(f32, 1.0), cfg.global_attention_scale);
    const ergo = @import("ergo.zig");
    // a global layer's attention scale is the local one exactly: times 1.0
    try std.testing.expectEqual(ergo.attentionScale(cfg.head_dim, true, cfg.global_attention_scale), ergo.attentionScale(cfg.head_dim, false, cfg.global_attention_scale));
}
