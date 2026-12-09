//! Exercise Qwen's real placement hook from config geometry, without checkpoint tensors or a CUDA device.
const std = @import("std");
const api = @import("engine_api");
const Geometry = @import("cuda_geometry.zig").Geometry;
const learn_shape = @import("cuda_learn_shape.zig");
const train = @import("cuda_train.zig");
const weights = @import("cuda_weights.zig");
const host_embed = @import("cuda_host_embed.zig");
const cache = @import("cuda_cache.zig");
const placement = @import("cuda_host_placement.zig");
const weightPlacement = @import("cuda_host_placement.zig").weightPlacement;

const dense_config =
    \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
    \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
    \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
    \\ "hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
    \\ "linear_num_value_heads":48,"num_attention_heads":24,"num_key_value_heads":4,"rms_norm_eps":1e-06,
    \\ "max_position_embeddings":262144,"tie_word_embeddings":false,
    \\ "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
    \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
;

const moe_config =
    \\{"model_type":"qwen3_5_moe","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
    \\ "text_config":{"model_type":"qwen3_5_moe_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
    \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
    \\ "hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,
    \\ "num_experts_per_tok":8,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
    \\ "linear_num_value_heads":32,"num_attention_heads":16,"num_key_value_heads":2,"rms_norm_eps":1e-06,
    \\ "max_position_embeddings":262144,
    \\ "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
    \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
;

fn checkConfig(text: []const u8, model_type: []const u8, bits: u8) !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = text });
    var path_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const g = try Geometry.read(a, io, dir);
    try std.testing.expectEqual(bits, g.bits.embed);
    const o: api.Open = .{ .dir = dir, .model_type = model_type, .embedding_residency = .host };
    try std.testing.expectError(error.EmbeddingHostOffloadUnavailableOnUnifiedMemory, weightPlacement(a, io, o, true));
    const host = (try weightPlacement(a, io, o, false)).?;
    const other_pins = try placement.startupPinnedBytes(a, io, o, g);
    try std.testing.expectEqual(@as(u64, @intCast(weights.embedBytes(g))) + other_pins, host.host_resident);
    try std.testing.expect(other_pins >= @as(u64, @intCast(@import("cuda_round.zig").bytes)) + @as(u64, @intCast(@import("cuda_engine.zig").most_verify * g.vocab * 2)));
    try std.testing.expectEqual(@as(u64, @intCast(weights.totalWithoutEmbedding(g))), host.device_resident);
    try std.testing.expectEqual(host.host_resident, host.host_startup_peak.?);
    try std.testing.expectEqual(host.host_resident, host.host_serving);

    var automatic = o;
    automatic.embedding_residency = .auto;
    try std.testing.expect((try weightPlacement(a, io, automatic, false)) == null);
    var device = o;
    device.embedding_residency = .device;
    try std.testing.expect((try weightPlacement(a, io, device, false)) == null);
}

test "Qwen dense affine Q4 and Q8 placement is selected only for explicit host residency" {
    try checkConfig(dense_config, "qwen3_5", 4);
    const q8 = try std.mem.replaceOwned(u8, std.testing.allocator, dense_config, "\"bits\":4", "\"bits\":8");
    defer std.testing.allocator.free(q8);
    try checkConfig(q8, "qwen3_5", 8);
}

test "Qwen MoE affine Q4 placement uses the same exact geometry-backed hook" {
    try checkConfig(moe_config, "qwen3_5_moe", 4);
}

const kv_precision_config =
    \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
    \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
    \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
    \\ "hidden_size":256,"intermediate_size":64,"num_hidden_layers":1,"vocab_size":64,"linear_num_key_heads":1,
    \\ "linear_num_value_heads":1,"num_attention_heads":1,"num_key_value_heads":1,"rms_norm_eps":1e-06,
    \\ "max_position_embeddings":262144,"tie_word_embeddings":false,
    \\ "layer_types":["full_attention"],
    \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
;

test "Qwen pre-open affine placement uses the requested KV precision" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = kv_precision_config });
    var path_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const g = try Geometry.read(a, io, dir);
    const o: api.Open = .{ .dir = dir, .model_type = "qwen3_5", .embedding_residency = .host, .kv8 = true };
    const fp8 = (try weightPlacement(a, io, o, false)).?;
    var bf16_options = o;
    bf16_options.kv8 = false;
    const bf16 = (try weightPlacement(a, io, bf16_options, false)).?;

    const page_tokens = try cache.pageTest();
    const keep_late = cache.keepLate();
    const fp8_plan = try cache.startupPlan(g, true, page_tokens, keep_late);
    const bf16_plan = try cache.startupPlan(g, false, page_tokens, keep_late);
    const fp8_expected = host_embed.affineLoadPeakBytes(
        fp8.device_resident,
        fp8.device_staging,
        0,
        0,
        0,
        @intCast(fp8_plan.temporary_cache),
        @intCast(fp8_plan.recurrent_resident),
        @intCast(@import("cuda_round.zig").bytes),
        0,
        0,
    );
    const bf16_expected = host_embed.affineLoadPeakBytes(
        bf16.device_resident,
        bf16.device_staging,
        0,
        0,
        0,
        @intCast(bf16_plan.temporary_cache),
        @intCast(bf16_plan.recurrent_resident),
        @intCast(@import("cuda_round.zig").bytes),
        0,
        0,
    );
    try std.testing.expectEqual(fp8_expected, fp8.device_startup_peak.?);
    try std.testing.expectEqual(bf16_expected, bf16.device_startup_peak.?);
    try std.testing.expect(fp8_plan.temporary_cache < bf16_plan.temporary_cache);
    try std.testing.expect(fp8.device_startup_peak.? < bf16.device_startup_peak.?);
}

test "Qwen host placement preserves config errors" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    var path_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const o: api.Open = .{ .dir = dir, .model_type = "qwen3_5", .embedding_residency = .host };
    try std.testing.expectError(error.UnsupportedQwenConfig, weightPlacement(a, io, o, false));
}

test "Qwen startup planning applies the configured loop override" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const loop_config = try std.mem.replaceOwned(
        u8,
        a,
        dense_config,
        "\"model_type\":\"qwen3_5\",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"},",
        "\"model_type\":\"sensenova_loop\",\"loop_settings\":{\"start\":1,\"end\":3,\"eval_count\":1,\"counts\":[1]},",
    );
    defer a.free(loop_config);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = loop_config });
    var path_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const g = try Geometry.read(a, io, dir);
    const base = try placement.plannedGeometry(g, null);
    const overridden = try placement.plannedGeometry(g, 4);
    try std.testing.expectEqual(@as(usize, 3), base.deltas());
    try std.testing.expectEqual(@as(usize, 9), overridden.deltas());

    const base_plan = try cache.startupPlan(base, false, 0, false);
    const overridden_plan = try cache.startupPlan(overridden, false, 0, false);
    try std.testing.expect(base_plan.temporary_cache != overridden_plan.temporary_cache);
}

test "Qwen on-demand learning reserves its exact future pinned buffers" {
    var g: Geometry = .{
        .hidden = 5120,
        .intermediate = 17408,
        .layers = 64,
        .vocab = 248320,
        .k_heads = 16,
        .v_heads = 48,
        .q_heads = 24,
        .kv_heads = 4,
        .eps = 1e-6,
        .tied = false,
        .context = 4096,
        .linear = @splat(false),
    };
    for (0..g.layers) |i| g.linear[i] = @import("cuda_learn_shape.zig").linear(i);
    const training = try @import("cuda_learn_shape.zig").from(g);
    const expected: u64 = @intCast(@import("cuda_train.zig").pinnedBytes(training));
    try std.testing.expect(expected > 0);
    try std.testing.expectEqual(expected, placement.futureHostCommitmentFor(g));
    g.layers -= 1;
    try std.testing.expectEqual(@as(u64, 0), placement.futureHostCommitmentFor(g));
}

test "trainer pinned-host admission counts every mapped buffer" {
    var total: usize = 0;
    for (train.pinnedSizes(learn_shape.the_27b)) |bytes| total += @max(bytes, 16);
    try std.testing.expectEqual(total, train.pinnedBytes(learn_shape.the_27b));
    try std.testing.expectEqual(train.pack_rows * 20, train.pinnedSizes(learn_shape.the_27b)[0]);
    try std.testing.expectEqual(learn_shape.the_27b.layers * train.pack_rows * learn_shape.the_27b.hidden * 2, train.pinnedSizes(learn_shape.the_27b)[1]);
}
