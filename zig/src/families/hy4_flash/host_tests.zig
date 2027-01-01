const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const engram = @import("engram.zig");
const engram_rows = @import("engram_rows.zig");
const loader = @import("loader.zig");

test {
    _ = @import("config.zig");
    _ = @import("route_window.zig");
    _ = @import("greedy_key.zig");
    _ = @import("serve_snapshot_layout.zig");
    _ = @import("attention_slots.zig");
    _ = @import("mla_attention.zig");
    _ = @import("index_groups.zig");
    _ = @import("rope.zig");
    _ = @import("rank_weights.zig");
    _ = @import("cuda_model.zig");
    _ = @import("cuda_model_load.zig");
    _ = @import("index_recall.zig");
    _ = @import("cache_slots.zig");
    _ = @import("lookup_rows.zig");
    _ = @import("forward.zig");
    _ = @import("exl3_weights.zig");
    _ = @import("mla_weights.zig");
    _ = @import("fp8_weights_test.zig");
    _ = @import("fp8_weights_nvfp4_test.zig");
    _ = @import("nvfp4_weights_test.zig");
    _ = @import("fp8_pack_test.zig");
    _ = @import("vision_config_test.zig");
    _ = @import("vision_prompt.zig");
    _ = @import("hc_cuda.zig");
    _ = @import("ihc_fused_cuda.zig");
    _ = @import("route_cuda.zig");
    _ = @import("rows_cuda.zig");
    _ = @import("dfly2_glue_cuda.zig");
    _ = @import("engram_fp8_cuda.zig");
    _ = @import("mla_paged_cuda.zig");
    _ = @import("mla_c1_cuda.zig");
    _ = @import("mla_c2_cuda.zig");
    _ = @import("index_paged_cuda.zig");
    _ = @import("engram_trellis_test.zig");
    _ = @import("cuda_exl3_linear_test.zig");
    if (@import("builtin").os.tag == .linux) _ = @import("bf16_rows_test.zig");
}

fn tensor(dtype: core.checkpoint_host.DType, rows: usize, width: usize, bytes: []const u8) core.checkpoint_host.Tensor {
    var result: core.checkpoint_host.Tensor = .{ .dtype = dtype, .rank = 2, .shape = @splat(0), .bytes = bytes };
    result.shape[0..2].* = .{ rows, width };
    return result;
}

test "Engram gathers the selected affine rows in token and head order" {
    const n = engram.columns * 2;
    var words: [n][4]u32 = undefined;
    var offsets: [engram.columns]u32 = undefined;
    for (&words, 0..) |*row, i| row.* = @splat(if (i % 2 == 0) 0x11111111 else 0xeeeeeeee);
    for (&offsets, 0..) |*offset, i| offset.* = @intCast(i * 2);
    const scales: [n]u16 = @splat(0x3f80); // BF16 1.0
    const biases: [n]u16 = @splat(0xbf80); // BF16 -1.0
    const lookup = [2]u32{ 0, 1 };
    const table: engram_rows.Table = .{
        .map = .{ .bytes = std.mem.asBytes(&lookup), .pad = 0 },
        .hash = .{ .multipliers = .{ 3, 5, 7 }, .primes = @splat(2), .offsets = offsets },
        .storage = .{ .affine = .{
            .words = tensor(.u32, n, 4, std.mem.asBytes(&words)),
            .scales = tensor(.bf16, n, 1, std.mem.asBytes(&scales)),
            .biases = tensor(.bf16, n, 1, std.mem.asBytes(&biases)),
            .bits = 4,
            .group = 32,
        } },
        .width = 32,
    };
    const a = std.testing.allocator;
    const window0 = [3]u32{ 1, 0, 1 };
    const window1 = [3]u32{ 0xffffffff, 0, 1 };
    var out: [2 * engram.columns * 32]u16 = undefined;
    try table.gather(a, &.{ window0, window1 }, &out);
    for (out, 0..) |word, i| {
        const head = (i / 32) % engram.columns;
        const from_first = i / 32 < engram.columns;
        const on = from_first == (head < engram.heads);
        try std.testing.expectEqual(@as(u16, if (on) 0x4150 else 0), word); // BF16 13.0 or 0.0
    }
    try std.testing.expectError(error.BadEngramOutput, table.gather(a, &.{window0}, out[1..]));
}

test "Engram gathers direct BF16 rows in token and head order" {
    const n = engram.columns * 2;
    var rows: [n][32]u16 = undefined;
    var offsets: [engram.columns]u32 = undefined;
    for (&rows, 0..) |*row, i| row.* = @splat(if (i % 2 == 0) 0x3f80 else 0x4150);
    for (&offsets, 0..) |*offset, i| offset.* = @intCast(i * 2);
    const lookup = [2]u32{ 0, 1 };
    const table: engram_rows.Table = .{
        .map = .{ .bytes = std.mem.asBytes(&lookup), .pad = 0 },
        .hash = .{ .multipliers = .{ 3, 5, 7 }, .primes = @splat(2), .offsets = offsets },
        .storage = .{ .bf16 = tensor(.bf16, n, 32, std.mem.asBytes(&rows)) },
        .width = 32,
    };
    const a = std.testing.allocator;
    const window0 = [3]u32{ 1, 0, 1 };
    const window1 = [3]u32{ 0xffffffff, 0, 1 };
    var out: [2 * engram.columns * 32]u16 = undefined;
    try table.gather(a, &.{ window0, window1 }, &out);
    for (out, 0..) |word, i| {
        const head = (i / 32) % engram.columns;
        const from_first = i / 32 < engram.columns;
        const on = from_first == (head < engram.heads);
        try std.testing.expectEqual(@as(u16, if (on) 0x4150 else 0x3f80), word);
    }
    try std.testing.expectError(error.BadEngramOutput, table.gather(a, &.{window0}, out[1..]));
}

test "Engram gathers EXL3 rows with each head's own bias" {
    const codec = @import("engram_trellis.zig");
    const n = engram.columns * 2;
    var rows: [n][codec.row_bytes]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    for (&rows) |*row| {
        prng.random().bytes(row);
        std.mem.writeInt(u16, row[0..2], @bitCast(@as(f16, 0.125)), .little);
    }
    var offsets: [engram.columns]u32 = undefined;
    for (&offsets, 0..) |*offset, i| offset.* = @intCast(i * 2);
    var bias: [engram.columns][codec.width]f16 = undefined;
    for (&bias, 0..) |*head, i| head.* = @splat(@floatFromInt(i));
    const lookup = [2]u32{ 0, 1 };
    const table: engram_rows.Table = .{
        .map = .{ .bytes = std.mem.asBytes(&lookup), .pad = 0 },
        .hash = .{ .multipliers = .{ 3, 5, 7 }, .primes = @splat(2), .offsets = offsets },
        .storage = .{ .trellis = .{ .rows = tensor(.i16, n, codec.words_per_row, std.mem.asBytes(&rows)), .bias = bias } },
        .width = codec.width,
    };
    const a = std.testing.allocator;
    const window = [3]u32{ 1, 0, 1 };
    var out: [engram.columns * codec.width]u16 = undefined;
    try table.gather(a, &.{window}, &out);
    for (table.windowRows(window), 0..) |row, head| {
        var want: [codec.width]u16 = undefined;
        codec.decodeRow(&rows[row], &bias[head], &want);
        try std.testing.expectEqualSlices(u16, &want, out[head * codec.width ..][0..codec.width]);
    }
    try std.testing.expectError(error.BadEngramOutput, table.gather(a, &.{window}, out[1..]));
}

const auxiliary_data = [2]u8{ 0, 0 };
const auxiliary_entries = [_]core.checkpoint_fixture.Entry{
    .{ .name = "model.norm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.token_key_projection.weight", .dtype = "U32", .shape = &.{1}, .bytes = &auxiliary_wide_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.token_key_projection.scales", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.token_key_projection.biases", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.query_projection.weight", .dtype = "U32", .shape = &.{1}, .bytes = &auxiliary_wide_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.query_projection.scales", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.query_projection.biases", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.head_weight_projection.weight", .dtype = "U32", .shape = &.{1}, .bytes = &auxiliary_wide_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.head_weight_projection.scales", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.head_weight_projection.biases", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.key_value_projection.weight", .dtype = "F32", .shape = &.{1}, .bytes = &auxiliary_wide_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.key_gate_projection.weight", .dtype = "F32", .shape = &.{1}, .bytes = &auxiliary_wide_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.intra_group_ape", .dtype = "F32", .shape = &.{1}, .bytes = &auxiliary_wide_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.key_norm.weight", .dtype = "F32", .shape = &.{1}, .bytes = &auxiliary_wide_data },
    .{ .name = "model.layers.0.self_attn.compressed_indexer.token_key_norm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.final_norm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.confidence_head.proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.confidence_head.proj.bias", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.mtp_fusion.enorm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.mtp_fusion.hnorm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.mtp_fusion.gate", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.mtp_fusion.eh_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.hidden_correction.embed_norm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.hidden_correction.hidden_norm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.hidden_correction.gate_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.hidden_correction.up_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.hidden_correction.down_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.input_layernorm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.post_attention_layernorm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.post_proj_norm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.q_a_layernorm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.kv_a_layernorm.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.q_a_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.q_b_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.kv_b_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.linear_gate.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.o_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.self_attn.learnable_sink_param", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.mlp.gate_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.mlp.up_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "model.dfly_layers.0.mlp.down_proj.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
    .{ .name = "vit.embeddings.patch_embedding.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data },
};

const auxiliary_wide_data = [4]u8{ 0, 0, 0, 0 };

test "the CUDA loader owns complete auxiliary tensors but refuses a stray" {
    const fixture = core.checkpoint_fixture;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const parsed = try @import("config.zig").parse(a, @embedFile("config_fixture.json"));
    defer parsed.deinit();
    var model = parsed.value;
    model.text_config.num_hidden_layers = 1;
    model.text_config.layer_types = &.{.deepseek_sparse_attention};
    model.text_config.mlp_layer_types = &.{.dense};
    model.text_config.engram_layer_ids = &.{};
    model.dfly_num_hidden_layers = 1;
    model.dfly_target_index_layer = &.{0};
    model.dfly_target_kv_layers = &.{0};
    for ([_]bool{ false, true }) |with_stray| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var entries: std.ArrayList(fixture.Entry) = .empty;
        defer entries.deinit(a);
        try entries.appendSlice(a, &auxiliary_entries);
        if (with_stray) try entries.append(a, .{ .name = "model.dfly_layers.stray.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &auxiliary_data });
        try fixture.write(a, io, tmp.dir, "model.safetensors", entries.items);
        const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir);
        var ck = try core.Checkpoint.openModel(a, io, dir);
        defer ck.close();
        _ = try ck.expect("model.norm.weight", .bf16, &.{1});
        if (with_stray) {
            try std.testing.expectError(error.UnusedHy4Tensors, loader.finishCuda(&ck, model));
        } else {
            try loader.finishCuda(&ck, model);
        }
    }
}

test "a direct Engram table loads, while a stray hy4 tensor refuses at the checkpoint's last read site" {
    const fixture = @import("core").checkpoint_fixture;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data: [4]u16 = @splat(0x3f80);
    const table_name = "model.layers.0.engram_layer.multi_head_embedding.embedding.weight";
    const table_extra = table_name ++ ".extra";
    const entries = [_]fixture.Entry{
        .{ .name = "model.norm.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = table_name, .dtype = "BF16", .shape = &.{ 1, 4 }, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = table_extra, .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = "model.stray.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
    };
    try fixture.write(a, io, tmp.dir, "model.safetensors", &entries);
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    _ = try ck.expect("model.norm.weight", .bf16, &.{4});
    // Exact ownership: the table's own name is taken, and a name that merely shares its prefix is not.
    _ = try ck.stored(table_name);
    try std.testing.expectError(error.UnusedHy4Tensors, @import("loader.zig").refuseLeftovers(&ck, error.UnusedHy4Tensors));
    _ = try ck.expect("model.stray.weight", .bf16, &.{4});
    try std.testing.expectError(error.UnusedHy4Tensors, @import("loader.zig").refuseLeftovers(&ck, error.UnusedHy4Tensors));
    _ = try ck.expect(table_extra, .bf16, &.{4});
    try @import("loader.zig").refuseLeftovers(&ck, error.UnusedHy4Tensors);
}

const exl3_auxiliary_data = [2]u8{ 0, 0 };
const exl3_suffixes = [_][]const u8{ "trellis", "suh", "svh", "mul1" };

fn addEntry(ar: std.mem.Allocator, list: *std.ArrayList(core.checkpoint_fixture.Entry), name: []const u8) !void {
    try list.append(ar, .{ .name = name, .dtype = "BF16", .shape = &.{1}, .bytes = &exl3_auxiliary_data });
}

/// A Full-EXL3 pack's auxiliary names for the tiny fixture: whole indexer weights, EXL3 tuples elsewhere.
fn exl3Auxiliary(ar: std.mem.Allocator, list: *std.ArrayList(core.checkpoint_fixture.Entry), model: config.Model) !void {
    inline for ([_][]const u8{
        "model.layers.0.self_attn.compressed_indexer.token_key_projection.weight",
        "model.layers.0.self_attn.compressed_indexer.head_weight_projection.weight",
        "model.layers.0.self_attn.compressed_indexer.key_value_projection.weight",
        "model.layers.0.self_attn.compressed_indexer.key_gate_projection.weight",
        "model.layers.0.self_attn.compressed_indexer.intra_group_ape",
        "model.layers.0.self_attn.compressed_indexer.key_norm.weight",
        "model.layers.0.self_attn.compressed_indexer.token_key_norm.weight",
        "model.dfly_layers.final_norm.weight",
        "model.dfly_layers.confidence_head.proj.weight",
        "model.dfly_layers.confidence_head.proj.bias",
        "model.dfly_layers.mtp_fusion.enorm.weight",
        "model.dfly_layers.mtp_fusion.hnorm.weight",
        "model.dfly_layers.mtp_fusion.gate",
        "model.dfly_layers.hidden_correction.embed_norm.weight",
        "model.dfly_layers.hidden_correction.hidden_norm.weight",
        "vit.embeddings.patch_embedding.weight",
        "vit.embeddings.patch_embedding.bias",
        "vit.embeddings.position_embedding.weight",
        "vit.perceive.image_newline",
        "vit.perceive.norm.weight",
        "vit.perceive.proj.0.weight",
        "vit.perceive.proj.0.bias",
        "vit.perceive.proj.2.weight",
        "vit.perceive.proj.2.bias",
    }) |name| try addEntry(ar, list, name);
    inline for ([_][]const u8{
        "model.layers.0.self_attn.compressed_indexer.query_projection",
        "model.dfly_layers.mtp_fusion.eh_proj",
        "model.dfly_layers.hidden_correction.gate_proj",
        "model.dfly_layers.hidden_correction.up_proj",
        "model.dfly_layers.hidden_correction.down_proj",
    }) |name| inline for (exl3_suffixes) |suffix|
        try addEntry(ar, list, try std.fmt.allocPrint(ar, "{s}.{s}", .{ name, suffix }));
    for (0..model.dfly_num_hidden_layers) |layer| {
        inline for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.post_proj_norm.weight", "self_attn.q_a_layernorm.weight", "self_attn.kv_a_layernorm.weight", "self_attn.learnable_sink_param" }) |name|
            try addEntry(ar, list, try std.fmt.allocPrint(ar, "model.dfly_layers.{d}.{s}", .{ layer, name }));
        inline for ([_][]const u8{ "self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.kv_b_proj", "self_attn.linear_gate", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" }) |name|
            inline for (exl3_suffixes) |suffix|
                try addEntry(ar, list, try std.fmt.allocPrint(ar, "model.dfly_layers.{d}.{s}.{s}", .{ layer, name, suffix }));
    }
    for (0..model.vision_config.num_hidden_layers) |layer| {
        inline for ([_][]const u8{ "input_layernorm", "post_attention_layernorm" }) |norm|
            inline for ([_][]const u8{ "weight", "bias" }) |suffix|
                try addEntry(ar, list, try std.fmt.allocPrint(ar, "vit.layers.{d}.{s}.{s}", .{ layer, norm, suffix }));
        inline for ([_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h" }) |name| {
            try addEntry(ar, list, try std.fmt.allocPrint(ar, "vit.layers.{d}.{s}.bias", .{ layer, name }));
            inline for (exl3_suffixes) |suffix|
                try addEntry(ar, list, try std.fmt.allocPrint(ar, "vit.layers.{d}.{s}.{s}", .{ layer, name, suffix }));
        }
    }
}

fn removeEntry(list: *std.ArrayList(core.checkpoint_fixture.Entry), name: []const u8) void {
    for (list.items, 0..) |entry, i| if (std.mem.eql(u8, entry.name, name)) {
        _ = list.orderedRemove(i);
        return;
    };
}

/// Write one fixture checkpoint, open it as the CUDA target does and run the loader's last check.
fn finishEntries(a: std.mem.Allocator, io: std.Io, entries: []const core.checkpoint_fixture.Entry, model: config.Model) !void {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try core.checkpoint_fixture.write(a, io, tmp.dir, "model.safetensors", entries);
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    try loader.finishCuda(&ck, model);
}

test "a Full-EXL3 auxiliary set passes the CUDA loader while a partial tuple or a stray fails" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const parsed = try config.parse(a, @embedFile("config_fixture.json"));
    defer parsed.deinit();
    var model = parsed.value;
    model.text_config.num_hidden_layers = 1;
    model.text_config.layer_types = &.{.deepseek_sparse_attention};
    model.text_config.mlp_layer_types = &.{.dense};
    model.text_config.engram_layer_ids = &.{};
    model.dfly_num_hidden_layers = 1;
    model.dfly_target_index_layer = &.{0};
    model.dfly_target_kv_layers = &.{0};
    model.vision_config.num_hidden_layers = 1;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var entries: std.ArrayList(core.checkpoint_fixture.Entry) = .empty;
    defer entries.deinit(ar);
    try exl3Auxiliary(ar, &entries, model);
    try finishEntries(a, io, entries.items, model);

    var partial: std.ArrayList(core.checkpoint_fixture.Entry) = .empty;
    defer partial.deinit(ar);
    try partial.appendSlice(ar, entries.items);
    removeEntry(&partial, "model.dfly_layers.mtp_fusion.eh_proj.svh");
    try std.testing.expectError(error.UnusedHy4Tensors, finishEntries(a, io, partial.items, model));

    var stray: std.ArrayList(core.checkpoint_fixture.Entry) = .empty;
    defer stray.deinit(ar);
    try stray.appendSlice(ar, entries.items);
    try stray.append(ar, .{ .name = "model.dfly_layers.stray.weight", .dtype = "BF16", .shape = &.{1}, .bytes = &exl3_auxiliary_data });
    try std.testing.expectError(error.UnusedHy4Tensors, finishEntries(a, io, stray.items, model));
}

test "a packed U32 affine weight without its scales and biases is refused" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const parsed = try config.parse(a, @embedFile("config_fixture.json"));
    defer parsed.deinit();
    var model = parsed.value;
    model.text_config.num_hidden_layers = 1;
    model.text_config.layer_types = &.{.deepseek_sparse_attention};
    model.text_config.mlp_layer_types = &.{.dense};
    model.text_config.engram_layer_ids = &.{};
    model.dfly_num_hidden_layers = 1;
    model.dfly_target_index_layer = &.{0};
    model.dfly_target_kv_layers = &.{0};
    model.vision_config.num_hidden_layers = 1;
    // A U32 weight is a packed affine table: owning it alone would leave the decoder without its scales.
    const entries = [_]core.checkpoint_fixture.Entry{
        .{ .name = "model.layers.0.self_attn.compressed_indexer.query_projection.weight", .dtype = "U32", .shape = &.{1}, .bytes = &auxiliary_wide_data },
    };
    try std.testing.expectError(error.UnusedHy4Tensors, finishEntries(a, io, &entries, model));
}

test "Metal upload releases the head and each block before reading the next shared-shard weights" {
    const plan = @import("metal_upload.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const names = [_][]const u8{
        "head",                                                              "block0",                                                            "block1",
        "model.layers.1.engram_layer.lookup_table",                          "model.layers.1.engram_layer.multi_head_embedding.embedding.weight", "model.layers.1.engram_layer.multi_head_embedding.embedding.scales",
        "model.layers.1.engram_layer.multi_head_embedding.embedding.biases",
    };
    const values = [_]u8{ 11, 22, 33, 44, 55, 66, 77 };
    const fixture = core.checkpoint_fixture;
    var entries: [names.len]fixture.Entry = undefined;
    for (&entries, names, 0..) |*entry, name, i| entry.* = .{ .name = name, .dtype = "U8", .shape = &.{1}, .bytes = values[i..][0..1] };
    try fixture.write(a, io, tmp.dir, "model.safetensors", &entries);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    const Fixture = struct {
        ck: *core.Checkpoint,
        released: usize = 0,
        const Copy = struct {
            byte: u8,
            pub fn deinit(_: *@This()) void {}
        };
        pub fn uploadHead(self: *@This()) !Copy {
            return self.copy(0);
        }
        pub fn uploadBlock(self: *@This(), i: u32) !Copy {
            return self.copy(i + 1);
        }
        fn copy(self: *@This(), i: usize) !Copy {
            try std.testing.expectEqual(i, self.released);
            return .{ .byte = (try self.ck.get(names[i])).bytes[0] };
        }
        pub fn releaseExcept(self: *@This(), keep: []const []const u8) void {
            std.testing.expectEqual(@as(usize, 4), keep.len) catch @panic("missing Engram dependency");
            for (keep, names[3..]) |bytes, name| {
                const stored = self.ck.get(name) catch @panic("missing Engram tensor");
                std.testing.expectEqual(stored.bytes.ptr, bytes.ptr) catch @panic("wrong retained range");
            }
            self.ck.releaseExcept(keep);
            self.released += 1;
        }
    };
    const keep = try plan.retained(a, &ck, &.{2}, true, false);
    defer a.free(keep);
    const bf16_keep = try plan.retained(a, &ck, &.{2}, true, true);
    defer a.free(bf16_keep);
    try std.testing.expectEqual(@as(usize, 2), bf16_keep.len);
    try std.testing.expectEqual(keep[0].ptr, bf16_keep[0].ptr);
    try std.testing.expectEqual(keep[1].ptr, bf16_keep[1].ptr);
    const copied_tables = try plan.retained(a, &ck, &.{2}, false, false);
    defer a.free(copied_tables);
    try std.testing.expectEqual(@as(usize, 1), copied_tables.len);
    try std.testing.expectEqual(keep[0].ptr, copied_tables[0].ptr);
    var recording: Fixture = .{ .ck = &ck };
    var head: Fixture.Copy = undefined;
    var blocks: [2]Fixture.Copy = undefined;
    try plan.run(&recording, keep, &recording, &head, blocks[0..]);
    try std.testing.expectEqual(@as(usize, 3), recording.released);
    try std.testing.expectEqualSlices(u8, values[0..3], &.{ head.byte, blocks[0].byte, blocks[1].byte });
    for (keep, values[3..]) |bytes, expected| try std.testing.expectEqual(expected, bytes[0]);
}
