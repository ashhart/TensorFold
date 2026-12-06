//! Text-only checkpoints without MTP weights build two packs even when config lists an MTP layer.
const std = @import("std");
const Io = std.Io;
const pack = @import("pack.zig");
const st = @import("../../core/safetensors.zig");

const gpa = std.testing.allocator;
const io = std.testing.io;
const Spec = struct { name: []const u8, dtype: []const u8, shape: []const u64, bytes: []const u8 };

const bf16_one: u16 = 0x3F80;
const bf16_half: u16 = 0x3F00;

fn q8(list: *std.ArrayList(Spec), a: std.mem.Allocator, name: []const u8, rows: usize, base: u32) !void {
    const words = try a.alloc(u32, rows * 16);
    for (words, 0..) |*w, i| w.* = base + @as(u32, @intCast(i));
    const s = try a.alloc(u16, rows);
    @memset(s, bf16_one);
    const b = try a.alloc(u16, rows);
    @memset(b, 0);
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{name}), .dtype = "U32", .shape = try a.dupe(u64, &.{ rows, 16 }), .bytes = std.mem.sliceAsBytes(words) });
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.scales", .{name}), .dtype = "BF16", .shape = try a.dupe(u64, &.{ rows, 1 }), .bytes = std.mem.sliceAsBytes(s) });
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.biases", .{name}), .dtype = "BF16", .shape = try a.dupe(u64, &.{ rows, 1 }), .bytes = std.mem.sliceAsBytes(b) });
}

fn hc8(list: *std.ArrayList(Spec), a: std.mem.Allocator, stem: []const u8, base: u32, inject: bool) !void {
    try q8(list, a, try std.fmt.allocPrint(a, "{s}.input_mix_weight_down", .{stem}), 64, base);
    if (inject) try q8(list, a, try std.fmt.allocPrint(a, "{s}.block_inject_weight", .{stem}), 64, base + 100_000);
    const norm = try a.alloc(u16, 64);
    @memset(norm, bf16_one);
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hc_norm.weight", .{stem}), .dtype = "BF16", .shape = &.{64}, .bytes = std.mem.sliceAsBytes(norm) });
    try q8(list, a, try std.fmt.allocPrint(a, "{s}.input_mix_weight_up", .{stem}), 64, base + 200_000);
}

const config_json =
    \\{
    \\  "model_type": "qwen4_moe",
    \\  "hidden_size": 64,
    \\  "num_attention_heads": 2,
    \\  "head_dim": 8,
    \\  "vocab_size": 128,
    \\  "num_hidden_layers": 2,
    \\  "rms_norm_eps": 1e-6,
    \\  "num_key_value_heads": 1,
    \\  "linear_num_key_heads": 1,
    \\  "linear_key_head_dim": 8,
    \\  "linear_num_value_heads": 1,
    \\  "linear_value_head_dim": 64,
    \\  "linear_conv_kernel_dim": 4,
    \\  "num_experts": 4,
    \\  "num_experts_per_tok": 1,
    \\  "moe_intermediate_size": 16,
    \\  "shared_expert_intermediate_size": 16,
    \\  "hc_count": 1,
    \\  "hc_lowrank": 64,
    \\  "indexer_n_heads": 2,
    \\  "indexer_head_dim": 16,
    \\  "ngram_size": 3,
    \\  "heads_per_ngram": 1,
    \\  "split_ngram_parts": 16,
    \\  "ple_embed_dim": 8,
    \\  "ple_layer_ids": [2],
    \\  "layer_types": ["linear_attention", "full_attention"],
    \\  "quantization": {"bits": 8, "group_size": 64, "quant_method": "mlx"},
    \\  "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]}
    \\}
;

fn writeTextOnlyCheckpoint(tmp: std.testing.TmpDir, a: std.mem.Allocator) !void {
    return writeTextOnlyCheckpointWith(tmp, a, true);
}

fn writeTextOnlyCheckpointWith(tmp: std.testing.TmpDir, a: std.mem.Allocator, inject: bool) !void {
    var list: std.ArrayList(Spec) = .empty;
    for (0..2) |i| {
        const stem = try std.fmt.allocPrint(a, "language_model.model.layers.{d}", .{i});
        try hc8(&list, a, try std.fmt.allocPrint(a, "{s}.attn_hyper_connection", .{stem}), 1_000_000 + @as(u32, @intCast(i)) * 500_000, inject);
        try hc8(&list, a, try std.fmt.allocPrint(a, "{s}.mlp_hyper_connection", .{stem}), 1_300_000 + @as(u32, @intCast(i)) * 500_000, inject);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.mlp.gate", .{stem}), 4, 2_000_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert_gate", .{stem}), 1, 2_100_000);
    }
    {
        const stem = "language_model.model.layers.0.linear_attn";
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.in_proj_qkv", .{stem}), 24, 3_000_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.in_proj_z", .{stem}), 4, 3_100_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.in_proj_b", .{stem}), 2, 3_200_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.in_proj_a", .{stem}), 2, 3_300_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.out_proj", .{stem}), 64, 3_400_000);
        const conv = try a.alloc(u16, 64 * 4);
        @memset(conv, bf16_half);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.conv1d.weight", .{stem}), .dtype = "BF16", .shape = &.{ 64, 4, 1 }, .bytes = std.mem.sliceAsBytes(conv) });
        const alog = try a.alloc(u32, 8);
        @memset(alog, @bitCast(@as(f32, 2.0)));
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.A_log", .{stem}), .dtype = "F32", .shape = &.{8}, .bytes = std.mem.sliceAsBytes(alog) });
        const dt = try a.alloc(u32, 8);
        @memset(dt, @bitCast(@as(f32, 1.5)));
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.dt_bias", .{stem}), .dtype = "F32", .shape = &.{8}, .bytes = std.mem.sliceAsBytes(dt) });
        const norm = try a.alloc(u16, 64);
        @memset(norm, bf16_one);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.norm.weight", .{stem}), .dtype = "BF16", .shape = &.{64}, .bytes = std.mem.sliceAsBytes(norm) });
    }
    {
        const stem = "language_model.model.layers.1";
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.q_proj", .{stem}), 64, 4_000_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.k_proj", .{stem}), 8, 4_100_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.v_proj", .{stem}), 8, 4_200_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.indexer.index_qk_proj", .{stem}), 48, 4_300_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.o_proj", .{stem}), 64, 4_400_000);
        for ([_][]const u8{ "q_norm", "k_norm" }) |n| {
            const norm = try a.alloc(u16, 8);
            @memset(norm, bf16_one);
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.{s}.weight", .{ stem, n }), .dtype = "BF16", .shape = &.{8}, .bytes = std.mem.sliceAsBytes(norm) });
        }
        for ([_][]const u8{ "q_layernorm", "k_layernorm" }) |n| {
            const norm = try a.alloc(u16, 16);
            @memset(norm, bf16_one);
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.indexer.{s}.weight", .{ stem, n }), .dtype = "BF16", .shape = &.{16}, .bytes = std.mem.sliceAsBytes(norm) });
        }
        const ple = "language_model.model.layers.1.ple";
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.key_proj", .{ple}), 64, 5_000_000);
        try q8(&list, a, try std.fmt.allocPrint(a, "{s}.value_proj", .{ple}), 64, 5_100_000);
        for ([_][]const u8{ "norm_key", "norm_query", "norm_conv" }) |n| {
            const norm = try a.alloc(u16, 64);
            @memset(norm, bf16_one);
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.{s}.weight", .{ ple, n }), .dtype = "BF16", .shape = &.{64}, .bytes = std.mem.sliceAsBytes(norm) });
        }
        const pconv = try a.alloc(u16, 64 * 4);
        @memset(pconv, bf16_half);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.conv1d.weight", .{ple}), .dtype = "BF16", .shape = &.{ 64, 4, 1 }, .bytes = std.mem.sliceAsBytes(pconv) });
        for (0..16) |s| {
            const emb = try a.alloc(u16, (s + 1) * 4);
            @memset(emb, bf16_half);
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple, s }), .dtype = "BF16", .shape = try a.dupe(u64, &.{ s + 1, 4 }), .bytes = std.mem.sliceAsBytes(emb) });
        }
    }
    try hc8(&list, a, "language_model.model.hyper_connection_mixer", 6_000_000, false);
    try q8(&list, a, "language_model.lm_head", 128, 7_000_000);
    try q8(&list, a, "language_model.model.embed_tokens", 128, 7_500_000);

    var header: std.Io.Writer.Allocating = .init(a);
    try header.writer.writeAll("{");
    var at: u64 = 0;
    var index: std.Io.Writer.Allocating = .init(a);
    try index.writer.writeAll("{\"weight_map\":{");
    for (list.items, 0..) |s, i| {
        try header.writer.print("{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (i == 0) "" else ",", s.name, s.dtype });
        for (s.shape, 0..) |d, j| try header.writer.print("{s}{d}", .{ if (j == 0) "" else ",", d });
        try header.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + s.bytes.len });
        at += s.bytes.len;
        try index.writer.print("{s}\"{s}\":\"model-00001-of-00001.safetensors\"", .{ if (i == 0) "" else ",", s.name });
    }
    try header.writer.writeAll("}");
    try index.writer.writeAll("}}");
    const head = header.written();
    var shard = try a.alloc(u8, 8 + head.len + @as(usize, @intCast(at)));
    std.mem.writeInt(u64, shard[0..8], head.len, .little);
    @memcpy(shard[8 .. 8 + head.len], head);
    var pos: usize = 8 + head.len;
    for (list.items) |s| {
        @memcpy(shard[pos .. pos + s.bytes.len], s.bytes);
        pos += s.bytes.len;
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = shard });
}

test "text-only 8b/g64 checkpoint without MTP weights builds two packs and skips MTP tensors" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTextOnlyCheckpoint(tmp, a);
    try tmp.dir.writeFile(io, .{ .sub_path = "vocab.txt", .data = "0\n1\n2\n" });
    try tmp.dir.createDirPath(io, "out");
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    const out_dir = try std.fs.path.join(a, &.{ base, "out" });
    const vocab = try std.fs.path.join(a, &.{ base, "vocab.txt" });
    const report = try pack.build(a, io, base, out_dir, vocab);
    try std.testing.expectEqual(@as(usize, 0), report.mtp_mlx_tensors);
    try std.testing.expectEqual(@as(usize, 0), report.draft_ids);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, "out/pack_mtp_mlx.safetensors", .{}));
    var dec = try st.File.open(a, io, try std.fs.path.join(a, &.{ out_dir, "pack.safetensors" }));
    defer dec.close(io);
    try std.testing.expect(dec.names.get("L0.moe.router") != null);
    try std.testing.expect(dec.names.get("mtp.draft_ids") == null);
    try std.testing.expect(dec.names.get("mtp.ahc.scale") == null);
    var mlx = try st.File.open(a, io, try std.fs.path.join(a, &.{ out_dir, "pack_mlx.safetensors" }));
    defer mlx.close(io);
    try std.testing.expect(mlx.names.get("L0.gdn.in.parts") != null);
}

fn q4(list: *std.ArrayList(Spec), a: std.mem.Allocator, name: []const u8, rows: usize, cols: usize, base: u32) !void {
    const kw = cols / 8;
    const kg = cols / 64;
    const words = try a.alloc(u32, rows * kw);
    for (words, 0..) |*w, i| w.* = base + @as(u32, @intCast(i));
    const s = try a.alloc(u16, rows * kg);
    for (s, 0..) |*word, i| word.* = 0x3c00 + @as(u16, @intCast(i));
    const b = try a.alloc(u16, rows * kg);
    for (b, 0..) |*word, i| word.* = 0x3400 + @as(u16, @intCast(i));
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{name}), .dtype = "U32", .shape = try a.dupe(u64, &.{ rows, kw }), .bytes = std.mem.sliceAsBytes(words) });
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.scales", .{name}), .dtype = "BF16", .shape = try a.dupe(u64, &.{ rows, kg }), .bytes = std.mem.sliceAsBytes(s) });
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.biases", .{name}), .dtype = "BF16", .shape = try a.dupe(u64, &.{ rows, kg }), .bytes = std.mem.sliceAsBytes(b) });
}

fn hc4Fused(list: *std.ArrayList(Spec), a: std.mem.Allocator, stem: []const u8, down_rows: usize, base: u32) !void {
    try q4(list, a, try std.fmt.allocPrint(a, "{s}.input_mix_weight_down", .{stem}), down_rows, 256, base);
    const norm = try a.alloc(u16, 256);
    @memset(norm, bf16_one);
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hc_norm.weight", .{stem}), .dtype = "BF16", .shape = &.{256}, .bytes = std.mem.sliceAsBytes(norm) });
    try q4(list, a, try std.fmt.allocPrint(a, "{s}.input_mix_weight_up", .{stem}), 256, 64, base + 200_000);
}

const top_level_4bit_config =
    \\{
    \\  "model_type": "qwen4_moe",
    \\  "hidden_size": 64,
    \\  "num_attention_heads": 2,
    \\  "head_dim": 8,
    \\  "vocab_size": 128,
    \\  "num_hidden_layers": 2,
    \\  "rms_norm_eps": 1e-6,
    \\  "num_key_value_heads": 1,
    \\  "linear_num_key_heads": 1,
    \\  "linear_key_head_dim": 8,
    \\  "linear_num_value_heads": 1,
    \\  "linear_value_head_dim": 64,
    \\  "linear_conv_kernel_dim": 4,
    \\  "num_experts": 4,
    \\  "num_experts_per_tok": 1,
    \\  "moe_intermediate_size": 64,
    \\  "shared_expert_intermediate_size": 64,
    \\  "hc_count": 4,
    \\  "hc_lowrank": 64,
    \\  "indexer_n_heads": 2,
    \\  "indexer_head_dim": 16,
    \\  "ngram_size": 3,
    \\  "heads_per_ngram": 8,
    \\  "ngram_vocab_size_base": 10,
    \\  "split_ngram_parts": 128,
    \\  "ple_embed_dim": 1024,
    \\  "ple_layer_ids": [2],
    \\  "layer_types": ["linear_attention", "full_attention"],
    \\  "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    \\  "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]}
    \\}
;

pub fn writeTopLevel4Bit(tmp: std.testing.TmpDir, a: std.mem.Allocator, fused_down_rows: usize, bad_prime_head: ?usize) !void {
    const primes = [16]usize{ 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71 };
    var list: std.ArrayList(Spec) = .empty;
    for (0..2) |i| {
        const stem = try std.fmt.allocPrint(a, "model.layers.{d}", .{i});
        try hc4Fused(&list, a, try std.fmt.allocPrint(a, "{s}.attn_hyper_connection", .{stem}), fused_down_rows, 1_000_000 + @as(u32, @intCast(i)) * 500_000);
        try hc4Fused(&list, a, try std.fmt.allocPrint(a, "{s}.mlp_hyper_connection", .{stem}), fused_down_rows, 1_300_000 + @as(u32, @intCast(i)) * 500_000);
        const gate = try a.alloc(u16, 4 * 64);
        @memset(gate, bf16_half);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.gate.weight", .{stem}), .dtype = "BF16", .shape = &.{ 4, 64 }, .bytes = std.mem.sliceAsBytes(gate) });
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert_gate", .{stem}), 1, 64, 2_100_000);
    }
    {
        const stem = "model.layers.0.linear_attn";
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.in_proj_qkv", .{stem}), 24, 64, 3_000_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.in_proj_z", .{stem}), 4, 64, 3_100_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.in_proj_b", .{stem}), 2, 64, 3_200_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.in_proj_a", .{stem}), 2, 64, 3_300_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.out_proj", .{stem}), 64, 64, 3_400_000);
        const conv = try a.alloc(u16, 64 * 4);
        @memset(conv, bf16_half);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.conv1d.weight", .{stem}), .dtype = "BF16", .shape = &.{ 64, 4, 1 }, .bytes = std.mem.sliceAsBytes(conv) });
        const alog = try a.alloc(u16, 8);
        @memset(alog, bf16_one);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.A_log", .{stem}), .dtype = "BF16", .shape = &.{8}, .bytes = std.mem.sliceAsBytes(alog) });
        const dt = try a.alloc(u16, 8);
        @memset(dt, bf16_half);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.dt_bias", .{stem}), .dtype = "BF16", .shape = &.{8}, .bytes = std.mem.sliceAsBytes(dt) });
        const norm = try a.alloc(u16, 64);
        @memset(norm, bf16_one);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.norm.weight", .{stem}), .dtype = "BF16", .shape = &.{64}, .bytes = std.mem.sliceAsBytes(norm) });
    }
    {
        const stem = "model.layers.1";
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.q_proj", .{stem}), 64, 64, 4_000_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.k_proj", .{stem}), 8, 64, 4_100_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.v_proj", .{stem}), 8, 64, 4_200_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.indexer.index_qk_proj", .{stem}), 48, 64, 4_300_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.self_attn.o_proj", .{stem}), 64, 64, 4_400_000);
        for ([_][]const u8{ "q_norm", "k_norm" }) |n| {
            const norm = try a.alloc(u16, 8);
            @memset(norm, bf16_one);
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.{s}.weight", .{ stem, n }), .dtype = "BF16", .shape = &.{8}, .bytes = std.mem.sliceAsBytes(norm) });
        }
        for ([_][]const u8{ "q_layernorm", "k_layernorm" }) |n| {
            const norm = try a.alloc(u16, 16);
            @memset(norm, bf16_one);
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.indexer.{s}.weight", .{ stem, n }), .dtype = "BF16", .shape = &.{16}, .bytes = std.mem.sliceAsBytes(norm) });
        }
        const ple = "model.layers.1.ple";
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.key_proj", .{ple}), 256, 64, 5_000_000);
        try q4(&list, a, try std.fmt.allocPrint(a, "{s}.value_proj", .{ple}), 64, 64, 5_100_000);
        for ([_][]const u8{ "norm_key", "norm_query", "norm_conv" }) |n| {
            const norm = try a.alloc(u16, 256);
            @memset(norm, bf16_one);
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.{s}.weight", .{ ple, n }), .dtype = "BF16", .shape = &.{256}, .bytes = std.mem.sliceAsBytes(norm) });
        }
        const pconv = try a.alloc(u16, 256 * 4);
        @memset(pconv, bf16_half);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.conv1d.weight", .{ple}), .dtype = "BF16", .shape = &.{ 256, 4, 1 }, .bytes = std.mem.sliceAsBytes(pconv) });
        for (primes, 0..) |rows_h, h| {
            const rows = if (bad_prime_head != null and bad_prime_head.? == h) rows_h + 1 else rows_h;
            try q4(&list, a, try std.fmt.allocPrint(a, "{s}.ple_embedding.ngram_embedding.{d}", .{ ple, h }), rows, 64, 5_500_000 + @as(u32, @intCast(h)) * 1000);
        }
    }
    try hc4Fused(&list, a, "model.hyper_connection_mixer", 64, 6_000_000);
    try q4(&list, a, "lm_head", 128, 64, 7_000_000);
    try q4(&list, a, "model.embed_tokens", 128, 64, 7_500_000);
    // Vision tensors under model.vision_tower.* (including rank-5) must be ignored during text pack construction.
    const vbytes = try a.alloc(u16, 2 * 2 * 2 * 2 * 2);
    @memset(vbytes, bf16_half);
    try list.append(a, .{ .name = "model.vision_tower.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 2, 2, 2, 2, 2 }, .bytes = std.mem.sliceAsBytes(vbytes) });

    var header: std.Io.Writer.Allocating = .init(a);
    try header.writer.writeAll("{");
    var at: u64 = 0;
    var index: std.Io.Writer.Allocating = .init(a);
    try index.writer.writeAll("{\"weight_map\":{");
    for (list.items, 0..) |s, i| {
        try header.writer.print("{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (i == 0) "" else ",", s.name, s.dtype });
        for (s.shape, 0..) |d, j| try header.writer.print("{s}{d}", .{ if (j == 0) "" else ",", d });
        try header.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + s.bytes.len });
        at += s.bytes.len;
        try index.writer.print("{s}\"{s}\":\"model-00001-of-00001.safetensors\"", .{ if (i == 0) "" else ",", s.name });
    }
    try header.writer.writeAll("}");
    try index.writer.writeAll("}}");
    const head = header.written();
    var shard = try a.alloc(u8, 8 + head.len + @as(usize, @intCast(at)));
    std.mem.writeInt(u64, shard[0..8], head.len, .little);
    @memcpy(shard[8 .. 8 + head.len], head);
    var pos: usize = 8 + head.len;
    for (list.items) |s| {
        @memcpy(shard[pos .. pos + s.bytes.len], s.bytes);
        pos += s.bytes.len;
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = top_level_4bit_config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = shard });
}

test "top-level 4-bit g64 checkpoint with fused HC and 16 per-head PLE tables builds packs and refuses bad shapes" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTopLevel4Bit(tmp, a, 68, null);
        try tmp.dir.createDirPath(io, "out");
        const base = try tmp.dir.realPathFileAlloc(io, ".", a);
        const out_dir = try std.fs.path.join(a, &.{ base, "out" });
        const report = try pack.build(a, io, base, out_dir, null);
        try std.testing.expectEqual(@as(usize, 0), report.mtp_mlx_tensors);
        try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, "out/pack_mtp_mlx.safetensors", .{}));
        var dec = try st.File.open(a, io, try std.fs.path.join(a, &.{ out_dir, "pack.safetensors" }));
        defer dec.close(io);
        const ahc_down = dec.get("L0.ahc.down.w").?;
        try std.testing.expectEqual(@as(usize, 68), ahc_down.dim(0));
        for (0..2) |layer| {
            for ([_][]const u8{ "ahc", "mhc" }, [_]u32{ 1_000_000, 1_300_000 }) |hc, seed| {
                var want_w: [68 * 32]u32 = undefined;
                for (&want_w, 0..) |*word, i| word.* = seed + @as(u32, @intCast(layer)) * 500_000 + @as(u32, @intCast(i));
                var want_s: [68 * 4]u16 = undefined;
                var want_b: [68 * 4]u16 = undefined;
                for (&want_s, &want_b, 0..) |*s, *b, i| {
                    s.* = 0x3c00 + @as(u16, @intCast(i));
                    b.* = 0x3400 + @as(u16, @intCast(i));
                }
                // Full slices include low-rank rows 0..64 and inject rows 64..68, with no gap or reordering.
                inline for (.{ .{ "w", std.mem.sliceAsBytes(&want_w) }, .{ "s", std.mem.sliceAsBytes(&want_s) }, .{ "b", std.mem.sliceAsBytes(&want_b) } }) |part| {
                    const name = try std.fmt.allocPrint(a, "L{d}.{s}.down.{s}", .{ layer, hc, part[0] });
                    try std.testing.expectEqualSlices(u8, part[1], dec.get(name).?.bytes);
                }
            }
        }
        const widths_bytes = dec.get("L0.ahc.widths").?.bytes;
        const want_w = [4]u32{ 4, 64, 4, 64 };
        for (want_w, 0..) |want, i| try std.testing.expectEqual(want, std.mem.readInt(u32, widths_bytes[i * 4 ..][0..4], .little));
        const starts_bytes = dec.get("ple.starts").?.bytes;
        const want_s = [8]u32{ 0, 24, 60, 112, 180, 264, 364, 484 };
        for (want_s, 0..) |want, i| try std.testing.expectEqual(want, std.mem.readInt(u32, starts_bytes[i * 4 ..][0..4], .little));
    }
    // Wrong fused HC down row count (missing the hc_count inject rows) is refused.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTopLevel4Bit(tmp, a, 64, null);
        try tmp.dir.createDirPath(io, "out");
        const base = try tmp.dir.realPathFileAlloc(io, ".", a);
        const out_dir = try std.fs.path.join(a, &.{ base, "out" });
        try std.testing.expectError(error.UnexpectedTensor, pack.build(a, io, base, out_dir, null));
    }
    // Mismatched per-head prime table size is refused.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTopLevel4Bit(tmp, a, 68, 5);
        try tmp.dir.createDirPath(io, "out");
        const base = try tmp.dir.realPathFileAlloc(io, ".", a);
        const out_dir = try std.fs.path.join(a, &.{ base, "out" });
        try std.testing.expectError(error.UnexpectedTensor, pack.build(a, io, base, out_dir, null));
    }
    // language_model.* checkpoints still require block_inject_weight even if input_mix_weight_down is fused.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTextOnlyCheckpointWith(tmp, a, false);
        try tmp.dir.createDirPath(io, "out");
        const base = try tmp.dir.realPathFileAlloc(io, ".", a);
        const out_dir = try std.fs.path.join(a, &.{ base, "out" });
        try std.testing.expectError(error.MissingTensor, pack.build(a, io, base, out_dir, null));
    }
}
