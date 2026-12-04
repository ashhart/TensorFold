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
    var list: std.ArrayList(Spec) = .empty;
    for (0..2) |i| {
        const stem = try std.fmt.allocPrint(a, "language_model.model.layers.{d}", .{i});
        try hc8(&list, a, try std.fmt.allocPrint(a, "{s}.attn_hyper_connection", .{stem}), 1_000_000 + @as(u32, @intCast(i)) * 500_000, true);
        try hc8(&list, a, try std.fmt.allocPrint(a, "{s}.mlp_hyper_connection", .{stem}), 1_300_000 + @as(u32, @intCast(i)) * 500_000, true);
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
