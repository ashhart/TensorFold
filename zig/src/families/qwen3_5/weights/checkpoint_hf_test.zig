//! Host tests of an HF BF16 checkpoint on small synthetic shards: names, dtypes, the conv layout, norms and files.

const std = @import("std");
const checkpoint = @import("checkpoint.zig");
const table = @import("table.zig");
const projection = @import("projection.zig");
const host = @import("host.zig");
const modelopt = @import("modelopt.zig");
const qcfg = @import("config.zig");
const convert = @import("core").quant.convert;

const io = std.testing.io;
const gpa = std.testing.allocator;

const M = "model.language_model.";

const config =
    \\{"model_type": "qwen3_5", "tie_word_embeddings": false,
    \\ "text_config": {"hidden_size": 64, "intermediate_size": 32, "num_hidden_layers": 2,
    \\  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "linear_num_key_heads": 1,
    \\  "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 16,
    \\  "linear_conv_kernel_dim": 4, "vocab_size": 16, "full_attention_interval": 2, "mtp_num_hidden_layers": 0,
    \\  "layer_types": ["linear_attention", "full_attention"], "eos_token_id": 1}}
;

/// One synthetic safetensors file: tensors with name-seeded finite BF16 (or F32) values.
const File = struct {
    arena: std.heap.ArenaAllocator,
    names: std.ArrayList([]const u8) = .empty,
    header: std.ArrayList(u8) = .empty,
    data: std.ArrayList(u8) = .empty,
    /// Plant E4M3's 0x7f NaN as the first code of every FP8 tensor written after this is set.
    fp8_nan: bool = false,

    fn init() File {
        return .{ .arena = .init(gpa) };
    }

    fn deinit(f: *File) void {
        f.arena.deinit();
    }

    fn put(f: *File, name: []const u8, dtype: []const u8, shape: []const usize) !void {
        const a = f.arena.allocator();
        var n: usize = 1;
        for (shape) |d| n *= d;
        var seed: u16 = 0;
        for (name) |c| seed +%= c;
        const start = f.data.items.len;
        for (0..n) |i| {
            // values in [0.25, 0.5): small, finite and different per tensor and element
            const v: f32 = 0.25 + @as(f32, @floatFromInt((seed +% @as(u16, @truncate(i * 7))) % 64)) / 256.0;
            if (std.mem.eql(u8, dtype, "F32")) {
                try f.data.appendSlice(a, &std.mem.toBytes(v));
            } else if (std.mem.eql(u8, dtype, "U8")) {
                try f.data.append(a, @truncate(seed +% @as(u16, @truncate(i))));
            } else if (std.mem.eql(u8, dtype, "F8_E4M3")) {
                // codes below 0x7f are finite E4M3: only 0x7f and 0xff are nan, so the planted one is the only refusal
                const code: u8 = @intCast((seed +% @as(u16, @truncate(i))) % 0x7f);
                try f.data.append(a, if (f.fp8_nan and i == 0) 0x7f else code);
            } else try f.data.appendSlice(a, &std.mem.toBytes(convert.bf16(v)));
        }
        try f.header.print(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (f.names.items.len > 0) "," else "", name, dtype });
        for (shape, 0..) |d, j| try f.header.print(a, "{s}{d}", .{ if (j > 0) "," else "", d });
        try f.header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ start, f.data.items.len });
        try f.names.append(a, try a.dupe(u8, name));
    }

    fn write(f: *File, dir: std.Io.Dir, path: []const u8) !void {
        const a = f.arena.allocator();
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u64, f.header.items.len + 2)));
        try out.append(a, '{');
        try out.appendSlice(a, f.header.items);
        try out.append(a, '}');
        try out.appendSlice(a, f.data.items);
        try dir.writeFile(io, .{ .sub_path = path, .data = out.items });
    }
};

/// What to plant: an F32 text tensor, a conv in another layout, a vision-only shard entry, or ModelOpt's format.
const Plant = struct {
    f32_tensor: ?[]const u8 = null,
    conv: []const usize = &.{ 96, 1, 4 },
    vision_shard: bool = false,
    modelopt: bool = false,
};

/// `config` with ModelOpt's NVFP4 block after the opening brace: the same geometry, declaring its format.
fn modeloptConfig(buf: []u8) ![]const u8 {
    const block = "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\", " ++
        "\"config_groups\": {\"group_0\": {\"weights\": {\"num_bits\": 4, \"group_size\": 16, \"type\": \"float\"}}}}, ";
    return std.fmt.bufPrint(buf, "{{{s}{s}", .{ block, config[1..] });
}

/// Two shards and their index, a vision tensor among them, and a joint head file the index does not name.
fn write(dir: std.Io.Dir, plant: Plant) !void {
    var one = File.init();
    defer one.deinit();
    var two = File.init();
    defer two.deinit();
    const dt = struct {
        fn of(p: Plant, name: []const u8) []const u8 {
            return if (p.f32_tensor) |n| (if (std.mem.eql(u8, n, name)) "F32" else "BF16") else "BF16";
        }
    }.of;
    const first = [_]struct { []const u8, []const usize }{
        .{ M ++ "embed_tokens.weight", &.{ 16, 64 } },
        .{ M ++ "norm.weight", &.{64} },
        .{ M ++ "layers.0.input_layernorm.weight", &.{64} },
        .{ M ++ "layers.0.post_attention_layernorm.weight", &.{64} },
        .{ M ++ "layers.0.linear_attn.in_proj_qkv.weight", &.{ 96, 64 } },
        .{ M ++ "layers.0.linear_attn.in_proj_z.weight", &.{ 32, 64 } },
        .{ M ++ "layers.0.linear_attn.in_proj_a.weight", &.{ 2, 64 } },
        .{ M ++ "layers.0.linear_attn.in_proj_b.weight", &.{ 2, 64 } },
        .{ M ++ "layers.0.linear_attn.conv1d.weight", plant.conv },
        .{ M ++ "layers.0.linear_attn.A_log", &.{2} },
        .{ M ++ "layers.0.linear_attn.dt_bias", &.{2} },
        .{ M ++ "layers.0.linear_attn.norm.weight", &.{16} },
        .{ M ++ "layers.0.linear_attn.out_proj.weight", &.{ 64, 32 } },
        .{ "model.visual.patch_embed.proj.weight", &.{ 8, 8 } },
    };
    for (first) |t| try one.put(t[0], dt(plant, t[0]), t[1]);
    const second = [_]struct { []const u8, []const usize }{
        .{ M ++ "layers.0.mlp.gate_proj.weight", &.{ 32, 64 } },
        .{ M ++ "layers.0.mlp.up_proj.weight", &.{ 32, 64 } },
        .{ M ++ "layers.0.mlp.down_proj.weight", &.{ 64, 32 } },
        .{ M ++ "layers.1.input_layernorm.weight", &.{64} },
        .{ M ++ "layers.1.post_attention_layernorm.weight", &.{64} },
        .{ M ++ "layers.1.self_attn.q_proj.weight", &.{ 128, 64 } },
        .{ M ++ "layers.1.self_attn.k_proj.weight", &.{ 32, 64 } },
        .{ M ++ "layers.1.self_attn.v_proj.weight", &.{ 32, 64 } },
        .{ M ++ "layers.1.self_attn.o_proj.weight", &.{ 64, 64 } },
        .{ M ++ "layers.1.self_attn.q_norm.weight", &.{32} },
        .{ M ++ "layers.1.self_attn.k_norm.weight", &.{32} },
        .{ M ++ "layers.1.mlp.gate_proj.weight", &.{ 32, 64 } },
        .{ M ++ "layers.1.mlp.up_proj.weight", &.{ 32, 64 } },
        .{ M ++ "layers.1.mlp.down_proj.weight", &.{ 64, 32 } },
        .{ "lm_head.weight", &.{ 16, 64 } },
    };
    for (second) |t| try two.put(t[0], dt(plant, t[0]), t[1]);
    try one.write(dir, "model-00001-of-00002.safetensors");
    try two.write(dir, "model-00002-of-00002.safetensors");
    var head = File.init();
    defer head.deinit();
    try head.put("joint.w", "BF16", &.{ 4, 4 });
    try head.write(dir, "joint_head.safetensors");
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(gpa);
    try index.appendSlice(gpa, "{\"metadata\": {}, \"weight_map\": {");
    for (one.names.items, 0..) |n, i| try index.print(gpa, "{s}\"{s}\": \"model-00001-of-00002.safetensors\"", .{ if (i > 0) "," else "", n });
    for (two.names.items) |n| try index.print(gpa, ",\"{s}\": \"model-00002-of-00002.safetensors\"", .{n});
    // a shard the index names for vision tensors only, absent from the disk
    if (plant.vision_shard) try index.appendSlice(gpa, ",\"model.visual.blocks.0.attn.qkv.weight\": \"model-vision.safetensors\"");
    try index.appendSlice(gpa, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    var conf: [1024]u8 = undefined;
    const text = if (plant.modelopt) try modeloptConfig(&conf) else config;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = text });
}

fn rootOf(tmp: std.testing.TmpDir) ![]u8 {
    return std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

/// The full set of tensors `readMtp` needs, so a synthetic head can be read from either source.
fn putMtpHead(f: *File, prefix: []const u8) !void {
    const names = [_][]const u8{
        "norm_e.weight",                            "pre_fc_norm_embedding.weight",     "pre_fc_norm_hidden.weight",        "norm.weight",
        "fc.weight",                                "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight", "layers.0.self_attn.v_proj.weight",
        "layers.0.self_attn.o_proj.weight",         "layers.0.self_attn.q_norm.weight", "layers.0.self_attn.k_norm.weight", "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight", "layers.0.mlp.gate_proj.weight",    "layers.0.mlp.up_proj.weight",      "layers.0.mlp.down_proj.weight",
    };
    for (names) |name| try f.put(std.fmt.allocPrint(f.arena.allocator(), "{s}{s}", .{ prefix, name }) catch unreachable, "BF16", &.{64});
}

/// An index whose weight map names every tensor in `f` as belonging to `shard`.
fn writeIndex(dir: std.Io.Dir, f: *const File, shard: []const u8) !void {
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(gpa);
    try index.appendSlice(gpa, "{\"metadata\": {}, \"weight_map\": {");
    for (f.names.items, 0..) |n, i| try index.print(gpa, "{s}\"{s}\": \"{s}\"", .{ if (i > 0) "," else "", n, shard });
    try index.appendSlice(gpa, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

fn tensorOf(ck: *const checkpoint.Checkpoint, name: []const u8) ![]const u8 {
    return (try ck.main.get(name)).bytes;
}

test "HF names: the embedding, head and layers read as BF16, the files from the index" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp.dir, .{});
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    try std.testing.expectEqualStrings(M, ck.names.text);
    try std.testing.expectEqualStrings("lm_head", ck.names.head);
    try std.testing.expectEqual(@as(usize, 2), ck.files.model.len);
    for (ck.files.model) |p| try std.testing.expect(std.mem.indexOf(u8, p, "joint") == null);
    try std.testing.expect(!ck.main.has("joint.w"));
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const a = scratch.allocator();
    const embed = try ck.embed(a);
    try std.testing.expectEqualSlices(u8, try tensorOf(&ck, M ++ "embed_tokens.weight"), embed.bf16.weight.bytes);
    const head = (try ck.head(a)).?;
    try std.testing.expectEqualSlices(u8, try tensorOf(&ck, "lm_head.weight"), head.bf16.weight.bytes);
    var l1 = try ck.layer(1);
    defer l1.deinit();
    try std.testing.expectEqualSlices(u8, try tensorOf(&ck, M ++ "layers.1.self_attn.q_proj.weight"), l1.body.full.q.bf16.weight.bytes);
    try std.testing.expectEqual(@as(usize, 32), l1.body.full.mlp.dense.gate.rows());
    try std.testing.expect(try ck.mtp() == null);
}

test "1 + w on the input, post, final, q and k norms; linear_attn.norm and the conv as stored" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp.dir, .{});
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    var l0 = try ck.layer(0);
    defer l0.deinit();
    var l1 = try ck.layer(1);
    defer l1.deinit();
    const x = l0.body.linear;
    const f = l1.body.full;
    const centred = [_]struct { []const u8, []const u8 }{
        .{ M ++ "norm.weight", (try ck.finalNorm(scratch.allocator())).bytes },
        .{ M ++ "layers.0.input_layernorm.weight", x.input_norm.bytes },
        .{ M ++ "layers.0.post_attention_layernorm.weight", x.post_norm.bytes },
        .{ M ++ "layers.1.input_layernorm.weight", f.input_norm.bytes },
        .{ M ++ "layers.1.post_attention_layernorm.weight", f.post_norm.bytes },
        .{ M ++ "layers.1.self_attn.q_norm.weight", f.q_norm.bytes },
        .{ M ++ "layers.1.self_attn.k_norm.weight", f.k_norm.bytes },
    };
    for (centred) |c| {
        const stored = try tensorOf(&ck, c[0]);
        for (0..stored.len / 2) |i| try std.testing.expectEqual(1.0 + convert.load(.bf16, stored, i), convert.load(.f32, c[1], i));
    }
    const gnorm = try tensorOf(&ck, M ++ "layers.0.linear_attn.norm.weight");
    for (0..16) |i| try std.testing.expectEqual(convert.load(.bf16, gnorm, i), convert.load(.f32, x.gnorm.bytes, i));
    // conv1d (96, 1, 4) read as (96, 4): the same element order, widened to fp32
    try std.testing.expectEqual(@as(u8, 2), x.conv.rank);
    try std.testing.expectEqual(@as(usize, 96), x.conv.shape[0]);
    try std.testing.expectEqual(@as(usize, 4), x.conv.shape[1]);
    const conv = try tensorOf(&ck, M ++ "layers.0.linear_attn.conv1d.weight");
    for (0..96 * 4) |i| try std.testing.expectEqual(convert.load(.bf16, conv, i), convert.load(.f32, x.conv.bytes, i));
}

test "a bf16 conv weight of rank 2 or 4, or with its 1 elsewhere, is refused" {
    for ([_][]const usize{ &.{ 96, 4 }, &.{ 96, 1, 4, 1 }, &.{ 96, 4, 1 } }) |shape| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try write(tmp.dir, .{ .conv = shape });
        const root = try rootOf(tmp);
        defer gpa.free(root);
        var ck = try checkpoint.Checkpoint.open(gpa, io, root);
        defer ck.close();
        try std.testing.expect(projection.squeezed(try ck.main.get(M ++ "layers.0.linear_attn.conv1d.weight")) == null);
    }
}

/// The shards of `root` mapped as a bf16 checkpoint's table, without the checkpoint's checks.
fn rawTable(root: []const u8, files: *table.Files) !table.Table {
    files.* = try table.Files.indexed(gpa, io, root, false);
    errdefer files.deinit();
    return table.Table.open(gpa, io, files.model, "", .{ .bf16 = {} });
}

test "a text tensor or the head in another dtype is named for refusal; the vision tower is not checked" {
    const names = [_][]const u8{ M ++ "layers.1.self_attn.k_norm.weight", "lm_head.weight", M ++ "layers.0.mlp.up_proj.weight", "model.visual.patch_embed.proj.weight" };
    for (names, 0..) |name, i| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try write(tmp.dir, .{ .f32_tensor = name });
        const root = try rootOf(tmp);
        defer gpa.free(root);
        var files: table.Files = undefined;
        var t = try rawTable(root, &files);
        defer files.deinit();
        defer t.close(io);
        const got = checkpoint.mixed(&t, checkpoint.Names.of(&t));
        if (i < 3) try std.testing.expectEqualStrings(name, got.?) else try std.testing.expect(got == null);
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp.dir, .{ .f32_tensor = "model.visual.patch_embed.proj.weight" });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    ck.close();
}

test "textBytes counts the text tower and the head, not the vision tower or the joint head" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp.dir, .{});
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    var want: u64 = 0;
    var it = ck.main.keys();
    while (it.next()) |k| if (std.mem.startsWith(u8, k.*, M) or std.mem.eql(u8, k.*, "lm_head.weight")) {
        want += (try ck.main.get(k.*)).bytes.len;
    };
    try std.testing.expectEqual(want, try table.textBytes(gpa, io, root));
    try std.testing.expect(want < (try ck.main.get("model.visual.patch_embed.proj.weight")).bytes.len + want);
}

test "names and format go together: bf16 with HF's names, a quantized checkpoint with MLX's" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var one = File.init();
    defer one.deinit();
    try one.put(checkpoint.prefix ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try one.write(tmp.dir, "model.safetensors");
    const root = try rootOf(tmp);
    defer gpa.free(root);
    // no index: the one `model.safetensors`
    var files: table.Files = undefined;
    var t = try rawTable(root, &files);
    defer files.deinit();
    defer t.close(io);
    const names = checkpoint.Names.of(&t);
    try std.testing.expectEqualStrings(checkpoint.prefix, names.text);
    try std.testing.expect(names.refusal(true) != null);
    try std.testing.expect(names.refusal(false) == null);
    try std.testing.expect(checkpoint.Names.hf.refusal(true) == null);
    try std.testing.expect(checkpoint.Names.hf.refusal(false) != null);
}

test "a shard the index names only for vision tensors is not opened, even when it is absent" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp.dir, .{ .vision_shard = true });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var files = try table.Files.indexed(gpa, io, root, false);
    defer files.deinit();
    try std.testing.expectEqual(@as(usize, 2), files.model.len);
    for (files.model) |p| try std.testing.expect(std.mem.indexOf(u8, p, "vision") == null);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    ck.close();
    try std.testing.expect(try table.textBytes(gpa, io, root) > 0);
}

test "device bytes count a ModelOpt checkpoint's widened tables, not its stored bytes" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = File.init();
    defer f.deinit();
    try f.put(M ++ "layers.0.mlp.up_proj.weight", "U8", &.{ 8, 16 });
    try f.put(M ++ "layers.0.mlp.up_proj.weight_scale", "F8_E4M3", &.{ 8, 2 });
    try f.put(M ++ "layers.0.mlp.up_proj.weight_scale_2", "F32", &.{1});
    try f.put(M ++ "embed_tokens.weight", "BF16", &.{ 8, 4 });
    try f.put("model.visual.patch_embed.proj.weight", "BF16", &.{ 8, 8 });
    try f.write(tmp.dir, "model.safetensors");
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(gpa);
    try index.appendSlice(gpa, "{\"metadata\": {}, \"weight_map\": {");
    for (f.names.items, 0..) |n, i| try index.print(gpa, "{s}\"{s}\": \"model.safetensors\"", .{ if (i > 0) "," else "", n });
    try index.appendSlice(gpa, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    // stored: codes 128, E4M3 table 16, global 4, text 64; the table doubles to 32 on the device, the tower stays out
    try std.testing.expectEqual(@as(u64, 228), try table.deviceBytes(gpa, io, root));
}

test "a bf16 norm the loader widens to f32 costs four bytes a value, not the two it is stored in" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = File.init();
    defer f.deinit();
    // one BF16 norm of 64 values: 128 stored, 256 on the device once `projection.float` widens it
    try f.put(M ++ "layers.0.input_layernorm.weight", "BF16", &.{64});
    try f.put(M ++ "layers.0.linear_attn.conv1d.weight", "BF16", &.{ 8, 1, 4 });
    try f.put(M ++ "layers.0.linear_attn.A_log", "BF16", &.{2});
    // an embedding and a projection keep their stored width: bf16 reads dense as stored, codes stay codes
    try f.put(M ++ "embed_tokens.weight", "BF16", &.{ 8, 4 });
    try f.put(M ++ "layers.0.mlp.up_proj.weight", "U8", &.{ 8, 16 });
    try f.write(tmp.dir, "model.safetensors");
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(gpa);
    try index.appendSlice(gpa, "{\"metadata\": {}, \"weight_map\": {");
    for (f.names.items, 0..) |n, i| try index.print(gpa, "{s}\"{s}\": \"model.safetensors\"", .{ if (i > 0) "," else "", n });
    try index.appendSlice(gpa, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    // norm 64 values: 128 stored -> 256; conv 32 -> 128; A_log 2 -> 8; embedding 32 -> 64; codes 128 -> 128
    try std.testing.expectEqual(@as(u64, 256 + 128 + 8 + 64 + 128), try table.deviceBytes(gpa, io, root));
}

test "an indexed MTP shard and an mtp side file both reach Checkpoint.mtp" {
    // an index that names the head's own shard, and a head shipped beside it: neither may lose the declared head
    const cases = [_]struct { side: bool, shard: bool }{
        .{ .side = false, .shard = true },
        .{ .side = true, .shard = false },
    };
    for (cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var body = File.init();
        defer body.deinit();
        try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
        try body.put(M ++ "norm.weight", "BF16", &.{64});
        try body.write(tmp.dir, "model-00001-of-00002.safetensors");
        var head = File.init();
        defer head.deinit();
        try head.put("mtp.pre_fc_norm_embedding.weight", "BF16", &.{64});
        try head.put("mtp.pre_fc_norm_hidden.weight", "BF16", &.{64});
        try head.put("mtp.norm.weight", "BF16", &.{64});
        try head.put("mtp.fc.weight", "BF16", &.{ 64, 128 });
        try head.put("mtp.layers.0.self_attn.q_proj.weight", "BF16", &.{ 64, 64 });
        try head.put("mtp.layers.0.self_attn.k_proj.weight", "BF16", &.{ 32, 64 });
        try head.put("mtp.layers.0.self_attn.v_proj.weight", "BF16", &.{ 32, 64 });
        try head.put("mtp.layers.0.self_attn.o_proj.weight", "BF16", &.{ 64, 64 });
        try head.put("mtp.layers.0.self_attn.q_norm.weight", "BF16", &.{32});
        try head.put("mtp.layers.0.self_attn.k_norm.weight", "BF16", &.{32});
        try head.put("mtp.layers.0.input_layernorm.weight", "BF16", &.{64});
        try head.put("mtp.layers.0.post_attention_layernorm.weight", "BF16", &.{64});
        try head.put("mtp.layers.0.mlp.gate_proj.weight", "BF16", &.{ 32, 64 });
        try head.put("mtp.layers.0.mlp.up_proj.weight", "BF16", &.{ 32, 64 });
        try head.put("mtp.layers.0.mlp.down_proj.weight", "BF16", &.{ 64, 32 });
        try head.write(tmp.dir, if (c.side) "mtp.safetensors" else "model-00002-of-00002.safetensors");
        var index: std.ArrayList(u8) = .empty;
        defer index.deinit(gpa);
        try index.appendSlice(gpa, "{\"metadata\": {}, \"weight_map\": {");
        var first = true;
        for (body.names.items) |n| {
            try index.print(gpa, "{s}\"{s}\": \"model-00001-of-00002.safetensors\"", .{ if (first) "" else ",", n });
            first = false;
        }
        if (!c.side) for (head.names.items) |n| {
            try index.print(gpa, ",\"{s}\": \"model-00002-of-00002.safetensors\"", .{n});
        };
        try index.appendSlice(gpa, "}}");
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
        var conf: [1024]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
        const root = try rootOf(tmp);
        defer gpa.free(root);
        var ck = try checkpoint.Checkpoint.open(gpa, io, root);
        defer ck.close();
        // before the file selection kept `mtp.*` shards and side files, mtp() saw neither norm and returned null
        var m = (try ck.mtp()) orelse return error.TestUnexpectedResult;
        defer m.deinit();
        try std.testing.expectEqual(@as(usize, 64), m.fc_e_norm.numel());
        try std.testing.expect(m.gated);
    }
}

test "device bytes count the selected MTP source once with both copies present" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 8, 4 });
    try body.write(tmp.dir, "model.safetensors");
    var indexed = File.init();
    defer indexed.deinit();
    try putMtpHead(&indexed, "mtp.");
    try indexed.write(tmp.dir, "model-mtp.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    var conf: [1024]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    const indexed_only = try table.deviceBytes(gpa, io, root);
    var side = File.init();
    defer side.deinit();
    try putMtpHead(&side, "language_model.mtp.");
    try side.write(tmp.dir, "mtp.safetensors");
    // the same head from a side file must not add a second copy's bytes
    try std.testing.expectEqual(indexed_only, try table.deviceBytes(gpa, io, root));
}

test "an embedded MTP head loads when the config declares zero MTP layers" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try putMtpHead(&body, "mtp.");
    try body.write(tmp.dir, "model.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    try std.testing.expectEqual(@as(usize, 0), ck.spec().mtp_layers);
    var m = (try ck.mtp()) orelse return error.TestUnexpectedResult;
    defer m.deinit();
    try std.testing.expect(m.owned == null);
}

test "an indexed model-mtp.safetensors head loads and is accounted for" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try body.write(tmp.dir, "model.safetensors");
    var head = File.init();
    defer head.deinit();
    try putMtpHead(&head, "mtp.");
    try head.write(tmp.dir, "model-mtp.safetensors");
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(gpa);
    try index.appendSlice(gpa, "{\"metadata\": {}, \"weight_map\": {");
    try index.print(gpa, "\"{s}\": \"model.safetensors\"", body.names.items[0]);
    for (head.names.items) |n| try index.print(gpa, ",\"{s}\": \"model-mtp.safetensors\"", .{n});
    try index.appendSlice(gpa, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    var conf: [1024]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var files = try table.Files.indexed(gpa, io, root, true);
    defer files.deinit();
    try std.testing.expectEqual(@as(usize, 0), files.model.len);
    try std.testing.expectEqual(@as(usize, 1), files.side.len);
    try std.testing.expect(try table.deviceBytes(gpa, io, root) > 0);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    var m = (try ck.mtp()) orelse return error.TestUnexpectedResult;
    defer m.deinit();
    try std.testing.expect(m.owned != null);
}

test "a combined indexed and side checkpoint observes which source supplied the head" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try body.write(tmp.dir, "model.safetensors");
    var indexed = File.init();
    defer indexed.deinit();
    try putMtpHead(&indexed, "mtp.");
    try indexed.write(tmp.dir, "model-mtp.safetensors");
    var side = File.init();
    defer side.deinit();
    try putMtpHead(&side, "language_model.mtp.");
    try side.write(tmp.dir, "mtp.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    var conf: [1024]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    var m = (try ck.mtp()) orelse return error.TestUnexpectedResult;
    defer m.deinit();
    // side precedence: the side table is retained, not the main table's indexed copy
    try std.testing.expect(m.owned != null);
}

test "a ModelOpt qwen3_5_moe checkpoint is refused by name before its shards are read" {
    // the same MoE shape config.zig's own test parses, with ModelOpt's quantization block beside it
    const text =
        \\{"model_type": "qwen3_5_moe",
        \\ "hidden_size": 2048, "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
        \\ "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
        \\ "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "vocab_size": 1000, "rope_theta": 5000000,
        \\ "partial_rotary_factor": 0.5, "num_experts": 256, "num_experts_per_tok": 8,
        \\ "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "eos_token_id": 1,
        \\ "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4",
        \\  "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 16, "type": "float"}}}}}
    ;
    var cfg = try qcfg.Config.parse(gpa, text, null);
    defer cfg.deinit();
    try std.testing.expect(cfg.modelopt and cfg.spec.experts > 0);
    // before this refusal the same checkpoint opened and its stack reached experts.routed, which is not read
    const why = checkpoint.modelOptExpertsWhy(&cfg) orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOf(u8, why, "routed experts") != null);
}

test "a ModelOpt checkpoint's own bf16 layers read dense, not rocBLAS BF16" {
    // the same BF16 tensor: an unquantized checkpoint keeps it on rocBLAS, a ModelOpt one on the dense kernels
    const cases = [_]struct { modelopt: bool, want: std.meta.Tag(host.Projection) }{
        .{ .modelopt = false, .want = .bf16 },
        .{ .modelopt = true, .want = .dense },
    };
    for (cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try write(tmp.dir, .{ .modelopt = c.modelopt });
        const root = try rootOf(tmp);
        defer gpa.free(root);
        var ck = try checkpoint.Checkpoint.open(gpa, io, root);
        defer ck.close();
        // the flag is the config's: an NVFP4 block in config.json, read by open(), not set on the table by the test
        try std.testing.expectEqual(c.modelopt, ck.main.modelopt);
        var l1 = try ck.layer(1);
        defer l1.deinit();
        try std.testing.expectEqual(c.want, std.meta.activeTag(l1.body.full.mlp.dense.gate));
    }
}

test "an FP8 weight holding an E4M3 nan code is refused; the same FP8 weight reads when it is finite" {
    const nan = [_]struct { plant: bool, want_nan: bool }{
        .{ .plant = false, .want_nan = false },
        .{ .plant = true, .want_nan = true },
    };
    for (nan) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var f = File.init();
        defer f.deinit();
        f.fp8_nan = c.plant;
        try f.put("lm_head.weight", "F8_E4M3", &.{ 16, 64 });
        try f.put("lm_head.weight_scale", "F32", &.{1});
        try f.write(tmp.dir, "model.safetensors");
        const root = try rootOf(tmp);
        defer gpa.free(root);
        var files: table.Files = undefined;
        var t = try rawTable(root, &files);
        defer files.deinit();
        defer t.close(io);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var why: modelopt.Why = .{};
        const got = modelopt.readWhy(arena.allocator(), &t, "lm_head", .fp8, &why);
        if (c.want_nan) {
            try std.testing.expectError(error.UnexpectedTensor, got);
            // the refusal names the tensor, not a half-filled buffer
            try std.testing.expectEqualStrings("lm_head.weight: an FP8 weight holds an E4M3 nan code", why.text());
        } else {
            try std.testing.expectEqual(std.meta.Tag(host.Projection).fp8, std.meta.activeTag(try got));
            try std.testing.expectEqual(@as(usize, 0), why.len);
        }
    }
}

test "a fused FP8 MTP fc splits along K: contiguous code halves, every row kept, one F32 scale shared" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = File.init();
    defer f.deinit();
    // a Qwen-shaped head: the pre-FC norms beside the fused FC the loader always cuts in two
    try f.put("mtp.pre_fc_norm_embedding.weight", "BF16", &.{64});
    try f.put("mtp.pre_fc_norm_hidden.weight", "BF16", &.{64});
    try f.put("mtp.fc.weight", "F8_E4M3", &.{ 64, 128 });
    try f.put("mtp.fc.weight_scale", "F32", &.{1});
    try f.write(tmp.dir, "model.safetensors");
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var files = try table.Files.list(gpa, io, root);
    defer files.deinit();
    var t = try table.Table.open(gpa, io, files.model, "", .{ .bf16 = {} });
    defer t.close(io);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // the pre-FC norms read as fp32 floats, as the head's own read does
    for ([_][]const u8{ "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight" }) |name| {
        const norm = try projection.float(a, &t, name);
        try std.testing.expectEqual(table.DType.f32, norm.dtype);
        try std.testing.expectEqual(@as(usize, 64), norm.numel());
    }
    const fused = try projection.projection(a, &t, "mtp.fc");
    try std.testing.expectEqual(std.meta.Tag(host.Projection).fp8, std.meta.activeTag(fused));
    const halves = try projection.halves(a, fused);
    const first = halves[0].fp8;
    const second = halves[1].fp8;
    const stored = try t.get("mtp.fc.weight");
    const codes = stored.bytes;
    const scale = (try t.get("mtp.fc.weight_scale")).bytes;
    // shapes: each half is [64, 64], no row dropped
    try std.testing.expectEqual(@as(usize, 64), first.weight.shape[0]);
    try std.testing.expectEqual(@as(usize, 64), first.weight.shape[1]);
    try std.testing.expectEqual(@as(usize, 64), second.weight.shape[0]);
    try std.testing.expectEqual(@as(usize, 64), second.weight.shape[1]);
    // code bytes: contiguous halves of each row, in row order
    for ([_]usize{ 0, 63 }) |r| {
        try std.testing.expectEqualSlices(u8, codes[r * 128 ..][0..64], first.weight.bytes[r * 64 ..][0..64]);
        try std.testing.expectEqualSlices(u8, codes[r * 128 + 64 ..][0..64], second.weight.bytes[r * 64 ..][0..64]);
    }
    // the projection's one F32 scale, the same slice on both halves
    try std.testing.expectEqual(@as(usize, 1), first.scale.len);
    try std.testing.expect(fused.fp8.scale.ptr == first.scale.ptr and fused.fp8.scale.ptr == second.scale.ptr);
    try std.testing.expectEqual(convert.load(.f32, scale, 0), first.scale[0]);
    try std.testing.expectEqual(convert.load(.f32, scale, 0), second.scale[0]);
}
