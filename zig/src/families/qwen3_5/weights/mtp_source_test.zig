//! Host tests of MTP source selection: presence, classification and byte accounting.

const std = @import("std");
const checkpoint = @import("checkpoint.zig");
const table = @import("table.zig");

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

const File = struct {
    arena: std.heap.ArenaAllocator,
    names: std.ArrayList([]const u8) = .empty,
    header: std.ArrayList(u8) = .empty,
    data: std.ArrayList(u8) = .empty,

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
        const start = f.data.items.len;
        // 0x3e80 is BF16's 0.25: finite and shape-correct for the synthetic heads
        for (0..n) |_| try f.data.appendSlice(a, &std.mem.toBytes(@as(u16, 0x3e80)));
        if (f.names.items.len > 0) try f.header.append(a, ',');
        try f.header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, dtype });
        for (shape, 0..) |d, j| {
            if (j > 0) try f.header.append(a, ',');
            try f.header.print(a, "{d}", .{d});
        }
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

fn modeloptConfig(buf: []u8) ![]const u8 {
    const block = "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\", " ++
        "\"config_groups\": {\"group_0\": {\"weights\": {\"num_bits\": 4, \"group_size\": 16, \"type\": \"float\"}}}}, ";
    return std.fmt.bufPrint(buf, "{{{s}{s}", .{ block, config[1..] });
}

fn rootOf(tmp: std.testing.TmpDir) ![]u8 {
    return std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

/// The tensors `readMtp` needs for one source, so a synthetic head has no unused leftovers.
fn putMtpHead(f: *File, prefix: []const u8, gated: bool) !void {
    const flash = [_][]const u8{
        "norm_e.weight", "norm_h.weight", "q_norm.weight", "k_norm.weight", "final_norm.weight",
        "fc_e.weight",   "fc_h.weight",   "q_proj.weight", "k_proj.weight", "v_proj.weight",
        "o_proj.weight",
    };
    const gated_names = [_][]const u8{
        "pre_fc_norm_embedding.weight",             "pre_fc_norm_hidden.weight",        "norm.weight",
        "layers.0.self_attn.q_norm.weight",         "layers.0.self_attn.k_norm.weight", "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight", "fc.weight",                        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",         "layers.0.self_attn.v_proj.weight", "layers.0.self_attn.o_proj.weight",
        "layers.0.mlp.gate_proj.weight",            "layers.0.mlp.up_proj.weight",      "layers.0.mlp.down_proj.weight",
    };
    const chosen: []const []const u8 = if (gated) &gated_names else &flash;
    for (chosen) |name| {
        const rank2 = std.mem.indexOf(u8, name, "proj") != null or std.mem.startsWith(u8, name, "fc");
        const shape: []const usize = if (rank2) &.{ 64, 64 } else &.{64};
        try f.put(std.fmt.allocPrint(f.arena.allocator(), "{s}{s}", .{ prefix, name }) catch unreachable, "BF16", shape);
    }
}

/// An index whose weight map names every tensor in `f` as belonging to `shard`.
fn writeIndex(dir: std.Io.Dir, f: *const File, shard: []const u8) !void {
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(gpa);
    try index.appendSlice(gpa, "{\"metadata\": {}, \"weight_map\": {");
    for (f.names.items, 0..) |n, i| {
        if (i > 0) try index.append(gpa, ',');
        try index.print(gpa, "\"{s}\": \"{s}\"", .{ n, shard });
    }
    try index.appendSlice(gpa, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

/// The source preflight settles on, exactly as `Checkpoint.open` does.
fn preflightSource(root: []const u8) !?table.MtpSource {
    var files = try table.Files.indexed(gpa, io, root, true);
    defer files.deinit();
    return files.mtpSource(gpa, io);
}

/// The same selection reached through the other entry point, for a ModelOpt checkpoint.
fn preflightDeviceBytes(root: []const u8) !u64 {
    var files = try table.Files.indexed(gpa, io, root, true);
    defer files.deinit();
    return table.deviceBytes(gpa, io, root, try files.mtpSource(gpa, io));
}

fn expectSameSource(want: ?table.MtpSource, got: ?table.MtpSource) !void {
    if (want == null or got == null) return std.testing.expect(want == null and got == null);
    try std.testing.expectEqual(want.?.side, got.?.side);
    try std.testing.expectEqual(want.?.main, got.?.main);
    try std.testing.expectEqual(want.?.paths.len, got.?.paths.len);
}

test "MTP source: device bytes count the selected head once with both copies present" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 8, 4 });
    try body.write(tmp.dir, "model.safetensors");
    var indexed = File.init();
    defer indexed.deinit();
    try putMtpHead(&indexed, "mtp.", false);
    try indexed.write(tmp.dir, "model-mtp.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    var conf: [1024]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    const head_only = try table.deviceBytesAt(gpa, io, root);
    var side = File.init();
    defer side.deinit();
    try putMtpHead(&side, "language_model.mtp.", false);
    try side.write(tmp.dir, "mtp.safetensors");
    // the same head from a side file must not add a second copy's bytes: 64 embed + 50432 flash head
    const both = try table.deviceBytesAt(gpa, io, root);
    try std.testing.expectEqual(@as(u64, 64 + 50432), both);
    try std.testing.expectEqual(head_only, both);
    try std.testing.expect((try preflightSource(root)).?.side);
}

test "MTP source: an embedded head loads when the config declares zero layers" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try putMtpHead(&body, "mtp.", true);
    try body.write(tmp.dir, "model.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    // a zero-declaration config must not hide a present embedded head
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    try std.testing.expectEqual(@as(usize, 0), ck.spec().mtp_layers);
    // the loader and preflight reach the same source, and it is the main table
    try expectSameSource(try preflightSource(root), ck.mtp_source);
    try std.testing.expect(ck.mtp_source.?.main);
    var m = (try ck.mtp()) orelse return error.TestUnexpectedResult;
    defer m.deinit();
    try std.testing.expect(m.owned == null);
    // a plain bf16 checkpoint is counted by `textBytes`: the tower and the head it reads, 2048 + 66432
    try std.testing.expectEqual(@as(u64, 2048 + 66432), try table.textBytes(gpa, io, root, 0));
    // a config that declares MTP layers makes the loader refuse this head, so its bytes stay out
    try std.testing.expectEqual(@as(u64, 2048), try table.textBytes(gpa, io, root, 1));
}

test "MTP source: an indexed model-mtp.safetensors head loads and is accounted for" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try body.write(tmp.dir, "model.safetensors");
    var head = File.init();
    defer head.deinit();
    try putMtpHead(&head, "mtp.", false);
    try head.write(tmp.dir, "model-mtp.safetensors");
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(gpa);
    try index.appendSlice(gpa, "{\"metadata\": {}, \"weight_map\": {");
    try index.print(gpa, "\"{s}\": \"model.safetensors\"", .{body.names.items[0]});
    for (head.names.items) |n| try index.print(gpa, ",\"{s}\": \"model-mtp.safetensors\"", .{n});
    try index.appendSlice(gpa, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    var conf: [1024]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var files = try table.Files.indexed(gpa, io, root, true);
    defer files.deinit();
    // the backbone shard stays in the model set; the MTP-named one goes to the side set
    try std.testing.expectEqual(@as(usize, 1), files.model.len);
    try std.testing.expectEqual(@as(usize, 1), files.side.len);
    try std.testing.expect(try table.deviceBytesAt(gpa, io, root) > 0);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    var m = (try ck.mtp()) orelse return error.TestUnexpectedResult;
    defer m.deinit();
    try std.testing.expect(m.owned != null);
}

test "MTP source: a combined indexed and side checkpoint observes which source won" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try body.write(tmp.dir, "model.safetensors");
    var indexed = File.init();
    defer indexed.deinit();
    try putMtpHead(&indexed, "mtp.", false);
    try indexed.write(tmp.dir, "model-mtp.safetensors");
    var side = File.init();
    defer side.deinit();
    try putMtpHead(&side, "language_model.mtp.", false);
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

test "MTP source: an ordinary-shard head and a side file load and count from the side" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try putMtpHead(&body, "mtp.", true);
    try body.write(tmp.dir, "model.safetensors");
    // the side head uses the gated branch, so counting it instead of the flash copy changes the total
    var side = File.init();
    defer side.deinit();
    try putMtpHead(&side, "language_model.mtp.", true);
    try side.write(tmp.dir, "mtp.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    var conf: [1024]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var files = try table.Files.indexed(gpa, io, root, true);
    defer files.deinit();
    try std.testing.expectEqual(@as(usize, 1), files.side.len);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    // the side file wins, and both the loader and preflight observe that same source
    const source = ck.mtp_source orelse return error.TestUnexpectedResult;
    try std.testing.expect(source.side);
    try std.testing.expect(!source.main);
    try expectSameSource(try preflightSource(root), ck.mtp_source);
    var m = (try ck.mtp()) orelse return error.TestUnexpectedResult;
    defer m.deinit();
    try std.testing.expect(m.owned != null);
    // the gated head is what the side file holds: 2048 embed + 67328 gated head, the indexed copy left out
    try std.testing.expectEqual(@as(u64, 2048 + 67328), try preflightDeviceBytes(root));
    try std.testing.expectEqual(@as(u64, 2048 + 67328), try table.deviceBytesAt(gpa, io, root));
    // a flash side head in the same layout adds up to a different, exact total
    try std.testing.expectEqual(@as(u64, 2048 + 50432), try fixtureBytes(false));
}

/// Device bytes of the same checkpoint with a flash instead of gated side head, in its own directory.
fn fixtureBytes(gated: bool) !u64 {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try putMtpHead(&body, "mtp.", true);
    try body.write(tmp.dir, "model.safetensors");
    var side = File.init();
    defer side.deinit();
    try putMtpHead(&side, "language_model.mtp.", gated);
    try side.write(tmp.dir, "mtp.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    var conf: [1024]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    return table.deviceBytesAt(gpa, io, root);
}

test "MTP source: an embedded language_model.mtp head loads with no side file" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try putMtpHead(&body, "language_model.mtp.", false);
    try body.write(tmp.dir, "model.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    var files = try table.Files.indexed(gpa, io, root, true);
    defer files.deinit();
    try std.testing.expectEqual(@as(usize, 0), files.side.len);
    var ck = try checkpoint.Checkpoint.open(gpa, io, root);
    defer ck.close();
    // the loader and preflight agree this head comes from the model shards, not the main table
    try expectSameSource(try preflightSource(root), ck.mtp_source);
    try std.testing.expect(!ck.mtp_source.?.side);
    try std.testing.expect(!ck.mtp_source.?.main);
    try std.testing.expectEqual(@as(u64, 2048 + 50432), try preflightDeviceBytes(root));
    var m = (try ck.mtp()) orelse return error.TestUnexpectedResult;
    defer m.deinit();
    try std.testing.expect(m.owned != null);
}

test "MTP source: a side file of mtp tensors with neither first norm is refused by the loader and preflight" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try body.write(tmp.dir, "model.safetensors");
    // a head's projections without `norm_e` or `pre_fc_norm_embedding`: no head `readMtp` could read
    var side = File.init();
    defer side.deinit();
    try side.put("language_model.mtp.fc.weight", "BF16", &.{ 64, 64 });
    try side.put("language_model.mtp.norm.weight", "BF16", &.{64});
    try side.write(tmp.dir, "mtp.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    var conf: [1024]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try modeloptConfig(&conf) });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    // main loaded this as "no head" while preflight counted the side file's bytes
    try std.testing.expectError(error.MtpHeadWithoutNorm, checkpoint.Checkpoint.open(gpa, io, root));
    try std.testing.expectError(error.MtpHeadWithoutNorm, preflightSource(root));
    try std.testing.expectError(error.MtpHeadWithoutNorm, table.deviceBytesAt(gpa, io, root));
}

test "MTP source: a stray mtp tensor in the model shards is refused by the loader and preflight" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var body = File.init();
    defer body.deinit();
    try body.put(M ++ "embed_tokens.weight", "BF16", &.{ 16, 64 });
    try body.put("mtp.fc.weight", "BF16", &.{ 64, 64 });
    try body.write(tmp.dir, "model.safetensors");
    try writeIndex(tmp.dir, &body, "model.safetensors");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    const root = try rootOf(tmp);
    defer gpa.free(root);
    // any `mtp.` key made the main table the source, and the loader then failed on a missing norm
    try std.testing.expectError(error.MtpHeadWithoutNorm, checkpoint.Checkpoint.open(gpa, io, root));
    try std.testing.expectError(error.MtpHeadWithoutNorm, preflightSource(root));
    try std.testing.expectError(error.MtpHeadWithoutNorm, table.textBytes(gpa, io, root, 0));
}
