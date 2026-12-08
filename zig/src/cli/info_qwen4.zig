//! Inspect the Qwen4 TFQ5 and TFQ6 exports using their on-disk layout, independently of GPU availability.
const std = @import("std");
const format = @import("tfq3_format").tfq5;
const tfq6 = @import("tfq3_format").tfq6;
const core = @import("core");
const checkpoint = if (@hasDecl(core, "checkpoint_host")) core.checkpoint_host else core.checkpoint;
const info = @import("info.zig");

const Text = struct {
    hidden_size: usize = 0,
    num_hidden_layers: usize = 0,
    max_position_embeddings: ?u64 = null,
};

fn exists(dir: std.Io.Dir, io: std.Io, name: []const u8) !bool {
    dir.access(io, name, .{}) catch |err| return if (err == error.FileNotFound) false else err;
    return true;
}

const Head = struct { magic: u32, version: u32, invalid: error{ InvalidTfq5Header, InvalidTfq6Header } };
const pwv5: Head = .{ .magic = format.magic_pwv5, .version = format.format_version, .invalid = error.InvalidTfq5Header };
const tfp5: Head = .{ .magic = format.magic_tfp5, .version = format.format_version, .invalid = error.InvalidTfq5Header };
const tfp6: Head = .{ .magic = tfq6.magic_tfp6, .version = tfq6.format_version, .invalid = error.InvalidTfq6Header };

fn packedBytes(dir: std.Io.Dir, io: std.Io, name: []const u8, expect: Head) !u64 {
    const file = try dir.openFile(io, name, .{});
    defer file.close(io);
    var head: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &head, 0) != head.len or
        std.mem.readInt(u32, head[0..4], .little) != expect.magic or
        std.mem.readInt(u32, head[4..8], .little) != expect.version) return expect.invalid;
    return file.length(io);
}

/// Returns null for checkpoints which belong to the ordinary Flash Next info path.
pub fn report(a: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, path: []const u8, bytes: []const u8) !?u8 {
    const Config = struct { model_type: []const u8, text_config: ?Text = null };
    const config = std.json.parseFromSlice(Config, a, bytes, .{ .ignore_unknown_fields = true }) catch |e| return if (e == error.OutOfMemory) e else null;
    defer config.deinit();
    const text = config.value.text_config orelse return null;
    if (!std.mem.eql(u8, config.value.model_type, "qwen4_moe") or text.hidden_size != 2048) return null;
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    const tables = "pw_v5_tables.bin";
    const v6 = try exists(dir, io, "moe_L00.tffp6");
    if (!v6 and !try exists(dir, io, "moe_L00.tffp5") and !try exists(dir, io, tables)) return null;
    if (text.num_hidden_layers == 0) {
        try out.writeAll("invalid text_config.num_hidden_layers for packed experts\n");
        return 1;
    }
    var total: u64 = if (v6) 0 else packedBytes(dir, io, tables, pwv5) catch |err| {
        try out.print("{s}: {s}\n", .{ tables, @errorName(err) });
        return 1;
    };
    for (0..text.num_hidden_layers) |layer| {
        var buf: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "moe_L{d:0>2}.{s}", .{ layer, if (v6) "tffp6" else "tffp5" });
        const size = packedBytes(dir, io, name, if (v6) tfp6 else tfp5) catch |err| {
            try out.print("{s}: {s}\n", .{ name, @errorName(err) });
            return 1;
        };
        total = try std.math.add(u64, total, size);
    }
    const shards = try checkpoint.shardFiles(a, io, path);
    defer checkpoint.freeShardFiles(a, shards);
    for (shards) |shard| {
        const stat = std.Io.Dir.cwd().statFile(io, shard, .{}) catch |err| {
            try out.print("{s}: {s}\n", .{ std.fs.path.basename(shard), @errorName(err) });
            return 1;
        };
        total = try std.math.add(u64, total, stat.size);
    }
    try out.writeAll("family: Qwen4 MoE (qwen4_moe)\n");
    if (v6)
        try out.print("format: TFQ6 ({d} TFP6 expert shards)\n", .{text.num_hidden_layers})
    else
        try out.print("format: TFQ5 ({d} TFP5 routed-expert shards)\n", .{text.num_hidden_layers});
    if (text.max_position_embeddings) |context| try out.print("context: {d}\n", .{context});
    try out.print("weights: {d:.2} GiB ({d} bytes)\n", .{ @as(f64, @floatFromInt(total)) / (1 << 30), total });
    try out.writeAll("startup budget: not priced (stored bytes include disk-backed embeddings)\n");
    return 0;
}

test "info prints family, nested context and stored weights for packed Qwen4 experts" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const config =
        \\{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":2,"max_position_embeddings":1048576}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model.safetensors","b":"model.safetensors","c":"ngram.safetensors"}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "backbone" });
    try tmp.dir.writeFile(io, .{ .sub_path = "ngram.safetensors", .data = "ngram" });
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp5", .data = "TFP5\x05\x00\x00\x00" });
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp5", .data = "TFP5\x05\x00\x00\x00" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pw_v5_tables.bin", .data = "PWV5\x05\x00\x00\x00" });
    var output: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &output.writer, null, null, dir));
    for ([_][]const u8{ "Qwen4 MoE (qwen4_moe)", "TFQ5 (2 TFP5 routed-expert shards)", "context: 1048576", "(37 bytes)", "startup budget: not priced" }) |line|
        try std.testing.expect(has(output.written(), line));

    try tmp.dir.deleteFile(io, "ngram.safetensors");
    var missing: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &missing.writer, null, null, dir));
    try std.testing.expect(has(missing.written(), "ngram.safetensors: FileNotFound"));

    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp5", .data = "TFP5" });
    var truncated: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &truncated.writer, null, null, dir));
    try std.testing.expect(has(truncated.written(), "moe_L01.tffp5: InvalidTfq5Header"));

    try tmp.dir.deleteFile(io, "moe_L01.tffp5");
    var incomplete: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &incomplete.writer, null, null, dir));
    try std.testing.expect(has(incomplete.written(), "moe_L01.tffp5"));
}

test "info prints family, context and stored weights for packed Qwen4 TFP6 experts without PWV5 tables" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":2,"max_position_embeddings":262144}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model.safetensors","b":"nonmoe.safetensors"}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "ple" });
    try tmp.dir.writeFile(io, .{ .sub_path = "nonmoe.safetensors", .data = "nonmoe" });
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = "TFP6\x06\x00\x00\x00" });
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp6", .data = "TFP6\x06\x00\x00\x00" });
    var output: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &output.writer, null, null, dir));
    for ([_][]const u8{ "Qwen4 MoE (qwen4_moe)", "TFQ6 (2 TFP6 expert shards)", "context: 262144", "(25 bytes)" }) |line|
        try std.testing.expect(has(output.written(), line));

    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp6", .data = "TFP6\x05\x00\x00\x00" });
    var invalid: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &invalid.writer, null, null, dir));
    try std.testing.expect(has(invalid.written(), "moe_L01.tffp6: InvalidTfq6Header"));
}

fn has(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) != null) return true;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}
