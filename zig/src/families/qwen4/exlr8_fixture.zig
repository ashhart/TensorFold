//! A plain folder and an EXLR8 release folder holding the same tensors, laid out as the release cards describe.
const std = @import("std");
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const fixture = @import("reader_fixture.zig");
const Item = fixture.Item;
const io = std.testing.io;

pub const meta = "{\"format\":\"exlr8-v2\",\"contents\":\"dense\"}";
pub const sidecar = "ple/exlr8-ple-L000.json";

/// The tiny dense config as a MoE one (the PLE table goes packed) with one MTP layer.
pub fn config(p: *cfg.Problem) !cfg.Config {
    var c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/tiny-dense.json"), p);
    c.experts = 256;
    c.mtp_layers = 1;
    return c;
}

pub const Folders = struct { plain: []const u8, release: []const u8 };

/// plain/model.safetensors, and release/ with dense, vocab and MTP files plus the PLE table stored as `ple`.
pub fn folders(tmp: std.testing.TmpDir, mem: std.mem.Allocator, c: *const cfg.Config, ple: weights.PackedPle) !Folders {
    const items = try fixture.collect(mem, c, .conditional, ple);
    var all: std.ArrayList(Item) = .empty;
    var dense: std.ArrayList(Item) = .empty;
    var vocab: std.ArrayList(Item) = .empty;
    var table: std.ArrayList(Item) = .empty;
    try all.appendSlice(mem, items);
    for (items) |item| {
        const list = if (std.mem.indexOf(u8, item.name, ".ngram_embedding.") != null) &table else if (std.mem.endsWith(u8, item.name, "embed_tokens.weight") or std.mem.eql(u8, item.name, "lm_head.weight")) &vocab else &dense;
        try list.append(mem, item);
    }
    const mtp = [_]Item{ try filled(mem, "mtp.fc_hidden.weight", 2, .{ 16, 16, 1 }, "BF16"), try filled(mem, "__pad.1", 1, .{ 40, 1, 1 }, "U8") };
    try all.append(mem, mtp[0]);
    try dense.insert(mem, 1, try filled(mem, "__pad.0", 1, .{ 64, 1, 1 }, "U8"));
    try tmp.dir.createDirPath(io, "plain");
    try tmp.dir.createDirPath(io, "release/dense");
    try tmp.dir.createDirPath(io, "release/ple");
    try write(tmp, "plain/model.safetensors", try fixture.image(mem, all.items, null));
    try write(tmp, "release/dense/exlr8-dense.safetensors", try fixture.image(mem, dense.items, meta));
    try write(tmp, "release/dense/exlr8-vocab.safetensors", try fixture.image(mem, vocab.items, meta));
    try write(tmp, "release/dense/exlr8-mtp.safetensors", try fixture.image(mem, &mtp, meta));
    if (ple == .scaled_fp8) {
        try write(tmp, "release/ple-fp8-00001-of-00002.safetensors", try fixture.image(mem, table.items[0..1], meta));
        try write(tmp, "release/ple-fp8-00002-of-00002.safetensors", try fixture.image(mem, table.items[1..], meta));
    } else {
        var bin: std.ArrayList(u8) = .empty;
        var rows: std.ArrayList(u8) = .empty;
        const dim = table.items[0].shape.dims[1];
        for (table.items, 0..) |item, i| {
            try bin.appendSlice(mem, item.bytes);
            try rows.print(mem, "{s}{d}", .{ if (i == 0) "" else ",", item.shape.dims[0] });
        }
        try write(tmp, "release/ple/exlr8-ple-L000.bin", bin.items);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bin.items, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        try write(tmp, "release/" ++ sidecar, try std.fmt.allocPrint(mem,
            \\{{"format":"g6ple-v1","layer":0,"dtype":"bf16","source_dtype":"BF16","rows":{d},"dim":{d},"row_bytes":{d},
            \\"file":"exlr8-ple-L000.bin","file_bytes":{d},"shards":{d},"shard_rows":[{s}],"sharded":true,"sha256":"{s}"}}
        , .{ bin.items.len / (2 * dim), dim, 2 * dim, bin.items.len, table.items.len, rows.items, hex }));
    }
    const root = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    return .{ .plain = try std.fmt.allocPrint(mem, "{s}/plain", .{root}), .release = try std.fmt.allocPrint(mem, "{s}/release", .{root}) };
}

pub fn write(tmp: std.testing.TmpDir, path: []const u8, data: []const u8) !void {
    try tmp.dir.writeFile(io, .{ .sub_path = path, .data = data });
}

fn filled(mem: std.mem.Allocator, name: []const u8, size: usize, dims: [3]usize, dtype: []const u8) !Item {
    const bytes = try mem.alloc(u8, dims[0] * dims[1] * dims[2] * size);
    for (bytes, 0..) |*b, i| b.* = if (size == 1) 0 else @truncate(i *% 13 +% 5);
    return .{ .name = name, .shape = .{ .rank = if (dims[1] == 1) 1 else 2, .dims = dims }, .bytes = bytes, .dtype = dtype };
}
