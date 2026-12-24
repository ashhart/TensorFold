//! Semi-AR block-causal DFlash2 checkpoints on the host: synthetic shard headers and hot-vocabulary files.
const std = @import("std");
const t = std.testing;
const st = @import("core").safetensors;
const geometry = @import("semiar_config.zig");
const manifest = @import("semiar_manifest.zig");
const vocab = @import("semiar_vocab.zig");

const Entry = struct { name: []const u8, dtype: []const u8 = "BF16", dims: []const usize, begin: usize = 0, end: usize = 0 };
const opening = "{\"vocab_size\":65536,\"token_ids\":[";

/// The 84 tensors in the format's own order, or in the name order both public shards are written in.
fn entries(a: std.mem.Allocator, alphabetical: bool) ![]Entry {
    var list: std.ArrayList(Entry) = .empty;
    for (manifest.globals) |s| try list.append(a, .{ .name = s.name, .dims = s.dims });
    for (0..geometry.layers_n) |index| try layerEntries(a, &list, index);
    if (alphabetical) std.mem.sort(Entry, list.items, {}, struct {
        fn less(_: void, x: Entry, y: Entry) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.less);
    return list.toOwnedSlice(a);
}

fn layerEntries(a: std.mem.Allocator, list: *std.ArrayList(Entry), index: usize) !void {
    var buf: [96]u8 = undefined;
    for (manifest.layer) |s| {
        const name = try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ index, s.name });
        try list.append(a, .{ .name = try a.dupe(u8, name), .dims = s.dims });
    }
}

fn bytes(e: Entry) usize {
    var n: usize = if (std.mem.eql(u8, e.dtype, "F32")) 4 else 2;
    for (e.dims) |d| n *= d;
    return n;
}

fn named(list: []Entry, name: []const u8) *Entry {
    for (list) |*e| if (std.mem.eql(u8, e.name, name)) return e;
    unreachable;
}

/// Gives `list` contiguous ranges and returns the payload bytes they cover.
fn layout(list: []Entry) usize {
    var at: usize = 0;
    for (list) |*e| {
        e.begin = at;
        e.end = at + bytes(e.*);
        at = e.end;
    }
    return at;
}

/// Renders `list` as the header JSON a shard's first bytes hold.
fn render(a: std.mem.Allocator, list: []const Entry) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.writeAll("{\"__metadata__\":{\"format\":\"pt\"}");
    for (list) |e| {
        try w.print(",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (e.dims, 0..) |d, j| try w.print("{s}{d}", .{ if (j == 0) "" else ",", d });
        try w.print("],\"data_offsets\":[{d},{d}]}}", .{ e.begin, e.end });
    }
    try w.writeAll("}");
    return out.toOwnedSlice();
}

/// Parses `list`'s header as the loader does and returns the validator's result over `data_len` bytes.
fn checked(a: std.mem.Allocator, list: []const Entry, data_len: usize) !usize {
    const names = try st.parseHeader(a, try render(a, list), data_len);
    return manifest.validate(&names, data_len);
}

test "Semi-AR manifest: both public shard layouts hold the same 84 BF16 tensors and 1,000,592,896 payload bytes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqual(@as(usize, 84), manifest.tensor_count);
    const payload = manifest.payloadBytes();
    try t.expectEqual(@as(usize, 1_000_592_896), payload);
    for ([_]bool{ true, false }) |alphabetical| {
        const list = try entries(a, alphabetical);
        try t.expectEqual(payload, layout(list));
        try t.expectEqual(payload, try checked(a, list, payload));
    }
    // The name-ordered shard: the selector's projection first, the injector's projection last, at the public offsets.
    const sorted = try entries(a, true);
    _ = layout(sorted);
    try t.expectEqualStrings("candidate_selector.hidden_projection.weight", sorted[0].name);
    try t.expectEqual(@as(usize, 207_028_224), sorted[3].begin);
    try t.expectEqualStrings("tok_injector.tok_proj.weight", sorted[sorted.len - 1].name);
    try t.expectEqual(@as(usize, 989_976_064), sorted[sorted.len - 1].begin);
}

test "Semi-AR manifest: another tensor set is refused by count, and a missing or misnamed tensor by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const full = try entries(a, false);
    // Six layers would be 99 tensors; the standard DFlash2 set is the 81 without the injector's three.
    var six: std.ArrayList(Entry) = .empty;
    try six.appendSlice(a, full);
    try layerEntries(a, &six, geometry.layers_n);
    const six_list = try six.toOwnedSlice(a);
    try t.expectEqual(@as(usize, 99), six_list.len);
    try t.expectError(error.SemiARManifestCount, checked(a, six_list, layout(six_list)));
    var standard: std.ArrayList(Entry) = .empty;
    for (full) |e| if (!std.mem.startsWith(u8, e.name, "tok_injector.")) try standard.append(a, e);
    const standard_list = try standard.toOwnedSlice(a);
    try t.expectEqual(@as(usize, 81), standard_list.len);
    try t.expectError(error.SemiARManifestCount, checked(a, standard_list, layout(standard_list)));
    try t.expectError(error.SemiARManifestCount, checked(a, full[0 .. full.len - 1], layout(full[0 .. full.len - 1])));
    const renamed = try entries(a, false);
    try t.expectEqualStrings("tok_injector.tok_proj.weight", renamed[3].name);
    renamed[3].name = "tok_injector.tok_gate.bias";
    try t.expectError(error.SemiARManifestTensor, checked(a, renamed, layout(renamed)));
    // A tensor listed twice is refused by the shared header parser.
    var twice: std.ArrayList(Entry) = .empty;
    try twice.appendSlice(a, full);
    try twice.append(a, full[0]);
    const twice_list = try twice.toOwnedSlice(a);
    try t.expectError(error.DuplicateField, checked(a, twice_list, layout(twice_list)));
}

test "Semi-AR manifest: a tensor of another dtype, rank or shape is refused, even when its byte range stays consistent" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Case = struct { name: []const u8, dtype: []const u8 = "BF16", dims: ?[]const usize = null };
    const cases = [_]Case{
        .{ .name = "fc.weight", .dtype = "F16" },
        .{ .name = "fc.weight", .dtype = "F32" },
        .{ .name = "hidden_norm.weight", .dims = &.{ 1, 2304 } },
        .{ .name = "fc.weight", .dims = &.{ 9216, 2304 } },
        .{ .name = "fc.weight", .dims = &.{ 2304, 2304 } },
        .{ .name = "layers.3.self_attn.q_norm.weight", .dims = &.{ 128, 1 } },
    };
    for (cases) |case| {
        const list = try entries(a, false);
        for (list) |*e| {
            if (!std.mem.eql(u8, e.name, case.name)) continue;
            e.dtype = case.dtype;
            if (case.dims) |dims| e.dims = dims;
        }
        try t.expectError(error.SemiARManifestShape, checked(a, list, layout(list)));
    }
}

test "Semi-AR manifest: overlapping, short, holed and unclaimed payloads are refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const list = try entries(a, true);
    const payload = layout(list);
    // Two tensors of one shape over the same bytes: the range still holds the right count of bytes.
    const norm = named(list, "norm.weight");
    const hidden_norm = named(list, "hidden_norm.weight");
    norm.begin = hidden_norm.begin;
    norm.end = hidden_norm.end;
    try t.expectError(error.OverlappingTensors, checked(a, list, payload));
    // A hole after the first tensor: every later range moves, so the payload grows by the hole.
    _ = layout(list);
    for (list[1..]) |*e| {
        e.begin += 256;
        e.end += 256;
    }
    try t.expectError(error.SemiARManifestPayload, checked(a, list, payload + 256));
    try t.expectError(error.BadSafetensors, checked(a, list, payload));
    // Whole and exact: only the payload's own length passes; trailing bytes belong to no tensor.
    _ = layout(list);
    try t.expectError(error.SemiARManifestPayload, checked(a, list, payload + 256));
    try t.expectError(error.BadSafetensors, checked(a, list, payload - 1));
    try t.expectEqual(payload, try checked(a, list, payload));
}

test "Semi-AR manifest: readFile reads a shard's header only, and names a short or missing shard" {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const list = try entries(arena.allocator(), true);
    const payload = layout(list);
    const text = try render(arena.allocator(), list);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    defer a.free(path);
    try t.expectError(error.FileNotFound, manifest.readFile(a, t.io, path));
    // The payload is never written: the file is sparse, and only its first bytes are read.
    const file = try tmp.dir.createFile(t.io, "model.safetensors", .{});
    defer file.close(t.io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, text.len, .little);
    try file.writePositionalAll(t.io, &len, 0);
    try file.writePositionalAll(t.io, text, 8);
    try file.setLength(t.io, 8 + text.len + payload - 1);
    try t.expectError(error.BadSafetensors, manifest.readFile(a, t.io, path));
    try file.setLength(t.io, 8 + text.len + payload);
    try t.expectEqual(payload, try manifest.readFile(a, t.io, path));
}

/// The hot vocabulary file for `ids`, with `first` written in place of the first id.
fn vocabulary(a: std.mem.Allocator, ids: []const u32, first: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.writeAll(opening);
    try w.writeAll(first);
    for (ids[1..]) |id| try w.print(",{d}", .{id});
    try w.writeAll("]}");
    return out.toOwnedSlice();
}

test "Semi-AR hot vocabulary: 65,536 distinct live ids in file order; a malformed file names its fault" {
    const a = t.allocator;
    const live: u32 = geometry.valid_vocab;
    const ids = try a.alloc(u32, vocab.size);
    defer a.free(ids);
    // An affine map of the live ids: the first 65,536 are distinct and not sorted.
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 1) % live);
    const text = try vocabulary(a, ids, "1");
    defer a.free(text);
    const got = try vocab.parse(a, text, live);
    defer a.free(got);
    try t.expectEqualSlices(u32, ids, got);
    try t.expect(got[1] > got[0]);
    // A whole float is still not a token id, and neither is a string, a null or a negative integer.
    for ([_][]const u8{ "1.0", "1e0", "\"1\"", "null" }) |first| {
        const bad = try vocabulary(a, ids, first);
        defer a.free(bad);
        try t.expectError(error.HotVocabFormat, vocab.parse(a, bad, live));
    }
    const negative = try vocabulary(a, ids, "-1");
    defer a.free(negative);
    try t.expectError(error.HotVocabRange, vocab.parse(a, negative, live));
    const duplicate = try vocabulary(a, ids, "7920");
    defer a.free(duplicate);
    try t.expectError(error.HotVocabDuplicate, vocab.parse(a, duplicate, live));
    const outside = try vocabulary(a, ids, "200058");
    defer a.free(outside);
    try t.expectError(error.HotVocabRange, vocab.parse(a, outside, live));
    const short = try std.mem.replaceOwned(u8, a, text, "[1,", "[");
    defer a.free(short);
    try t.expectError(error.HotVocabCount, vocab.parse(a, short, live));
    const long = try std.mem.replaceOwned(u8, a, text, "]}", ",0]}");
    defer a.free(long);
    try t.expectError(error.HotVocabCount, vocab.parse(a, long, live));
    // The generic drafter release's bare array of ids is another format, and so is an object without `token_ids`.
    const bare = try std.mem.concat(a, u8, &.{ "[", text[opening.len .. text.len - 1], "]" });
    defer a.free(bare);
    try t.expectError(error.HotVocabFormat, vocab.parse(a, bare, live));
    try t.expectError(error.HotVocabCount, vocab.parse(a, "{\"token_ids\":[1]}", live));
    try t.expectError(error.HotVocabFormat, vocab.parse(a, "{\"ids\":[1]}", live));
}

test "Semi-AR hot vocabulary: only the file beside the checkpoint is read, and a folder without one has none" {
    const a = t.allocator;
    const live: u32 = geometry.valid_vocab;
    const ids = try a.alloc(u32, vocab.size);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(i);
    const text = try vocabulary(a, ids, "0");
    defer a.free(text);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    try t.expect((try vocab.readBeside(a, t.io, dir, live)) == null);
    try tmp.dir.writeFile(t.io, .{ .sub_path = vocab.file_name, .data = text });
    const got = (try vocab.readBeside(a, t.io, dir, live)).?;
    defer a.free(got);
    try t.expectEqualSlices(u32, ids, got);
    // A subfolder does not inherit its parent's file.
    try tmp.dir.createDir(t.io, "child", .default_dir);
    const child = try std.fs.path.join(a, &.{ dir, "child" });
    defer a.free(child);
    try t.expect((try vocab.readBeside(a, t.io, child, live)) == null);
    // A folder named like the file is unreadable, not absent.
    try tmp.dir.deleteFile(t.io, vocab.file_name);
    try tmp.dir.createDir(t.io, vocab.file_name, .default_dir);
    try t.expectError(error.HotVocabUnreadable, vocab.readBeside(a, t.io, dir, live));
}
