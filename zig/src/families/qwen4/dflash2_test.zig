//! --drafter's startup binding: a synthetic DFlash2 checkpoint against a Qwen4 target, and each refusal by name.
const std = @import("std");
const t = std.testing;
const st = @import("core").safetensors;
const cfg = @import("config.zig");
const dflash2 = @import("dflash2.zig");
const Reader = @import("reader.zig").Reader;
const a = t.allocator;

const dcfg = @import("qwen27_dflash").config;
const dw = @import("qwen27_dflash").weights;
const fixture = @import("qwen27_dflash").qwen4_config_test.qwen4_fixture;

fn entry(w: *std.Io.Writer, first: bool, name: []const u8, shape: []const usize, at: *u64) !void {
    var bytes: u64 = 2;
    for (shape) |d| bytes *= d;
    try w.print("{s}\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{ if (first) "" else ",", name });
    for (shape, 0..) |d, i| try w.print("{s}{d}", .{ if (i == 0) "" else ",", d });
    try w.print("],\"data_offsets\":[{d},{d}]}}", .{ at.*, at.* + bytes });
    at.* += bytes;
}

/// Every tensor the loader expects but `skip`, its payload sparse; the shared config with `taps` for its target layers.
fn drafter(tmp: t.TmpDir, mem: std.mem.Allocator, skip: ?[]const u8, taps: []const u8) !void {
    const text = try std.mem.replaceOwned(u8, mem, fixture, "\"target_layer_ids\":[19,23,27,31,35]", taps);
    const c = try dcfg.parseQwen4(mem, fixture, .{ .layers = 40 });
    const names = try dw.names(mem, c);
    var h: std.Io.Writer.Allocating = .init(mem);
    try h.writer.writeAll("{");
    var at: u64 = 0;
    var first = true;
    for (names) |name| {
        if (skip) |s| if (std.mem.eql(u8, s, name)) continue;
        const shape = @import("qwen27_dflash").fixtures.Store.dims(c, name);
        try entry(&h.writer, first, name, shape.values[0..shape.rank], &at);
        first = false;
    }
    try h.writer.writeAll("}");
    const header = h.written();
    var file = try tmp.dir.createFile(t.io, "model.safetensors", .{});
    defer file.close(t.io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.len, .little);
    try file.writeStreamingAll(t.io, &len);
    try file.writeStreamingAll(t.io, header);
    try file.setLength(t.io, 8 + header.len + at);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
}

const target: dflash2.Target = .{ .layers = 40, .hidden = 2048, .vocab = 248320 };
/// The target's BF16 embedding as the graph borrows it: 1 GiB of address space, never written or read at binding.
const Embed = struct {
    bytes: []u8,
    linear: @import("qwen27_dflash").checkpoint.Linear,
    const len = 248320 * 2048 * 2;
    fn init() !Embed {
        const ptr = std.heap.page_allocator.rawAlloc(len, .@"64", @returnAddress()) orelse return error.OutOfMemory;
        const bytes = ptr[0..len];
        return .{ .bytes = bytes, .linear = .{ .dense = .{ .dtype = .bf16, .rank = 2, .shape = .{ 248320, 2048, 1, 1, 1 }, .bytes = bytes } } };
    }
    fn deinit(e: Embed) void {
        std.heap.page_allocator.rawFree(e.bytes, .@"64", @returnAddress());
    }
};

fn path(mem: std.mem.Allocator, tmp: t.TmpDir) ![]const u8 {
    return std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

test "Qwen4 DFlash2: a full-schema drafter binds to a 40-layer Qwen4 target with its borrowed embedding" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try drafter(tmp, arena.allocator(), null, "\"target_layer_ids\":[19,23,27,31,35]");
    var p: cfg.Problem = .{};
    const e = try Embed.init();
    defer e.deinit();
    var b = try dflash2.open(a, t.io, try path(arena.allocator(), tmp), target, e.linear, &p);
    defer b.deinit(t.io);
    try t.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, b.config.tapIds());
    try t.expectEqual(@as(u32, 10240), b.config.tapWidth());
    const expected = try dw.names(a, b.config);
    defer dw.freeNames(a, expected);
    try t.expectEqual(expected.len, b.file.names.count());
}

test "Qwen4 DFlash2: a missing tensor and a wrong tap count are refused by name" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const emb = try Embed.init();
    defer emb.deinit();
    const embed = emb.linear;
    try drafter(tmp, mem, "layers.2.mlp.down_proj.weight", "\"target_layer_ids\":[19,23,27,31,35]");
    var p: cfg.Problem = .{};
    try t.expectError(error.UnsupportedQwen4, dflash2.open(a, t.io, try path(mem, tmp), target, embed, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "layers.2.mlp.down_proj.weight") != null);
    try drafter(tmp, mem, null, "\"target_layer_ids\":[19,23,27,31]");
    try t.expectError(error.UnsupportedQwen4, dflash2.open(a, t.io, try path(mem, tmp), target, embed, &p));
    try t.expect(std.mem.startsWith(u8, p.name(), "DFlash2 config.json ("));
    try drafter(tmp, mem, null, "\"target_layer_ids\":[19,23,27,31,35]");
    try t.expectError(error.UnsupportedQwen4, dflash2.open(a, t.io, try path(mem, tmp), .{ .layers = 48, .hidden = 2048, .vocab = 248320 }, embed, &p));
    try t.expect(std.mem.startsWith(u8, p.name(), "DFlash2 config.json ("));
    try tmp.dir.deleteFile(t.io, "config.json");
    try t.expectError(error.UnsupportedQwen4, dflash2.open(a, t.io, try path(mem, tmp), target, embed, &p));
    try t.expectEqualStrings("DFlash2 config.json", p.name());
}

test "Qwen4 DFlash2: the borrowed embedding and head are the target's own tensors in their stored shape" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try @import("reader_fixture.zig").writeDir(tmp.dir, t.io, mem, &c, false, true, false);
    var r = try Reader.open(a, t.io, try path(mem, tmp), &c, &p);
    defer r.close();
    var buf: [64]u8 = undefined;
    const names = try dflash2.borrowedNames(r.namespace, c.tie_embeddings, &buf);
    for (names) |n| {
        const got = try dflash2.borrowed(&r, &c, n, &p);
        var name: [80]u8 = undefined;
        const stored = try r.get(try std.fmt.bufPrint(&name, "{s}.weight", .{n}));
        try t.expectEqual(@intFromPtr(stored.bytes.ptr), @intFromPtr(got.dense.bytes.ptr));
        try t.expectEqual(stored.bytes.len, got.dense.bytes.len);
    }
    var wrong = c;
    wrong.vocab += 1;
    try t.expectError(error.UnsupportedQwen4, dflash2.borrowed(&r, &wrong, names[0], &p));
    try t.expectEqualStrings(names[0], p.name());
    try t.expectError(error.UnsupportedQwen4, dflash2.borrowed(&r, &c, "model.missing_head", &p));
    try t.expectEqualStrings("model.missing_head", p.name());
}

/// Sparse headers cover the target's complete schema without materializing any model weights.
const Sparse = struct {
    writer: *std.Io.Writer,
    first: bool = true,
    at: u64 = 0,
    pub fn take(s: *@This(), name: []const u8, w: @import("weights.zig").Want) !void {
        const matrix = w.role == .matrix or w.role == .embedding;
        const integer = w.role == .integer_vector;
        var bytes: u64 = if (integer) 8 else 2;
        for (w.shape.dims[0..w.shape.rank]) |n| bytes *= n;
        try s.writer.print("{s}\"{s}{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (s.first) "" else ",", name, if (matrix) ".weight" else "", if (integer) "I64" else "BF16" });
        for (w.shape.dims[0..w.shape.rank], 0..) |n, i| try s.writer.print("{s}{d}", .{ if (i == 0) "" else ",", n });
        try s.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ s.at, s.at + bytes });
        s.at += bytes;
        s.first = false;
    }
};
test "Qwen4 DFlash2 Metal startup binding opens the full schema and drops borrowed reader pointers" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var target_dir = t.tmpDir(.{});
    defer target_dir.cleanup();
    var draft_dir = t.tmpDir(.{});
    defer draft_dir.cleanup();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.hidden = 2048;
    c.vocab = 248320;
    c.layers = 40;
    c.ple_count = 0;
    @memset(c.ple[0..c.layers], false);
    @memset(c.kinds[0..c.layers], .indexed_attention);
    var header: std.Io.Writer.Allocating = .init(mem);
    try header.writer.writeAll("{");
    var sink: Sparse = .{ .writer = &header.writer };
    try @import("weights.zig").walk(&c, .causal, &sink, &p);
    try header.writer.writeAll("}");
    var file = try target_dir.dir.createFile(t.io, "model.safetensors", .{});
    defer file.close(t.io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.written().len, .little);
    try file.writeStreamingAll(t.io, &len);
    try file.writeStreamingAll(t.io, header.written());
    try file.setLength(t.io, 8 + header.written().len + sink.at);
    try drafter(draft_dir, mem, null, "\"target_layer_ids\":[19,23,27,31,35]");
    var bound = dflash2.startup(a, t.io, try path(mem, target_dir), try path(mem, draft_dir), &c, .safetensors, .{ .runs = true }, &p) catch |err| {
        std.debug.print("DFlash2 startup: {s}: {s}\n", .{ @errorName(err), p.name() });
        return err;
    };
    defer bound.deinit(t.io);
    try t.expectEqual(@as(usize, 81), bound.file.names.count());
    try t.expectEqual(@as(usize, 0), bound.graph.embed.dense.bytes.len);

    try target_dir.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"a\":0}}" });
    var borrowed_tok = try dflash2.startup(a, t.io, try path(mem, target_dir), try path(mem, draft_dir), &c, .safetensors, .{ .runs = true }, &p);
    borrowed_tok.deinit(t.io);

    try draft_dir.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"a\":0,\"b\":1}}" });
    try t.expectError(error.UnsupportedQwen4, dflash2.startup(a, t.io, try path(mem, target_dir), try path(mem, draft_dir), &c, .safetensors, .{ .runs = true }, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "TokenizerIdentityMismatch") != null);

    try draft_dir.dir.deleteFile(t.io, "tokenizer.json");
    try draft_dir.dir.createDirPath(t.io, "tokenizer.json");
    try t.expectError(error.UnsupportedQwen4, dflash2.startup(a, t.io, try path(mem, target_dir), try path(mem, draft_dir), &c, .safetensors, .{ .runs = true }, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "TokenizerReadFailed") != null);

    try draft_dir.dir.deleteDir(t.io, "tokenizer.json");
    try target_dir.dir.deleteFile(t.io, "tokenizer.json");
    try draft_dir.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"a\":0}}" });
    try t.expectError(error.UnsupportedQwen4, dflash2.startup(a, t.io, try path(mem, target_dir), try path(mem, draft_dir), &c, .safetensors, .{ .runs = true }, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "TokenizerIdentityMismatch") != null);
}

test "Qwen4 DFlash2 startup binds target M-RoPE sections and refuses bad or overflowing layouts before weights" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var target_dir = t.tmpDir(.{});
    defer target_dir.cleanup();
    var draft_dir = t.tmpDir(.{});
    defer draft_dir.cleanup();
    const base_json = @embedFile("fixtures/tiny-dense.json");
    const good_json = try std.mem.replaceOwned(u8, mem, base_json, "\"partial_rotary_factor\": 0.5", "\"partial_rotary_factor\": 0.5, \"mrope_section\": [1, 1, 0], \"mrope_interleaved\": true");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, good_json, &p);
    defer c.deinit();
    c.hidden = 2048;
    c.vocab = 248320;
    c.layers = 40;
    c.ple_count = 0;
    @memset(c.ple[0..c.layers], false);
    @memset(c.kinds[0..c.layers], .indexed_attention);
    var header: std.Io.Writer.Allocating = .init(mem);
    try header.writer.writeAll("{");
    var sink: Sparse = .{ .writer = &header.writer };
    try @import("weights.zig").walk(&c, .causal, &sink, &p);
    try header.writer.writeAll("}");
    var file = try target_dir.dir.createFile(t.io, "model.safetensors", .{});
    defer file.close(t.io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.written().len, .little);
    try file.writeStreamingAll(t.io, &len);
    try file.writeStreamingAll(t.io, header.written());
    try file.setLength(t.io, 8 + header.written().len + sink.at);
    try drafter(draft_dir, mem, null, "\"target_layer_ids\":[19,23,27,31,35]");

    var ok = try dflash2.startup(a, t.io, try path(mem, target_dir), try path(mem, draft_dir), &c, .safetensors, .{ .runs = true }, &p);
    ok.deinit(t.io);

    // Delete drafter weights to prove invalid target M-RoPE refuses BEFORE opening model.safetensors.
    try draft_dir.dir.deleteFile(t.io, "model.safetensors");
    const bad_cases = [_]struct { repl: []const u8, needle: []const u8 }{
        .{ .repl = "\"partial_rotary_factor\": 0.5, \"mrope_section\": [2, 2, 2], \"mrope_interleaved\": true", .needle = "MropeSectionMismatch" },
        .{ .repl = "\"partial_rotary_factor\": 0.5, \"mrope_section\": [2147483648, 0, 0]", .needle = "DimensionOverflow" },
        .{ .repl = "\"partial_rotary_factor\": 0.5, \"mrope_section\": [5000000000, 0, 0]", .needle = "DimensionOverflow" },
        .{ .repl = "\"partial_rotary_factor\": 0.5, \"mrope_interleaved\": true", .needle = "MissingMropeSections" },
    };
    for (bad_cases) |case| {
        const text = try std.mem.replaceOwned(u8, mem, base_json, "\"partial_rotary_factor\": 0.5", case.repl);
        var bad_c = try cfg.parse(a, text, &p);
        defer bad_c.deinit();
        bad_c.hidden = 2048;
        bad_c.vocab = 248320;
        bad_c.layers = 40;
        bad_c.ple_count = 0;
        @memset(bad_c.ple[0..bad_c.layers], false);
        @memset(bad_c.kinds[0..bad_c.layers], .indexed_attention);
        try t.expectError(error.UnsupportedQwen4, dflash2.startup(a, t.io, try path(mem, target_dir), try path(mem, draft_dir), &bad_c, .safetensors, .{ .runs = true }, &p));
        try t.expect(std.mem.indexOf(u8, p.name(), case.needle) != null);
    }
}

test "Qwen4 DFlash2 startup: priced block admission precedes both weight mappings" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try path(a, tmp);
    defer a.free(dir);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.layers = target.layers;
    c.hidden = target.hidden;
    c.vocab = target.vocab;
    const block = "\"block_size\":8";
    const text = try std.mem.replaceOwned(u8, a, fixture, block, "\"block_size\" : 16");
    defer a.free(text);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try t.expectError(error.UnsupportedQwen4, dflash2.startup(a, t.io, dir, dir, &c, .safetensors, .{ .runs = true, .priced = true }, &p));
    try t.expect(std.mem.startsWith(u8, p.name(), "TF_QWEN4_DFLASH_PRICES_MS"));
    try t.expectError(error.UnsupportedQwen4, dflash2.open(a, t.io, dir, target, .{ .dense = dw.absent }, &p));
    try t.expectEqualStrings("DFlash2 config.json (UnsupportedQwen4Draft)", p.name());

    const spaced = try std.mem.replaceOwned(u8, a, fixture, block, "\"block_size\" : 8");
    defer a.free(spaced);
    for ([_][]const u8{ fixture, spaced }) |valid| {
        const dc = try dcfg.parseQwen4(a, valid, .{ .layers = 40, .required_block = 8 });
        try t.expectEqual(8, dc.block);
    }
}
