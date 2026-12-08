//! TF_QWEN4_LAZY_MAPS: lazily mapped readers place the same bytes and read the same rows as whole-file maps.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const fixture = @import("reader_fixture.zig");
const Placed = @import("device_weights.zig").Placed;
const a = std.testing.allocator;
const supported = @import("core").safetensors.File.Lazy.supported;
const Recording = struct {
    pub const Buffer = []u8;
    pub fn allocationBytes(n: usize) !u64 {
        return std.mem.alignForward(usize, n, 256);
    }
    pub fn upload(_: *Recording, bytes: []const u8) !Buffer {
        return a.dupe(u8, bytes);
    }
    pub fn release(_: *Recording, bytes: Buffer) void {
        a.free(bytes);
    }
    pub fn drain(_: *Recording) !void {}
};

/// The header names a lazy reader has mapped now, counted; `under` when set must start each of them.
fn mapped(r: *const Reader, under: ?[]const u8) !usize {
    var n: usize = 0;
    for (r.checkpoint.files.items) |*f| {
        try std.testing.expectEqual(@as(usize, 0), f.map.memory.len);
        for (f.lazy.?.views.keys()) |name| {
            if (under) |prefix| try std.testing.expect(std.mem.startsWith(u8, name, prefix));
            n += 1;
        }
    }
    return n;
}

const Pair = struct {
    readers: [2]Reader,
    backends: [2]Recording = .{ .{}, .{} },
    placed: [2]Placed(Recording) = undefined,

    /// `dir` read through whole-file maps (0) and lazily (1), each placed on its own recording backend.
    fn open(pair: *Pair, dir: []const u8, c: *const cfg.Config, problem: *cfg.Problem) !void {
        pair.* = .{ .readers = .{ try Reader.openMaps(a, std.testing.io, dir, c, .safetensors, false, problem), undefined } };
        errdefer pair.readers[0].close();
        pair.readers[1] = try Reader.openMaps(a, std.testing.io, dir, c, .safetensors, true, problem);
        errdefer pair.readers[1].close();
        try std.testing.expect(!pair.readers[0].lazy and pair.readers[1].lazy and pair.readers[1].checkpoint.isLazy());
        try std.testing.expectEqual(@as(usize, 0), try mapped(&pair.readers[1], null)); // open checked its constants by value
        pair.placed[0] = try Placed(Recording).open(a, &pair.backends[0], &pair.readers[0], c, std.math.maxInt(u64), problem);
        errdefer pair.placed[0].close() catch {};
        pair.placed[1] = try Placed(Recording).open(a, &pair.backends[1], &pair.readers[1], c, std.math.maxInt(u64), problem);
    }
    fn close(pair: *Pair) void {
        for (&pair.placed) |*w| w.close() catch {};
        for (&pair.readers) |*r| r.close();
    }
    /// Every matrix and vector the two placements uploaded, byte for byte, and the same device byte count.
    fn expectSamePlacement(pair: *Pair) !void {
        const p = &pair.placed;
        try std.testing.expectEqual(p[0].bytes, p[1].bytes);
        try std.testing.expectEqual(p[0].matrices.count(), p[1].matrices.count());
        try std.testing.expectEqual(p[0].vectors.count(), p[1].vectors.count());
        try std.testing.expect(p[0].matrices.count() > 0 and p[0].vectors.count() > 0);
        var it = p[0].matrices.iterator();
        while (it.next()) |e| {
            const other = p[1].matrices.get(e.key_ptr.*).?;
            try std.testing.expectEqualSlices(u8, e.value_ptr.weight, other.weight);
            try std.testing.expectEqualSlices(u8, e.value_ptr.scales, other.scales);
            try std.testing.expectEqualSlices(u8, e.value_ptr.biases, other.biases);
            try std.testing.expectEqual(e.value_ptr.params, other.params);
        }
        var vectors = p[0].vectors.iterator();
        while (vectors.next()) |e| try std.testing.expectEqualSlices(u8, e.value_ptr.*, p[1].vectors.get(e.key_ptr.*).?);
    }
    /// Row `id` of `table` from both placements: the same values, or the same refusal.
    fn expectSameRow(pair: *Pair, table: []const u8, id: usize, comptime width: usize, problem: *cfg.Problem) !void {
        var rows: [2][width]u16 = undefined;
        var failed: [2]?anyerror = .{ null, null };
        for (&pair.placed, &rows, &failed) |*w, *row, *err| w.lookup(table, id, row, problem) catch |e| {
            err.* = e;
        };
        try std.testing.expectEqual(failed[0], failed[1]);
        if (failed[0] == null) try std.testing.expectEqualSlices(u16, &rows[0], &rows[1]);
    }
    /// Batched lookups from both placements (mapped: table caches; lazy: row by row): the same values.
    fn expectSameBatches(pair: *Pair, table: []const u8, ids: [4]usize, embedding: []const u8, tokens: [4]u32, problem: *cfg.Problem) !void {
        var ple: [2][4 * 4]u16 = undefined;
        var embedded: [2][4 * 2 * 16]u16 = undefined;
        for (&pair.placed, &ple, &embedded) |*w, *p, *e| {
            try w.lookupPleBatch(table, &ids, ids.len, 1, 4, p, problem);
            try w.lookupEmbedBatch(embedding, &tokens, 16, 2, e, problem);
        }
        try std.testing.expectEqualSlices(u16, &ple[0], &ple[1]);
        try std.testing.expectEqualSlices(u16, &embedded[0], &embedded[1]);
    }
};

test "Qwen4 lazy maps: MLX4 MLX8 FP8 NVFP4 and BF16 folders place the same bytes and keep no tensor mapped" {
    if (comptime !supported) return error.SkipZigTest;
    for ([_][]const u8{
        "\"quantization\":{\"bits\":4,\"group_size\":32}",
        "\"quantization\":{\"bits\":8,\"group_size\":32}",
        "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"FP8\"}",
        "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\",\"group_size\":16}",
        "",
    }) |recipe| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const mem = arena.allocator();
        var doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("fixtures/tiny-dense.json"), .{});
        for ([_][]const u8{ "hidden_size", "hc_lowrank", "intermediate_size", "num_attention_heads", "linear_num_value_heads", "ple_embed_dim" }, [_]i64{ 32, 32, 64, 4, 8, 128 }) |key, value| try doc.object.put(mem, key, .{ .integer = value });
        const text = try std.json.Stringify.valueAlloc(mem, doc, .{});
        const json = if (recipe.len == 0) text else try std.fmt.allocPrint(mem, "{s},{s}}}", .{ text[0 .. text.len - 1], recipe });
        var problem: cfg.Problem = .{};
        var c = try cfg.parse(a, json, &problem);
        defer c.deinit();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try fixture.writeNonzero(tmp, mem, &c);
        var pair: Pair = undefined;
        try pair.open(try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path}), &c, &problem);
        defer pair.close();
        try pair.expectSamePlacement();
        // each placement unmapped what it mapped: only the embedding the accounting measured before them is left
        _ = try mapped(&pair.readers[1], "model.embed_tokens.");
        pair.readers[1].checkpoint.unmapLazy(0);
        try std.testing.expectEqual(@as(usize, 0), try mapped(&pair.readers[1], null));
        for ([_]usize{ 0, 3, 7, c.vocab - 1, c.vocab }) |id| try pair.expectSameRow("model.embed_tokens", id, 32, &problem);
        var short: [2][16]u16 = undefined;
        for (&pair.placed, &short) |*w, *row| try std.testing.expectError(error.Qwen4LookupShape, w.lookup("model.embed_tokens", 7, row, &problem));
        // a row is read, never mapped: the table's weight has no map, and there is no page to advise
        for (pair.readers[1].checkpoint.files.items) |*f| try std.testing.expect(!f.lazy.?.views.contains("model.embed_tokens.weight"));
        try std.testing.expect((try pair.placed[1].rowBytes("model.embed_tokens", 3, 32, &problem)) == null);
    }
}

test "Qwen4 lazy maps: packed PLE shards and the routed embedding read the same rows with no shard mapped" {
    if (comptime !supported) return error.SkipZigTest;
    const exlr8 = @import("exlr8_fixture.zig");
    for ([_]@import("weights.zig").PackedPle{ .scaled_fp8, .bf16 }) |ple| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var problem: cfg.Problem = .{};
        var c = try exlr8.config(&problem);
        defer c.deinit();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const f = try exlr8.folders(tmp, arena.allocator(), &c, ple);
        var pair: Pair = undefined;
        try pair.open(f.plain, &c, &problem);
        defer pair.close();
        try pair.expectSamePlacement();
        pair.readers[1].checkpoint.unmapLazy(0);
        const table = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding";
        const rows = pair.readers[0].header.get(table ++ ".shard_0.weight").?.shape[0] * c.ngram_parts;
        for ([_]usize{ 0, 1, rows / 2, rows - 1, rows }) |id| {
            try pair.expectSameRow(table, id, 4, &problem);
            try pair.expectSameRow("model.language_model.embed_tokens", id % c.vocab, 16, &problem);
        }
        try pair.expectSameBatches(table, .{ 0, 1, rows / 2, rows - 1 }, "model.language_model.embed_tokens", .{ 0, 1, 2, @intCast(c.vocab - 1) }, &problem);
        for (pair.readers[1].checkpoint.files.items) |*file| for (file.lazy.?.views.keys()) |name| {
            try std.testing.expect(!std.mem.endsWith(u8, name, ".weight"));
        };
        // a lazy open of the release folder, whose own opener maps it whole, is refused by the setting's name
        var why: cfg.Problem = .{};
        try std.testing.expectError(error.UnsupportedQwen4, Reader.openMaps(a, std.testing.io, f.release, &c, .safetensors, true, &why));
        try std.testing.expect(std.mem.indexOf(u8, why.name(), "TF_QWEN4_LAZY_MAPS=1") != null);
    }
}

test "Qwen4 lazy maps: unset, the setting is off on every host but iOS, and Reader.open maps whole files" {
    if (@import("sys").getenv("TF_QWEN4_LAZY_MAPS") != null) return error.SkipZigTest;
    try std.testing.expectEqual(@import("builtin").os.tag == .ios, try Reader.lazyMaps());
    if (@import("builtin").os.tag == .ios) return;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeNonzero(tmp, arena.allocator(), &c);
    var reader = try Reader.open(a, std.testing.io, try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path}), &c, &problem);
    defer reader.close();
    try std.testing.expect(!reader.lazy and !reader.checkpoint.isLazy());
    for (reader.checkpoint.files.items) |*f| try std.testing.expect(f.lazy == null and f.map.memory.len > 0);
}
