//! EXLR8 release folders: every non-expert tensor reads as a plain folder's does, and experts name what the core lacks.
const std = @import("std");
const t = std.testing;
const st = @import("core").safetensors;
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const Reader = @import("reader.zig").Reader;
const release = @import("exlr8_release.zig");
const experts = @import("exlr8_experts.zig");
const fixture = @import("exlr8_fixture.zig");
const image = @import("reader_fixture.zig").image;
const a = t.allocator;

fn entry(dtype: st.DType, dims: []const usize, at: *usize) st.Entry {
    var e: st.Entry = .{ .dtype = dtype, .rank = @intCast(dims.len), .shape = @splat(1), .begin = at.*, .end = 0 };
    var bytes = dtype.size();
    for (dims, 0..) |d, i| {
        e.shape[i] = d;
        bytes *= d;
    }
    at.* += bytes;
    e.end = at.*;
    return e;
}

test "Qwen4 EXLR8: both releases' header names, dtypes and shapes are what the family admits" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    // The releases' config.json is the published Qwen4-35B-A3B-FP8 one without its quantization_config.
    var root = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("../../../tests/fixtures/qwen4_fp8/config.json"), .{});
    try t.expect(root.object.orderedRemove("quantization_config"));
    var text: std.Io.Writer.Allocating = .init(mem);
    try std.json.Stringify.value(root, .{}, &text.writer);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text.written(), &p);
    defer c.deinit();
    const headers = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("fixtures/exlr8-qwen4-35b-headers.json"), .{});
    for ([_]weights.PackedPle{ .scaled_fp8, .bf16 }) |ple| {
        var map: st.Header = .empty;
        var at: usize = 0;
        for (headers.object.get("tensors").?.array.items) |row| {
            const r = row.array.items;
            const fp8 = std.mem.startsWith(u8, r[0].string, "ple-fp8:");
            if (fp8 and ple != .scaled_fp8) continue;
            const name = if (fp8) r[0].string[8..] else r[0].string;
            var dims: [3]usize = undefined;
            for (r[2].array.items, 0..) |d, i| dims[i] = @intCast(d.integer);
            const layers = r[3].array.items;
            const shards = std.mem.indexOf(u8, name, "{S}") != null;
            for (0..if (shards) c.ngram_parts else @max(layers.len, 1)) |i| {
                var n: [8]u8 = undefined;
                const tag = try std.fmt.bufPrint(&n, "{d}", .{if (shards) i else if (layers.len > 0) @as(usize, @intCast(layers[i].integer)) else 0});
                const full = try std.mem.replaceOwned(u8, mem, name, if (shards) "{S}" else "{L}", tag);
                try map.put(mem, full, entry(st.DType.parse(r[1].string).?, dims[0..r[2].array.items.len], &at));
            }
        }
        // The k2-k3-k4 sidecar: 128 BF16 shards of 1,250,028 rows by 128, under the names the opener gives them.
        if (ple == .bf16) for (0..128) |i| {
            const full = try std.fmt.allocPrint(mem, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{i});
            try map.put(mem, full, entry(.bf16, &.{ 1250028, 128 }, &at));
        };
        const stats = try weights.admit(a, &c, .conditional, map, &p);
        try t.expectEqual(ple, stats.packed_ple);
        // Every tensor binds but the 31 MTP ones, which the family leaves unread for TFQ checkpoints too.
        try t.expectEqual(map.count() - 31, stats.tensors);
    }
}

test "Qwen4 EXLR8: a release folder reads every tensor of a plain folder, byte for byte, with FP8 and BF16 PLE" {
    for ([_]weights.PackedPle{ .scaled_fp8, .bf16 }) |ple| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var p: cfg.Problem = .{};
        var c = try fixture.config(&p);
        defer c.deinit();
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const f = try fixture.folders(tmp, arena.allocator(), &c, ple);
        try t.expect(!release.is(t.io, f.plain) and release.is(t.io, f.release));
        var plain = try Reader.open(a, t.io, f.plain, &c, &p);
        defer plain.close();
        var rel = try Reader.open(a, t.io, f.release, &c, &p);
        defer rel.close();
        try t.expectEqual(plain.stats, rel.stats);
        try t.expectEqual(ple, rel.stats.packed_ple);
        try t.expectEqual(plain.header.count(), rel.header.count());
        for (plain.header.keys(), plain.header.values()) |name, e| {
            const r = rel.header.get(name) orelse return error.TestUnexpectedResult;
            try t.expect(r.dtype == e.dtype and std.mem.eql(usize, r.shape[0..r.rank], e.shape[0..e.rank]));
            try t.expectEqualSlices(u8, (try plain.get(name)).bytes, (try rel.get(name)).bytes);
        }
    }
}

fn refused(path: []const u8, c: *const cfg.Config, want: []const u8) !void {
    var p: cfg.Problem = .{};
    try t.expectError(error.UnsupportedQwen4, Reader.open(a, t.io, path, c, &p));
    try t.expectEqualStrings(want, p.name());
}

test "Qwen4 EXLR8: pads leave the index; any other content no card or FORMAT.md documents is refused by name" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try fixture.config(&p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const f = try fixture.folders(tmp, mem, &c, .bf16);
    const mtp = "release/dense/exlr8-mtp.safetensors";
    const one = [_]@import("reader_fixture.zig").Item{.{ .name = "__pad.0", .shape = .{ .rank = 1, .dims = .{ 2, 1, 1 } }, .bytes = &.{ 0, 0, 0, 0 }, .dtype = "BF16" }};
    try fixture.write(tmp, mtp, try image(mem, &one, fixture.meta));
    try refused(f.release, &c, "__pad.0");
    var u8s = one;
    u8s[0].name = "model.language_model.norm.fp8";
    u8s[0].dtype = "U8";
    u8s[0].shape.dims[0] = 4;
    try fixture.write(tmp, mtp, try image(mem, &u8s, fixture.meta));
    try refused(f.release, &c, "model.language_model.norm.fp8");
    try fixture.write(tmp, mtp, try image(mem, &.{}, "{\"format\":\"exlr8-v4\",\"matrices\":{}}"));
    try refused(f.release, &c, "exlr8-mtp.safetensors");
    try fixture.write(tmp, mtp, try image(mem, &.{}, "{\"format\":\"exlr8-v9\"}"));
    try refused(f.release, &c, "exlr8-mtp.safetensors");
    try fixture.write(tmp, mtp, try image(mem, &.{}, fixture.meta));
    var ok = try Reader.open(a, t.io, f.release, &c, &p);
    ok.close();
    try tmp.dir.deleteFile(t.io, "release/dense/exlr8-dense.safetensors");
    try refused(f.release, &c, "exlr8-dense.safetensors");
}

test "Qwen4 EXLR8: the g6ple-v1 sidecar must describe its table exactly" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try fixture.config(&p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const f = try fixture.folders(tmp, mem, &c, .bf16);
    const good = try tmp.dir.readFileAlloc(t.io, "release/" ++ fixture.sidecar, mem, .limited(1 << 16));
    const edits = [_][2][]const u8{ .{ "\"sharded\":true", "\"sharded\":true,\"extra\":1" }, .{ "g6ple-v1", "g6ple-v2" }, .{ "\"layer\":0", "\"layer\":1" }, .{ "\"dtype\":\"bf16\"", "\"dtype\":\"fp8\"" }, .{ "\"shards\":2", "\"shards\":1" } };
    for (edits) |e| {
        try fixture.write(tmp, "release/" ++ fixture.sidecar, try std.mem.replaceOwned(u8, mem, good, e[0], e[1]));
        try refused(f.release, &c, fixture.sidecar);
    }
    try fixture.write(tmp, "release/" ++ fixture.sidecar, good);
    const bin = try tmp.dir.readFileAlloc(t.io, "release/ple/exlr8-ple-L000.bin", mem, .limited(1 << 20));
    try fixture.write(tmp, "release/ple/exlr8-ple-L000.bin", bin[0 .. bin.len - 2]);
    try refused(f.release, &c, fixture.sidecar);
}

test "Qwen4 EXLR8: routed experts name the codebook the core cannot decode yet; units index layer, expert, proj, unit" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try fixture.config(&p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const f = try fixture.folders(tmp, mem, &c, .scaled_fp8);
    try t.expectError(error.UnsupportedQwen4, experts.open(a, t.io, f.release, null, &c, &p));
    try t.expectEqualStrings("experts/exlr8-layer-000", p.name());
    try tmp.dir.createDirPath(t.io, "release/experts");
    try fixture.write(tmp, "release/experts/exlr8-layer-000.index.safetensors", try image(mem, &.{}, fixture.meta));
    const books = [_][2][]const u8{ .{ "trellis.gate.mul1", "mul1" }, .{ "trellis.gate.pmcgx", "pmcgx" }, .{ "trellis.gate", "mcg" } };
    for (books) |b| {
        const one = [_]@import("reader_fixture.zig").Item{.{ .name = b[0], .shape = .{ .rank = 1, .dims = .{ 4, 1, 1 } }, .bytes = &.{ 1, 2, 3, 4 }, .dtype = "U8" }};
        try fixture.write(tmp, "release/experts/exlr8-layer-000.k2.safetensors", try image(mem, &one, fixture.meta));
        try fixture.write(tmp, "release/experts/exlr8-layer-000.k4.safetensors", try image(mem, &.{}, fixture.meta));
        try t.expectError(error.UnsupportedQwen4, experts.open(a, t.io, f.release, null, &c, &p));
        try t.expectEqualStrings(try std.fmt.allocPrint(mem, "EXLR8 routed experts: {s} trellis at hidden 16 (no core decoder yet)", .{b[1]}), p.name());
    }
    var table: [2 * 2 * 3 * 4]experts.Unit = undefined;
    for (&table, 0..) |*u, i| u.* = .{ .twice_k = @intCast(i), .codebook = "mul1" };
    const s: experts.Source = .{ .manifest = "k4", .bytes = 0, .experts = 2, .units = 4, .table = &table };
    try t.expectEqual(@as(u8, ((1 * 2 + 1) * 3 + 2) * 4 + 3), s.unit(1, 1, .down, 3).twice_k);
    try t.expectEqual(@as(u8, 4), s.unit(0, 0, .up, 0).twice_k);
}
