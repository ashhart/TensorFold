//! Real mapped Reader, placement and both lookup APIs qualify the paired pack, including hostile sidecars.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const Placed = @import("device_weights.zig").Placed;
const Recording = @import("exl3_checkpoint_test.zig").Recording;
const fixture = @import("exl3_ngram_fixture.zig");
const image = @import("reader_fixture.zig");
const a = std.testing.allocator;

fn equalRows(pair: fixture.Pair, placed: anytype, p: *cfg.Problem) !void {
    var row: [fixture.width]u16 = undefined;
    for (0..pair.rows) |id| {
        try placed.lookup(fixture.table, id, &row, p);
        try std.testing.expectEqualSlices(u16, pair.expected[id * row.len ..][0..row.len], &row);
        var nonzero: usize = 0;
        for (row) |v| {
            const value: f32 = @bitCast(@as(u32, v) << 16);
            try std.testing.expect(std.math.isFinite(value));
            nonzero += @intFromBool(value != 0);
        }
        try std.testing.expect(nonzero > 0);
    }
    var ids: [88]usize = undefined;
    for (&ids, 0..) |*v, i| v.* = i;
    var batch: [88 * fixture.width]u16 = undefined;
    try placed.lookupPleBatch(fixture.table, &ids, pair.rows / fixture.heads, fixture.heads, fixture.width, &batch, p);
    try std.testing.expectEqualSlices(u16, pair.expected, &batch);
    try std.testing.expectError(if (placed.reader.stats.packed_ple == .exl3) error.UnsupportedQwen4 else error.Qwen4LookupShape, placed.lookup(fixture.table, pair.rows, &row, p));
}

test "Qwen4 EXL3 K4 paired fixture: every real scalar and batch BF16 row; K8 and inline controls" {
    pairs() catch |err| {
        std.debug.print("K4 actual Reader/lookup fixture: {s}\n", .{@errorName(err)});
        return err;
    };
}
fn pairs() !void {
    const io = std.testing.io;
    for ([_]u8{ 4, 8 }) |k| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const mem = arena.allocator();
        const pair = try fixture.make(mem, k);
        try std.testing.expectEqualSlices(usize, &.{ 17, 19, 23, 29 }, pair.sizes);
        try std.testing.expectEqualSlices(usize, &.{ 0, 17, 36, 59 }, pair.offsets);
        try std.testing.expectEqual(@as(usize, 88), pair.rows);
        try std.testing.expectEqual(@as(usize, 22), pair.shard_rows);
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, pair.config, &p);
        defer c.deinit();
        for ([_]bool{ true, false }) |encoded| {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(io, ".", mem);
            try pair.write(tmp.dir, io, mem, encoded);
            var reader = try Reader.openMaps(a, io, dir, &c, .safetensors, false, &p);
            defer reader.close();
            try std.testing.expectEqual(@as(u8, if (encoded) k else 8), reader.ngram_k);
            try std.testing.expectEqual(@as(@import("weights.zig").PackedPle, if (encoded) .exl3 else .bf16), reader.stats.packed_ple);
            if (encoded) {
                const shard = try reader.get(fixture.table ++ ".shard_0.trellis");
                try std.testing.expectEqual(@as(usize, if (k == 4) 66 else 130), shard.bytes.len / pair.shard_rows);
            }
            var backend: Recording = .{};
            {
                var placed = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &p);
                defer placed.close() catch {};
                try equalRows(pair, &placed, &p);
            }
            try std.testing.expectEqual(@as(usize, 0), backend.live);
            // EXL3 sidecar checkpoints remain eager; inline BF16 PLE allows lazy maps.
            if (encoded) {
                try std.testing.expectError(error.UnsupportedQwen4, Reader.openMaps(a, io, dir, &c, .safetensors, true, &p));
            } else if (@import("core").safetensors.File.Lazy.supported) {
                var lazy_r = try Reader.openMaps(a, io, dir, &c, .safetensors, true, &p);
                defer lazy_r.close();
                try std.testing.expect(lazy_r.lazy);
            } else {
                try std.testing.expectError(error.LazyMapsUnsupported, Reader.openMaps(a, io, dir, &c, .safetensors, true, &p));
            }
        }
        // Regenerate from scratch: no state, clock or random seed may affect either model or sidecar bytes.
        const repeated = try fixture.make(mem, k);
        try std.testing.expectEqualSlices(u8, try pair.sidecar(mem, pair.encoded, null), try repeated.sidecar(mem, repeated.encoded, null));
        try std.testing.expectEqualSlices(u8, try image.image(mem, pair.common, null), try image.image(mem, repeated.common, null));
        try std.testing.expectEqualSlices(u16, pair.expected, repeated.expected);
    }
}

test "Qwen4 EXL3 K4 paired fixture: malformed sidecar metadata and geometry refuse before placement" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const pair = try fixture.make(mem, 4);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", mem);
    try pair.write(tmp.dir, io, mem, true);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, pair.config, &p);
    defer c.deinit();
    const good = try pair.metadata(mem);
    for ([_]struct { from: []const u8, to: []const u8 }{
        .{ .from = "exl3_ngram_trellis", .to = "other" },
        .{ .from = "\"version\":\"1\"", .to = "\"version\":\"2\"" },
        .{ .from = "mul1", .to = "other" },
        .{ .from = "128", .to = "64" },
        .{ .from = "\"K\":\"4\"", .to = "\"K\":\"3\"" },
        .{ .from = "\"K\":\"4\"", .to = "\"K\":\"04\"" },
        .{ .from = "\"K\":\"4\"", .to = "\"K\":4" },
    }) |bad| {
        const meta = try std.mem.replaceOwned(u8, mem, good, bad.from, bad.to);
        try refuse(tmp.dir, dir, &c, try pair.sidecar(mem, pair.encoded, meta));
    }
    try refuse(tmp.dir, dir, &c, try pair.sidecar(mem, pair.encoded, "{}"));
    for (0..6) |fault| {
        var items = try mem.dupe(image.Item, pair.encoded);
        for (items) |*v| {
            if (std.mem.endsWith(u8, v.name, "shard_0.trellis")) switch (fault) {
                0 => {
                    v.shape.dims[1] -= 1;
                    v.bytes = v.bytes[0 .. v.shape.dims[0] * v.shape.dims[1] * 2];
                },
                1 => v.dtype = "F16",
                2 => {
                    v.shape.dims[0] -= 1;
                    v.bytes = v.bytes[0 .. v.shape.dims[0] * v.shape.dims[1] * 2];
                },
                else => {},
            };
            if (fault == 3 and std.mem.endsWith(u8, v.name, "head_bias")) {
                v.shape.dims[0] -= 1;
                v.bytes = v.bytes[0 .. v.shape.dims[0] * fixture.width * 2];
            }
            if (fault == 4 and std.mem.endsWith(u8, v.name, "head_offsets")) {
                const bytes = try mem.dupe(u8, v.bytes);
                std.mem.writeInt(i64, bytes[8..16], 18, .little);
                v.bytes = bytes;
            }
        }
        if (fault == 5) items = items[0 .. items.len - 1];
        try refuse(tmp.dir, dir, &c, try pair.sidecar(mem, items, null));
    }
}
fn refuse(dir: std.Io.Dir, path: []const u8, c: *const cfg.Config, bytes: []const u8) !void {
    try dir.writeFile(std.testing.io, .{ .sub_path = "ngram_embedding.safetensors", .data = bytes });
    var p: cfg.Problem = .{};
    try std.testing.expectError(error.UnsupportedQwen4, Reader.openMaps(a, std.testing.io, path, c, .safetensors, false, &p));
    try std.testing.expect(p.name().len > 0);
}
