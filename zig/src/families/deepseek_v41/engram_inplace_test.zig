//! Compare the async in-place reader against real packed rows, without a model or GPU.
const std = @import("std");
const t = std.testing;
const linux = std.os.linux;
const er = @import("engram_rows.zig");
const ep = @import("engram_pack.zig");
const pk = @import("pack.zig");
const aio = @import("engram_io.zig").Aio;
const layers = [_]u32{ 1, 14 };
const total = 1600;

fn shard(dir: std.Io.Dir, name: []const u8, specs: []const pk.Spec) !void {
    const img = try pk.image(t.allocator, specs);
    defer t.allocator.free(img);
    const payload = img[img.len - total * (if (specs.len == 2) @as(usize, er.row_bytes) else specs[0].shape[1]) ..];
    // Nonzero finite values, varying per row and per column. Both scale and weight mutations change bf16.
    for (payload, 0..) |*byte, i| byte.* = @intCast(56 + (i *% 173 ^ (i >> 5) ^ (i >> 10)) % 8);
    try dir.writeFile(t.io, .{ .sub_path = name, .data = img });
}

fn release(dir: std.Io.Dir) !void {
    try shard(dir, "weights.safetensors", &.{.{ .name = "layers.1.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ total, 256 }, .fill = 0 }});
    try shard(dir, "scales.safetensors", &.{.{ .name = "layers.1.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ total, 8 }, .fill = 0 }});
    try shard(dir, "both.safetensors", &.{
        .{ .name = "layers.14.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ total, 256 }, .fill = 0 },
        .{ .name = "layers.14.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ total, 8 }, .fill = 0 },
    });
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"layers.1.engram.embed.weight":"weights.safetensors",
        \\"layers.1.engram.embed.scale":"scales.safetensors","layers.14.engram.embed.weight":"both.safetensors",
        \\"layers.14.engram.embed.scale":"both.safetensors","missing.weight":"absent.safetensors"}}
    });
}

const Path = enum { uring, native_aio, pool, serial };
fn readerPath(r: *er.Rows, path: Path) !bool {
    if (r.ring) |*g| g.deinit();
    r.ring = null;
    if (r.aio) |*a| a.deinit();
    r.aio = null;
    r.stopPool();
    switch (path) {
        .uring => r.ring = linux.IoUring.init(256, 0) catch |e| switch (e) {
            error.PermissionDenied, error.SystemOutdated => return false,
            else => return e,
        },
        .native_aio => r.aio = aio.init() catch |e| switch (e) {
            error.AioRefused => return false,
            else => return e,
        },
        .pool => try r.startPool(2),
        .serial => {},
    }
    return true;
}

test "engram in place: every rank row matches packed bf16 on every available reader path" {
    const a = t.allocator;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var dst = t.tmpDir(.{});
    defer dst.cleanup();
    try release(src.dir);
    const source = try src.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(source);
    const packed_dir = try dst.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(packed_dir);
    var p = try pk.Pack.open(a, t.io, source);
    defer p.deinit();
    try t.expectEqual(@as(u32, 1), p.missing);
    for (layers) |l| {
        const table = try ep.tableOf(&p, l);
        try t.expectEqual(l == 14, table.weight.file == table.scale.file);
        try t.expect(table.weight.start % er.sector != 0 and table.scale.start % er.sector != 0);
    }

    const spans_by_world = [_][2]ep.Span{
        .{ .{ .rank = 1, .world = 2, .lo = 541, .hi = total, .total = total }, .{ .rank = 1, .world = 2, .lo = 589, .hi = total, .total = total } },
        .{ .{ .rank = 2, .world = 4, .lo = 511, .hi = 1053, .total = total }, .{ .rank = 2, .world = 4, .lo = 513, .hi = 1083, .total = total } },
    };
    for (spans_by_world) |spans| {
        for (layers, spans) |l, sp| _ = try ep.pack(a, t.io, &p, dst.dir, l, sp, 61, null);
        for ([_]Path{ .uring, .native_aio, .pool, .serial }) |path| {
            const actual = try er.openInplace(a, &p, &layers, &spans, 4096);
            defer actual.close();
            if (!try readerPath(actual, path)) continue;
            const expected = try er.Rows.open(a, packed_dir, spans[0].rank, spans[0].world, &layers, 4096);
            defer expected.close();
            try t.expect(try readerPath(expected, path));
            for (spans, 0..) |sp, li| {
                var want: [64 * er.values]u16 = undefined;
                var got: [64 * er.values]u16 = undefined;
                var ids: [64]i64 = undefined;
                var r = sp.lo;
                while (r < sp.hi) {
                    const n: usize = @intCast(@min(ids.len, sp.hi - r));
                    for (ids[0..n], 0..) |*id, k| id.* = @intCast(r + k);
                    // Exercise both in-flight prefetch and demand submission.
                    if (r == sp.lo) try actual.issue(li, ids[0..n]);
                    try actual.rows(li, ids[0..n], er.values, got[0 .. n * er.values]);
                    try expected.rows(li, ids[0..n], er.values, want[0 .. n * er.values]);
                    try t.expectEqualSlices(u16, want[0 .. n * er.values], got[0 .. n * er.values]);
                    r += n;
                }
                const hits = actual.stats.hits;
                const reads = actual.stats.reads;
                try actual.rows(li, &.{ @intCast(sp.hi - 1), @intCast(sp.lo) }, er.values, got[0 .. 2 * er.values]);
                try t.expectEqual(hits + 2, actual.stats.hits);
                try t.expectEqual(reads, actual.stats.reads);
                for ([_]i64{ @as(i64, @intCast(sp.lo)) - 1, @intCast(sp.hi) }) |outside| {
                    try t.expectError(error.EngramRowOutsideShard, actual.rows(li, &.{outside}, er.values, got[0..er.values]));
                    try t.expectError(error.EngramRowOutsideShard, expected.rows(li, &.{outside}, er.values, got[0..er.values]));
                }
            }
            try t.expectEqual(2 * expected.stats.reads, actual.stats.reads);
        }
    }
}

test "engram in place: reject an allocated-data gap only when inside the rank span" {
    const a = t.allocator;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    try release(src.dir);
    const source = try src.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(source);
    const f = try src.dir.openFile(t.io, "weights.safetensors", .{ .mode = .read_write });
    defer f.close(t.io);
    try t.expectEqual(linux.E.SUCCESS, linux.errno(linux.fallocate(f.handle, linux.FALLOC.FL_PUNCH_HOLE | linux.FALLOC.FL_KEEP_SIZE, 8192, 4096)));
    var p = try pk.Pack.open(a, t.io, source);
    defer p.deinit();
    const outside: ep.Span = .{ .rank = 1, .world = 2, .lo = 80, .hi = 120, .total = total };
    const ok = try er.openInplace(a, &p, &.{1}, &.{outside}, 4096);
    defer ok.close();
    const inside: ep.Span = .{ .rank = 0, .world = 2, .lo = 0, .hi = 80, .total = total };
    try t.expectError(error.EngramSourceHole, er.openInplace(a, &p, &.{1}, &.{inside}, 4096));
    const empty: ep.Span = .{ .rank = 3, .world = 4, .lo = 39, .hi = 39, .total = total };
    const no_rows = try er.openInplace(a, &p, &.{1}, &.{empty}, 4096);
    defer no_rows.close();
}

test "engram in place: verifier accepts release and packed rows but detects either packed byte mutation" {
    const a = t.allocator;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var dst = t.tmpDir(.{});
    defer dst.cleanup();
    try release(src.dir);
    const source = try src.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(source);
    const packed_dir = try dst.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(packed_dir);
    var p = try pk.Pack.open(a, t.io, source);
    defer p.deinit();
    const sp: ep.Span = .{ .rank = 1, .world = 4, .lo = 500, .hi = 1100, .total = total };
    _ = try ep.pack(a, t.io, &p, dst.dir, 1, sp, 64, null);
    for ([_]?[]const u8{ null, packed_dir }) |dir| {
        const good = try ep.verifyInplace(a, t.io, &p, dir, &.{1}, &.{sp}, 17, 3);
        try t.expectEqual(@as(u64, 0), good.bad);
        try t.expect(good.rows > 19 and good.reads > 0 and good.bytes > 0);
    }
    var nb: [64]u8 = undefined;
    const f = try dst.dir.openFile(t.io, try ep.shardName(&nb, 1, sp), .{ .mode = .read_write });
    defer f.close(t.io);
    // Last row must be checked even with no random samples. Restore the byte between mutations.
    for ([_]u64{ 0, er.values }) |offset| {
        const at = er.header_bytes + (sp.hi - sp.lo - 1) * er.row_bytes + offset;
        var byte: [1]u8 = undefined;
        try t.expectEqual(@as(usize, 1), try f.readPositionalAll(t.io, &byte, at));
        try f.writePositionalAll(t.io, &.{byte[0] ^ 1}, at);
        const bad = try ep.verifyInplace(a, t.io, &p, packed_dir, &.{1}, &.{sp}, 0, 3);
        try t.expectEqual(@as(u64, 1), bad.bad);
        try f.writePositionalAll(t.io, &byte, at);
    }
}
