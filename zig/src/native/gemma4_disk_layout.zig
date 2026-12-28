const std = @import("std");

pub fn append(comptime cfg: type, geo: anytype, at: u32, out: anytype, a: std.mem.Allocator) !u64 {
    if (at == 0) return error.InvalidPosition;
    var bytes: u64 = 0;
    for (0..geo.cacheLayers()) |i| { // the owners, in snapshot.pieces' order: a shared layer holds nothing of its own
        const width: u32 = @intCast(cfg.headDim(i) * 2);
        const global = cfg.global(i);
        const count: u64 = if (global) at else @min(at, cfg.window);
        const n = width * count;
        // Sliding snapshots are chronological, so only global heads use position-addressed block sharing.
        for (0..2 * geo.kvHeads(i)) |_| {
            try out.append(a, .{ .bytes = n, .row = if (global) width else 0 });
            bytes = try std.math.add(u64, bytes, n);
        }
    }
    return bytes;
}

pub fn check(total: u64, ranges: anytype, len: usize) !void {
    var used: u64 = 0;
    for (ranges) |range| {
        if (range.off > total or range.len > total - range.off) return error.SnapshotSize;
        if ((range.off | range.len) & 3 != 0) return error.UnalignedStateRange;
        used = std.math.add(u64, used, range.len) catch return error.SnapshotSize;
    }
    if (used != len) return error.SnapshotSize;
}

test "Gemma disk: each global head is shared and wrapped tails stay chronological" {
    const Example = struct {
        const window = 8;
        layers: usize = 2,
        fn headDim(i: usize) usize {
            return if (i == 0) 128 else 256;
        }
        fn global(i: usize) bool {
            return i == 1;
        }
        fn kvHeads(_: @This(), i: usize) usize {
            return if (i == 0) 2 else 1;
        }
        fn cacheLayers(e: @This()) usize {
            return e.layers;
        }
    };
    const Part = struct { bytes: u64, row: u32 };
    const t = std.testing;
    var parts: std.ArrayList(Part) = .empty;
    defer parts.deinit(t.allocator);
    try t.expectError(error.InvalidPosition, append(Example, Example{}, 0, &parts, t.allocator));
    for ([_]u32{ 1, 7, 8, 9, 257, 65536 }) |at| {
        parts.clearRetainingCapacity();
        const total = try append(Example, Example{}, at, &parts, t.allocator);
        try t.expectEqual(6, parts.items.len);
        try t.expectEqual(1024 * (@as(u64, at) + @min(at, 8)), total);
        for (parts.items[0..4]) |part| try t.expectEqual(0, part.row);
        for (parts.items[4..]) |part| try t.expectEqual(512, part.row);
    }
}

test "Gemma disk: an E-series state counts its owning layers only, as snapshot.bytes does" {
    const Example = struct {
        const window = 8;
        layers: usize = 4,
        fn headDim(i: usize) usize {
            return if (i % 2 == 1) 256 else 128;
        }
        fn global(i: usize) bool {
            return i % 2 == 1;
        }
        fn kvHeads(_: @This(), _: usize) usize {
            return 1;
        }
        fn cacheLayers(_: @This()) usize {
            return 2; // layers 2 and 3 read layers 0 and 1
        }
    };
    const Part = struct { bytes: u64, row: u32 };
    const t = std.testing;
    var parts: std.ArrayList(Part) = .empty;
    defer parts.deinit(t.allocator);
    for ([_]u32{ 1, 9, 600 }) |at| {
        parts.clearRetainingCapacity();
        const total = try append(Example, Example{}, at, &parts, t.allocator);
        try t.expectEqual(4, parts.items.len);
        try t.expectEqual(2 * 256 * @as(u64, @min(at, 8)) + 2 * 512 * @as(u64, at), total);
    }
}

test "Gemma disk: refuse range overflow and partial blits before encoding" {
    const R = struct { off: u64, len: u64 };
    const t = std.testing;
    try check(32, &[_]R{ .{ .off = 28, .len = 4 }, .{ .off = 0, .len = 12 } }, 16);
    try t.expectError(error.SnapshotSize, check(32, &[_]R{.{ .off = 31, .len = 4 }}, 4));
    try t.expectError(error.SnapshotSize, check(32, &[_]R{.{ .off = 0, .len = 4 }}, 3));
    try t.expectError(error.SnapshotSize, check(32, &[_]R{.{ .off = std.math.maxInt(u64), .len = 4 }}, 4));
    try t.expectError(error.UnalignedStateRange, check(32, &[_]R{.{ .off = 1, .len = 8 }}, 8));
}
