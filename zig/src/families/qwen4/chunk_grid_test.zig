//! Absolute tile ends at any resume offset, caps and marks, and a context-free chunk-grid footprint.
const std = @import("std");
const grid = @import("chunk_grid.zig");
const t = std.testing;
const a = t.allocator;

test "Qwen4 chunk grid: tiles are whole 128-row quanta within the window, or the window itself" {
    try t.expectEqual(@as(usize, 8192), grid.tileFor(8192));
    try t.expectEqual(@as(usize, 2048), grid.tileFor(2048));
    try t.expectEqual(@as(usize, 1024), grid.tileFor(1100));
    try t.expectEqual(@as(usize, 128), grid.tileFor(200));
    try t.expectEqual(@as(usize, 16), grid.tileFor(16));
    try t.expectEqual(@as(usize, 1), grid.tileFor(0));
    for ([_]usize{ 128, 256, 300, 4096, 5000, 8192 }) |w| {
        const tile = grid.tileFor(w);
        try t.expect(tile <= w and tile % grid.quantum == 0 and w - tile < grid.quantum);
    }
}

test "Qwen4 chunk grid: uncapped forwards end on absolute tile multiples whatever the resume offset" {
    const tile = 2048;
    for ([_]usize{ 0, 1, 300, 2047, 2048, 2049, 5000 }) |start| {
        const ends = try grid.schedule(a, tile, start, 65536 + 77, 0, &.{});
        defer a.free(ends);
        for (ends[0 .. ends.len - 1]) |e| try t.expectEqual(@as(usize, 0), e % tile);
        try t.expectEqual(@as(usize, 65536 + 77), ends[ends.len - 1]);
        try t.expect(ends[0] - start <= tile);
        // from the first grid point on, every resume offset shares the cold prompt's cadence
        const cold = try grid.schedule(a, tile, 0, 65536 + 77, 0, &.{});
        defer a.free(cold);
        const tail = std.mem.indexOfScalar(usize, cold, ends[0]).?;
        try t.expectEqualSlices(usize, cold[tail..], ends);
    }
}

test "Qwen4 chunk grid: a mark cuts once and the next forward returns to the grid" {
    const ends = try grid.schedule(a, 1024, 0, 5000, 0, &.{ 1500, 3072 });
    defer a.free(ends);
    try t.expectEqualSlices(usize, &.{ 1024, 1500, 2048, 3072, 4096, 5000 }, ends);
    // marks at or before the filled position never cut again
    try t.expectEqual(@as(usize, 2048), grid.end(1024, 1500, 5000, 0, 1500));
    try t.expectEqual(@as(?usize, 3072), grid.firstAfter(&.{ 1500, 3072 }, 1500));
    try t.expectEqual(@as(?usize, null), grid.firstAfter(&.{ 1500, 3072 }, 3072));
}

test "Qwen4 chunk grid: a lane-host cap is honored and snapped to the quantum grid" {
    for ([_]usize{ 256, 512, 1024, 2048 }) |cap| {
        for ([_]usize{ 0, 77, 1000 }) |start| {
            const ends = try grid.schedule(a, 4096, start, 20000, cap, &.{});
            defer a.free(ends);
            try t.expect(grid.widest(start, ends) <= cap);
            for (ends[0 .. ends.len - 1]) |e| try t.expectEqual(@as(usize, 0), e % grid.quantum);
        }
    }
    // snap a capped forward to the quantum grid only when that still makes progress
    try t.expectEqual(@as(usize, 128), grid.end(4096, 100, 20000, 40, null));
    try t.expectEqual(@as(usize, 170), grid.end(4096, 130, 20000, 40, null));
    try t.expectEqual(@as(usize, 256), grid.end(4096, 130, 20000, 200, null));
}

test "Qwen4 chunk grid: the widest forward is one tile at any context, so the working set never grows" {
    const tile = 1024;
    var context: usize = 1024;
    while (context <= 65536) : (context *= 2) {
        for ([_]usize{ 0, 333 }) |start| {
            const ends = try grid.schedule(a, tile, start, context + 5, 0, &.{});
            defer a.free(ends);
            const widest = grid.widest(start, ends);
            try t.expect(widest <= tile and (widest == tile or context + 5 < start + 2 * tile));
            try t.expectEqual(std.math.divCeil(usize, context + 5, tile) catch unreachable, ends.len + start / tile);
        }
    }
}

test "Qwen4 chunk grid: the switch is exact 0/1, off when unset, and refuses blank" {
    const e = @import("sys").environment;
    try t.expect(!e.rule(grid.env_name).blank_default);
    try t.expectEqual(false, try e.value(bool, grid.env_name, null, false));
    try t.expectEqual(false, try e.value(bool, grid.env_name, "0", false));
    try t.expectEqual(true, try e.value(bool, grid.env_name, "1", false));
    for ([_][]const u8{ "", " ", "2", "true", "on", " 1", "1 ", "01" }) |raw|
        try t.expectError(error.InvalidEnvironment, e.value(bool, grid.env_name, raw, false));
}

test "Qwen4 chunk grid: the switch alone pins the per-row prompt kernels, and only when it is 1" {
    const env = @import("sys").env;
    const invariant = @import("prefill_invariant.zig");
    defer _ = env.unsetenv(grid.env_name);
    _ = env.unsetenv(invariant.env_name);
    const Pipe = struct {
        released: *usize,
        pub fn deinit(p: *@This()) void {
            p.released.* += 1;
        }
    };
    const Attention = struct { flash_nax: ?Pipe, sparse_nax: ?Pipe, idx_scores_nax: ?Pipe };
    const Gpu = struct { attention: ?Attention, gdn: ?struct { chunk_nax: ?Pipe } };
    for ([_]struct { raw: ?[*:0]const u8, pinned: usize }{ .{ .raw = null, .pinned = 0 }, .{ .raw = "0", .pinned = 0 }, .{ .raw = "1", .pinned = 4 } }) |c| {
        try t.expectEqual(@as(c_int, 0), if (c.raw) |v| env.setenv(grid.env_name, v, 1) else env.unsetenv(grid.env_name));
        var released: usize = 0;
        const p: Pipe = .{ .released = &released };
        var gpu: Gpu = .{ .attention = .{ .flash_nax = p, .sparse_nax = p, .idx_scores_nax = p }, .gdn = .{ .chunk_nax = p } };
        try t.expectEqual(c.pinned > 0, try invariant.requested());
        try invariant.apply(&gpu);
        try t.expectEqual(c.pinned, released);
    }
    try t.expectEqual(@as(c_int, 0), env.setenv(grid.env_name, "yes", 1));
    try t.expectError(error.InvalidEnvironment, invariant.requested());
}
