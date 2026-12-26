//! The exact skip against exhaustive scans, on index keys read from a stream's own pages.
const std = @import("std");
const image = @import("../rows_image.zig");
const index_rows = @import("../index_rows.zig");
const mixers = @import("token_mixers.zig");
const rig = @import("mixer_rig.zig");
const skip = mixers.skip;
const StateMap = mixers.state.StateMap;
const Rig = rig.Rig;
const index = rig.index;
const put = rig.put;
const gpa = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

test "fluid mixers: an index score is the device kernels' own, bit for bit" {
    var prng = std.Random.DefaultPrng.init(6);
    const rnd = prng.random();
    const dim = index_rows.dim;
    const rows = 64; // some have three positive heads, so the order the heads join in shows in the bits
    var q: [3 * dim]u16 = undefined;
    var k: [rows * dim]u16 = undefined;
    for (&q) |*v| v.* = rig.bf16(rnd.floatNorm(f32));
    for (&k) |*v| v.* = rig.bf16(rnd.floatNorm(f32));
    var want: [rows]f32 = undefined;
    index_rows.scores(&q, 3, &k, dim, 0, 0.3, .q_unrounded, &want);
    var wide: [(3 + rows) * dim]f32 = undefined;
    for (wide[0 .. 3 * dim], q) |*w, v| w.* = @bitCast(@as(u32, v) << 16);
    for (wide[3 * dim ..], k) |*w, v| w.* = @bitCast(@as(u32, v) << 16);
    for (want, 0..) |w, i| {
        const got = skip.score(.{ .q = wide[0 .. 3 * dim], .heads = 3, .scale = 0.3 }, wide[(3 + i) * dim ..][0..dim]);
        try expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(got)));
    }
    const weights = [_]f32{ 0.5, -4 };
    const x: skip.Query = .{ .q = &.{ 2, -3 }, .heads = 2, .weights = &weights, .scale = 0.25 };
    try expectEqual(@as(f32, 0.25), skip.score(x, &.{1})); // heads 2 and -3: 0.5 x 2, and relu cuts the second
    try expectEqual(@as(f32, -3), skip.score(x, &.{-1})); // heads -2 and 3: the first cut, then -4 x 3
    try expect(std.math.isNan(skip.score(x, &.{std.math.nan(f32)})));
}

/// The picks of scoring every row, by the device rule's own sort.
fn exhaustive(keys: skip.Keys, x: skip.Query, k: usize, out: []i32) !usize {
    const all = try gpa.alloc(f32, keys.stream.length);
    defer gpa.free(all);
    var row: [index.dim]f32 = undefined;
    for (all, 0..) |*v, at| {
        keys.read(at, &row);
        v.* = skip.score(x, &row);
    }
    return index_rows.topk(gpa, all, k, .exact, out);
}

test "fluid mixers: the skip picks what an exhaustive scan picks, through ties, NaN, overflow and negative weights" {
    var skipped: usize = 0;
    for (0..48) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        var r = try Rig.init(gpa, rig.indexed, 6); // a block of 4 crosses pages of 6
        defer r.deinit();
        var s = try r.open(62);
        defer r.close(&s);
        const keys = try r.plant(&s, rnd, 62); // the last block stays open
        switch (seed % 4) {
            1 => for ([_]u32{ 9, 26, 43, 61 }) |at| {
                for (0..index.dim) |i| put(keys, at, i, 6); // one key in four blocks: all tie
            },
            2 => {
                put(keys, 30, 1, std.math.nan(f32));
                put(keys, 45, 2, std.math.inf(f32));
            },
            3 => put(keys, 37, 0, 3e38),
            else => {},
        }
        var z: skip.Summaries = .{ .index = index };
        defer z.deinit(gpa);
        try z.seal(gpa, keys);
        try expectEqual(@as(usize, 15), z.sealed.items.len);

        var q: [3 * index.dim]f32 = undefined;
        for (&q) |*v| v.* = rnd.floatNorm(f32);
        var weights: [3]f32 = undefined;
        for (&weights) |*w| w.* = if (seed % 3 == 1) rnd.float(f32) else rnd.floatNorm(f32);
        const x: skip.Query = .{ .q = &q, .heads = 3, .weights = if (seed % 3 == 0) null else &weights, .scale = 0.5 };
        var row: [index.dim]f32 = undefined;
        for (z.sealed.items, 0..) |block, b| {
            const most = skip.upper(x, block);
            try expect(skip.upper(.{ .q = &q, .heads = 3, .scale = -1 }, block) == std.math.inf(f32)); // no bound
            for (0..index.block) |i| {
                keys.read(b * index.block + i, &row);
                const got = skip.score(x, &row);
                try expect(if (std.math.isNan(got)) most == std.math.inf(f32) else got <= most);
            }
        }
        for ([_]usize{ 1, 5, 17, 70 }) |k| {
            const got = try z.select(gpa, keys, x, k);
            defer gpa.free(got.rows);
            var want: [70]i32 = undefined;
            const n = try exhaustive(keys, x, k, &want);
            try expectEqual(n, got.rows.len);
            for (want[0..n], got.rows) |a, b| try expectEqual(a, @as(i32, @intCast(b)));
            skipped += got.skipped;
        }
    }
    try expect(skipped > 100); // so the parity above is not that of a scan which never skipped
}

test "fluid mixers: a summary that outlives its rows loses a pick, which is why only committed rows seal one" {
    var r = try Rig.init(gpa, rig.indexed, 8);
    defer r.deinit();
    var s = try r.open(12);
    defer r.close(&s);
    var prng = std.Random.DefaultPrng.init(1);
    const keys = try r.plant(&s, prng.random(), 12);
    for (0..12) |at| put(keys, @intCast(at), 0, if (at < 4) 5 else 1);
    const x: skip.Query = .{ .q = &.{ 1, 0, 0, 0 }, .heads = 1 };
    var stale: skip.Summaries = .{ .index = index };
    defer stale.deinit(gpa);
    try stale.seal(gpa, keys);
    for (4..8) |at| put(keys, @intCast(at), 0, 9); // a planted fault: rows change under a sealed block
    const lost = try stale.select(gpa, keys, x, 2);
    defer gpa.free(lost.rows);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, lost.rows);
    var fresh: skip.Summaries = .{ .index = index };
    defer fresh.deinit(gpa);
    try fresh.seal(gpa, keys);
    const right = try fresh.select(gpa, keys, x, 2);
    defer gpa.free(right.rows);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, right.rows);
    try expectError(error.BadQuery, fresh.select(gpa, keys, x, 0));
    try expectError(error.BadQuery, fresh.select(gpa, keys, .{ .q = x.q, .heads = 3 }, 2));
}

test "fluid mixers: summaries sealed between windows are those a thawed stream seals again" {
    var r = try Rig.init(gpa, rig.indexed, 8);
    defer r.deinit();
    var s = try r.open(40);
    defer r.close(&s);
    const strip = r.m.find(.index_key, 1).?;
    try expectEqual(@as(?usize, null), r.m.find(.index_key, 2));
    var running: skip.Summaries = .{ .index = index };
    defer running.deinit(gpa);
    const path = [_]u32{ 0, 1, 2, 3 };
    for (0..9) |round| { // each window drafts 5 rows and keeps 0 to 4 of them
        const lead: u32 = @intCast(round);
        try r.verify(&s, &.{ lead, 31, 32, 33, 34 }, &.{ null, 0, 1, 2, 3 }, path[0 .. round % 5]);
        try running.seal(gpa, .{ .map = &r.m, .mem = r.mem(), .stream = &s, .strip = strip });
    }
    try expectEqual(@as(u32, 16), s.length);
    const kept = try r.kept(&s);
    defer gpa.free(kept);
    var t = try r.open(16);
    defer r.close(&t);
    try r.m.thaw(r.mem(), &t, s.length, kept);
    var again: skip.Summaries = .{ .index = index };
    defer again.deinit(gpa);
    try again.seal(gpa, .{ .map = &r.m, .mem = r.mem(), .stream = &t, .strip = strip });
    try expectEqual(@as(usize, 4), running.sealed.items.len);
    try expectEqual(running.sealed.items.len, again.sealed.items.len);
    var bytes: u64 = 0;
    for (running.sealed.items, again.sealed.items) |a, b| {
        try std.testing.expectEqualSlices(f64, a.storage, b.storage);
        try expectEqual(a.radius_up, b.radius_up);
        bytes += a.storage.len * @sizeOf(f64);
    }
    try expectEqual(running.size(s.length), bytes);
}

fn allocations(a: std.mem.Allocator, keys: skip.Keys) !void {
    var m = try StateMap.init(a, rig.stacks[4], 4);
    defer m.deinit(a);
    var parts: std.ArrayList(image.Part) = .empty;
    defer parts.deinit(a);
    try m.parts(9, &parts, a);
    var z: skip.Summaries = .{ .index = index };
    defer z.deinit(a);
    try z.seal(a, keys);
    const got = try z.select(a, keys, .{ .q = &.{ 1, 0, 0, 0 }, .heads = 1 }, 3);
    a.free(got.rows);
}

test "fluid mixers: every allocation failure is reported and leaks nothing" {
    var r = try Rig.init(gpa, rig.indexed, 8);
    defer r.deinit();
    var s = try r.open(10);
    defer r.close(&s);
    var prng = std.Random.DefaultPrng.init(2);
    const keys = try r.plant(&s, prng.random(), 10);
    try std.testing.checkAllAllocationFailures(gpa, allocations, .{keys});
}
