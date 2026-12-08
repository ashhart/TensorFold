//! The arena's read-ahead thread: one for the arena's life, and a reader's own read-ahead reader and batch.
const std = @import("std");
const arena = @import("arena.zig");
const park = @import("park.zig");

/// The file, and the bytes each of a reader's two faces read from it; the first read-ahead read can be held.
const Counted = struct {
    data: [6 * 36]u8 = pattern(),
    hold: bool = false,
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    demand_bytes: std.atomic.Value(usize) = .init(0),
    ahead_bytes: std.atomic.Value(usize) = .init(0),
    fn pattern() [6 * 36]u8 {
        var out: [6 * 36]u8 = undefined;
        for (&out, 0..) |*v, i| v.* = @truncate(i * 7 + 1);
        return out;
    }
};

/// A reader with a second face for the read-ahead thread, which takes four experts at once.
const Pooled = struct {
    pub const ahead_batch = 4;
    of: *Counted,
    ahead: bool = false,
    pub fn forAhead(p: Pooled) Pooled {
        return .{ .of = p.of, .ahead = true };
    }
    pub fn fileSize(p: Pooled, _: usize) !u64 {
        return p.of.data.len;
    }
    pub fn readAt(p: Pooled, _: usize, dst: []u8, at: u64) !usize {
        if (p.ahead and p.of.hold and !p.of.entered.swap(true, .acq_rel)) {
            while (!p.of.release.load(.acquire)) std.Thread.yield() catch {};
        }
        @memcpy(dst, p.of.data[@intCast(at)..][0..dst.len]);
        _ = (if (p.ahead) &p.of.ahead_bytes else &p.of.demand_bytes).fetchAdd(dst.len, .monotonic);
        return dst.len;
    }
};
const A = arena.Arena(Pooled);

fn experts() [6]arena.Expert {
    var out: [6]arena.Expert = undefined;
    for (&out, 0..) |*expert, e| {
        for (expert, 0..) |*span, j| span.* = .{ .file = 0, .offset = e * 36 + j * 4, .length = 4 };
    }
    return out;
}

/// Waits until the thread has left the last read of the forecast it was handed, so a join cancels none of them.
fn readThrough(s: anytype) void {
    while (s.finished.load(.acquire) < s.ahead_count) std.Thread.yield() catch {};
}

fn expectStored(s: *A, source: *const Counted, slabs: [9][]u8, key: usize) !void {
    const at: usize = @intCast(s.clock.map[key]);
    for (slabs, 0..) |slab, j| try std.testing.expectEqualSlices(u8, source.data[key * 36 + j * 4 ..][0..4], slab[at * 4 ..][0..4]);
}

test "FSR arena: one read-ahead thread serves every forecast through the reader's forAhead and ends with the arena" {
    if (comptime !park.supported) return error.SkipZigTest;
    var source: Counted = .{};
    const ex = experts();
    var memory: [9][6 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try A.init(std.testing.allocator, .{ .of = &source }, &ex, @splat(4), slabs);
    defer s.deinit();
    try std.testing.expect(!s.source.ahead and s.ahead_source.ahead);
    try s.demand(&.{0});
    try std.testing.expect(s.worker == null); // demand alone starts no thread
    try s.forecast(&.{1});
    const thread = s.worker.?.getHandle();
    readThrough(&s);
    try s.join();
    try std.testing.expect(!s.active and !s.readingAhead());
    for (2..6) |key| {
        try s.forecast(&.{key});
        try std.testing.expect(s.active);
        readThrough(&s);
        try s.join();
        try std.testing.expectEqual(thread, s.worker.?.getHandle());
    }
    try std.testing.expectEqual(@as(u64, 5), s.worker_joins);
    for (0..6) |key| try expectStored(&s, &source, slabs, key);
    try std.testing.expectEqual(@as(usize, 36), source.demand_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 5 * 36), source.ahead_bytes.load(.monotonic));
    // a forecast of residents hands the sleeping thread nothing
    try s.forecast(&.{ 1, 2 });
    try std.testing.expect(!s.active);
    try s.demand(&.{ 1, 2, 3, 4, 5 });
    try std.testing.expectEqual(@as(usize, 36), source.demand_bytes.load(.monotonic));
}

test "FSR arena: the reader's ahead_batch is read at once; demand waits for a key inside it and for none outside" {
    const Request = struct {
        pool: *A,
        failure: ?anyerror = null,
        started: std.atomic.Value(bool) = .init(false),
        done: std.atomic.Value(bool) = .init(false),
        fn run(r: *@This()) void {
            r.started.store(true, .release);
            r.pool.demand(&.{3}) catch |err| {
                r.failure = err;
            };
            r.done.store(true, .release);
        }
    };
    var source: Counted = .{ .hold = true };
    const ex = experts();
    var memory: [9][6 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try A.init(std.testing.allocator, .{ .of = &source }, &ex, @splat(4), slabs);
    defer s.deinit();
    try s.demand(&.{0});
    try s.forecast(&.{ 1, 2, 3, 4, 5 }); // the thread takes 1-4 as one batch and is held in its first read
    defer source.release.store(true, .release);
    while (!source.entered.load(.acquire)) std.Thread.yield() catch {};
    // 5 is outside the batch under way: its read-ahead never starts, and demand reads it without waiting
    try s.demand(&.{5});
    try expectStored(&s, &source, slabs, 5);
    try std.testing.expect(s.readingAhead());
    try std.testing.expectEqual(@as(u64, 1), s.cancelled_forecasts);
    try std.testing.expectEqual(@as(usize, 0), s.finished.load(.acquire));
    for (1..5) |key| try std.testing.expect(s.clock.map[key] < 0 and s.clock.pending(key) != null);
    // 3 is the batch's third expert, not the one whose read is held: demand waits for the whole batch all the same
    var request: Request = .{ .pool = &s };
    const caller = try std.Thread.spawn(.{}, Request.run, .{&request});
    while (!request.started.load(.acquire)) std.Thread.yield() catch {};
    for (0..2000) |_| std.Thread.yield() catch {};
    try std.testing.expect(!request.done.load(.acquire));
    source.release.store(true, .release);
    caller.join();
    try std.testing.expect(request.failure == null);
    for (1..6) |key| try expectStored(&s, &source, slabs, key);
    try std.testing.expectEqual(@as(usize, 4), s.finished.load(.acquire));
    try std.testing.expectEqual(@as(usize, 4 * 36), source.ahead_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 2 * 36), source.demand_bytes.load(.monotonic));
}

test "FSR arena: a failed read-ahead batch publishes none of its experts, and demand then reads them" {
    const Failing = struct {
        pub const ahead_batch = 2;
        of: *Counted,
        ahead: bool = false,
        pub fn forAhead(p: @This()) @This() {
            return .{ .of = p.of, .ahead = true };
        }
        pub fn fileSize(p: @This(), _: usize) !u64 {
            return p.of.data.len;
        }
        pub fn readAt(p: @This(), _: usize, dst: []u8, at: u64) !usize {
            if (p.ahead and at >= 2 * 36 and at < 3 * 36) return error.ReadFailed; // expert 2's bytes, read ahead
            @memcpy(dst, p.of.data[@intCast(at)..][0..dst.len]);
            return dst.len;
        }
    };
    var source: Counted = .{};
    const ex = experts();
    var memory: [9][6 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try arena.Arena(Failing).init(std.testing.allocator, .{ .of = &source }, &ex, @splat(4), slabs);
    defer s.deinit();
    try s.forecast(&.{ 0, 1, 2 }); // batches {0, 1} and {2}
    readThrough(&s);
    try std.testing.expectError(error.ReadFailed, s.join());
    try std.testing.expect(s.clock.map[0] >= 0 and s.clock.map[1] >= 0);
    try std.testing.expect(s.clock.map[2] < 0 and s.clock.pending(2) == null);
    try s.forecast(&.{ 1, 2, 3 }); // one batch, {2, 3}: 3 shares 2's failed batch and is not published either
    readThrough(&s);
    try std.testing.expectError(error.ReadFailed, s.join());
    for ([_]usize{ 2, 3 }) |key| try std.testing.expect(s.clock.map[key] < 0 and s.clock.pending(key) == null);
    try s.forecast(&.{3}); // alone, 3 is read ahead and published
    readThrough(&s);
    try s.join();
    try std.testing.expect(s.clock.map[3] >= 0);
    try s.demand(&.{ 2, 3 });
    for ([_]usize{ 2, 3 }) |key| {
        const at: usize = @intCast(s.clock.map[key]);
        for (slabs, 0..) |slab, j| try std.testing.expectEqualSlices(u8, source.data[key * 36 + j * 4 ..][0..4], slab[at * 4 ..][0..4]);
    }
}
