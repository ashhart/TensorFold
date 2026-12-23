const std = @import("std");
const arena = @import("arena.zig");
const Fake = struct {
    data: []const u8,
    fail_at: usize = std.math.maxInt(usize),
    pub fn fileSize(f: Fake, _: usize) !u64 {
        return f.data.len;
    }
    pub fn readAt(f: Fake, _: usize, out: []u8, at: u64) !usize {
        if (at >= f.fail_at) return error.ReadFailed;
        const n = @min(out.len, @min(5, f.data.len - @as(usize, @intCast(at))));
        @memcpy(out[0..n], f.data[@intCast(at)..][0..n]);
        return n;
    }
};
const A = arena.Arena(Fake);

fn experts() [6]arena.Expert {
    var out: [6]arena.Expert = undefined;
    for (&out, 0..) |*expert, e| {
        for (expert, 0..) |*span, j| span.* = .{ .file = 0, .offset = e * 36 + j * 4, .length = 4 };
    }
    return out;
}

test "FSR arena forecasts behind demand and publishes the original nine components" {
    const a = std.testing.allocator;
    var data: [6 * 36]u8 = undefined;
    for (&data, 0..) |*v, i| v.* = @truncate(i);
    const ex = experts();
    var memory: [9][3 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try A.init(a, .{ .data = &data }, &ex, @splat(4), slabs);
    defer s.deinit();
    try std.testing.expectError(error.InvalidExpert, s.forecast(&.{ 1, 6 }));
    try std.testing.expectEqual(@as(usize, 0), s.job_count);
    try std.testing.expectError(error.NoExperts, s.demand(&.{}));
    try s.demand(&.{ 0, 0 });
    const fixed = s.clock.map[0];
    try s.forecast(&.{ 1, 2 });
    try s.join();
    try std.testing.expectEqual(fixed, s.clock.map[0]);
    try s.demand(&.{ 1, 2, 1 });
    for ([_]usize{ 1, 2 }) |e| {
        const at: usize = @intCast(s.clock.map[e]);
        for (slabs, 0..) |slab, j| try std.testing.expectEqualSlices(u8, data[e * 36 + j * 4 ..][0..4], slab[at * 4 ..][0..4]);
    }
    try s.forecast(&.{ 3, 4, 5 });
    try s.join();
    try std.testing.expect(s.clock.map[1] >= 0 and s.clock.map[2] >= 0);
    try s.demand(&.{ 3, 4, 5 });
    for ([_]usize{ 3, 4, 5 }) |e| try std.testing.expect(s.clock.map[e] >= 0);
}

test "FSR failed component cannot publish an expert or overwrite an owned consumer" {
    const ex = experts();
    const data: [6 * 36]u8 = @splat(7);
    var memory: [9][2 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try A.init(std.testing.allocator, .{ .data = &data, .fail_at = 40 }, &ex, @splat(4), slabs);
    defer s.deinit();
    try s.demand(&.{0});
    try std.testing.expectError(error.ReadFailed, s.demand(&.{1}));
    try std.testing.expectEqual(@as(i32, -1), s.clock.map[1]);
    try std.testing.expect(s.clock.map[0] >= 0);
    try std.testing.expectError(error.ActiveUnionExceedsPool, s.demand(&.{ 0, 1, 2 }));
}

const Gate = struct {
    data: [6 * 36]u8 = @splat(7),
    enabled: bool = false,
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    bytes: std.atomic.Value(usize) = .init(0),
    pub fn fileSize(s: *@This(), _: usize) !u64 {
        return s.data.len;
    }
    pub fn readAt(s: *@This(), _: usize, dst: []u8, at: u64) !usize {
        if (s.enabled and !s.entered.swap(true, .acq_rel)) {
            while (!s.release.load(.acquire)) std.Thread.yield() catch {};
        }
        @memcpy(dst, s.data[@intCast(at)..][0..dst.len]);
        _ = s.bytes.fetchAdd(dst.len, .monotonic);
        return dst.len;
    }
};
const Owned = arena.Arena(*Gate);

test "FSR demand doesn't wait for a forecast read it doesn't need, and reads the rest itself" {
    var source: Gate = .{};
    const ex = experts();
    var memory: [9][6 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try Owned.init(std.testing.allocator, &source, &ex, @splat(4), slabs);
    defer s.deinit();
    try s.demand(&.{0});
    source.enabled = true;
    source.bytes.store(0, .monotonic);
    s.forecast_limit = 5;
    try s.forecast(&.{ 1, 2, 3, 4, 5 });
    defer source.release.store(true, .release);
    while (!source.entered.load(.acquire)) std.Thread.yield() catch {};
    // the worker is held inside expert 1's read, and this returns all the same
    try s.demand(&.{3});
    try std.testing.expect(s.clock.map[3] >= 0);
    try std.testing.expect(s.readingAhead());
    try std.testing.expectEqual(@as(i32, -1), s.clock.map[1]);
    // no second forecast starts on top of the read still under way
    try s.forecast(&.{4});
    try std.testing.expect(s.clock.pending(4) == null and s.clock.map[4] < 0);
    source.release.store(true, .release);
    try s.join();
    try std.testing.expect(!s.readingAhead());
    try std.testing.expect(s.clock.map[1] >= 0 and s.clock.map[3] >= 0);
    try std.testing.expectEqual(@as(usize, 72), source.bytes.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 4), s.cancelled_forecasts);
    for ([_]usize{ 2, 4, 5 }) |key| try std.testing.expect(s.clock.map[key] < 0 and s.clock.pending(key) == null);
    try std.testing.expectEqual(@as(?usize, 1), s.forecast_limit);
    try s.forecast(&.{ 1, 2, 4, 5 });
    try std.testing.expectEqual(@as(usize, 1), s.ahead_count);
    while (s.finished.load(.acquire) == 0) std.Thread.yield() catch {};
    try s.join();
    try std.testing.expectEqual(@as(?usize, 2), s.forecast_limit);
}

test "FSR demand waits for the forecast read it needs" {
    const Request = struct {
        pool: *Owned,
        failure: ?anyerror = null,
        done: std.atomic.Value(bool) = .init(false),
        fn run(r: *@This()) void {
            r.pool.demand(&.{1}) catch |err| {
                r.failure = err;
            };
            r.done.store(true, .release);
        }
    };
    var source: Gate = .{};
    const ex = experts();
    var memory: [9][6 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try Owned.init(std.testing.allocator, &source, &ex, @splat(4), slabs);
    defer s.deinit();
    try s.demand(&.{0});
    source.enabled = true;
    source.bytes.store(0, .monotonic);
    try s.forecast(&.{ 1, 2 });
    defer source.release.store(true, .release);
    while (!source.entered.load(.acquire)) std.Thread.yield() catch {};
    var request: Request = .{ .pool = &s };
    const caller = try std.Thread.spawn(.{}, Request.run, .{&request});
    while (!s.stopped) std.Thread.yield() catch {};
    try std.testing.expect(!request.done.load(.acquire));
    source.release.store(true, .release);
    caller.join();
    try std.testing.expect(request.failure == null);
    try std.testing.expect(s.clock.map[1] >= 0);
    try std.testing.expectEqual(@as(usize, 36), source.bytes.load(.monotonic));
}

test "FSR demand finds an expert a forecast displaced, when that forecast's read never started" {
    var source: Gate = .{};
    const ex = experts();
    var memory: [9][3 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try Owned.init(std.testing.allocator, &source, &ex, @splat(4), slabs);
    defer s.deinit();
    try s.demand(&.{ 0, 1, 2 });
    s.clock.release();
    for (s.clock.slots) |*slot| slot.uses = 0;
    const slot = s.clock.map[1];
    source.enabled = true;
    source.bytes.store(0, .monotonic);
    try s.forecast(&.{ 3, 4 }); // 3's read is held; 4's never starts, and 4 displaced expert 1
    defer source.release.store(true, .release);
    while (!source.entered.load(.acquire)) std.Thread.yield() catch {};
    try std.testing.expectEqual(@as(i32, -1), s.clock.map[1]);
    try s.demand(&.{1});
    try std.testing.expectEqual(slot, s.clock.map[1]);
    source.release.store(true, .release);
    try s.join();
    try std.testing.expect(s.clock.map[3] >= 0);
    try std.testing.expect(s.clock.map[4] < 0 and s.clock.pending(4) == null);
    try std.testing.expectEqual(@as(usize, 36), source.bytes.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 1), s.cancelled_forecasts);
}

const Tuned = struct {
    gate: *Gate,
    started: *std.atomic.Value(usize), // the thread that called `aheadStarted`, 0 before
    starts: *std.atomic.Value(u32),
    pub const ahead_batch = 2;
    var size: std.atomic.Value(usize) = .init(1);
    pub fn fileSize(h: Tuned, which: usize) !u64 {
        return h.gate.fileSize(which);
    }
    pub fn readAt(h: Tuned, which: usize, dst: []u8, at: u64) !usize {
        return h.gate.readAt(which, dst, at);
    }
    pub fn aheadBatch() usize {
        return size.load(.monotonic);
    }
    pub fn aheadStarted(h: Tuned) void {
        h.started.store(std.Thread.getCurrentId(), .release);
        _ = h.starts.fetchAdd(1, .acq_rel);
    }
};

/// Of a three-expert forecast whose first read is held, how many the worker has taken.
fn takenAtOnce(batch: usize) !usize {
    var source: Gate = .{ .enabled = true };
    var started: std.atomic.Value(usize) = .init(0);
    var starts: std.atomic.Value(u32) = .init(0);
    Tuned.size.store(batch, .monotonic);
    const ex = experts();
    var memory: [9][6 * 4]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &memory) |*dst, *src| dst.* = src;
    var s = try arena.Arena(Tuned).init(std.testing.allocator, .{ .gate = &source, .started = &started, .starts = &starts }, &ex, @splat(4), slabs);
    defer s.deinit();
    defer source.release.store(true, .release);
    try s.forecast(&.{ 1, 2, 3 });
    while (!source.entered.load(.acquire)) std.Thread.yield() catch {};
    const taken = @min(s.next.load(.acquire), s.ahead_count);
    source.release.store(true, .release);
    while (s.finished.load(.acquire) < 3) std.Thread.yield() catch {};
    try s.join();
    try s.forecast(&.{4});
    while (s.finished.load(.acquire) < 1) std.Thread.yield() catch {};
    try s.join();
    try std.testing.expect(started.load(.acquire) != std.Thread.getCurrentId());
    if (comptime @import("park.zig").supported) try std.testing.expectEqual(@as(u32, 1), starts.load(.acquire));
    for ([_]usize{ 1, 2, 3, 4 }) |key| try std.testing.expect(s.clock.map[key] >= 0);
    return taken;
}

test "FSR read-ahead: a reader sizes the worker's batch at run time and hears of its start once, on that thread" {
    try std.testing.expectEqual(@as(usize, 1), try takenAtOnce(1));
    try std.testing.expectEqual(@as(usize, 2), try takenAtOnce(2));
    try std.testing.expectEqual(@as(usize, 1), try takenAtOnce(0)); // at least one
    try std.testing.expectEqual(@as(usize, 2), try takenAtOnce(9)); // at most `ahead_batch`
}
