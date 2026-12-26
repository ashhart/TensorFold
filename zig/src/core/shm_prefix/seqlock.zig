//! One writer, any number of readers with read-only mappings: a record is read whole or not at all.
const std = @import("std");

/// Whole words of a record whose first word is its generation counter.
fn words(comptime T: type) usize {
    std.debug.assert(@sizeOf(T) % 8 == 0 and @alignOf(T) == 8 and @offsetOf(T, "gen") == 0);
    return @sizeOf(T) / 8;
}

/// `from` as one moment left it, or null after `tries` looks that each met a write. It loads and never stores.
pub fn load(comptime T: type, from: *const T, tries: usize) ?T {
    const n = comptime words(T);
    const cells: *const [n]u64 = @ptrCast(from);
    var got: [n]u64 = undefined;
    for (0..tries) |_| {
        const before = @atomicLoad(u64, &cells[0], .acquire);
        if (before & 1 != 0) {
            std.atomic.spinLoopHint();
            continue;
        }
        got[0] = before;
        // An acquire keeps every later load behind it, so the counter below is read after the last word.
        for (got[1..], cells[1..]) |*g, *cell| g.* = @atomicLoad(u64, cell, .acquire);
        if (@atomicLoad(u64, &cells[0], .monotonic) == before) return std.mem.bytesToValue(T, std.mem.asBytes(&got));
    }
    return null;
}

/// Replaces `to` with `value`, whose own `gen` is ignored. One writer only: nothing here keeps a second one out.
pub fn store(comptime T: type, to: *T, value: T) void {
    const n = comptime words(T);
    const cells: *[n]u64 = @ptrCast(to);
    var copy = value;
    const new: *const [n]u64 = @ptrCast(&copy);
    const gen = @atomicLoad(u64, &cells[0], .monotonic);
    std.debug.assert(gen & 1 == 0);
    @atomicStore(u64, &cells[0], gen + 1, .monotonic);
    // Each release carries the odd counter: a reader that meets one new word must then see the counter moved.
    for (cells[1..], new[1..]) |*cell, v| @atomicStore(u64, cell, v, .release);
    @atomicStore(u64, &cells[0], gen + 2, .release);
}

const testing = std.testing;
const Pair = extern struct { gen: u64 = 0, a: u64 = 0, b: u64 = 0 };

test "shm prefix: a stored record reads back whole, two generations later each time" {
    var p: Pair = .{};
    try testing.expectEqual(@as(u64, 0), load(Pair, &p, 1).?.gen);
    store(Pair, &p, .{ .gen = 99, .a = 1, .b = 2 });
    store(Pair, &p, .{ .a = 3, .b = 4 });
    try testing.expectEqual(Pair{ .gen = 4, .a = 3, .b = 4 }, load(Pair, &p, 1).?);
}

test "shm prefix: a record its writer left half done is refused after the given looks, never waited for" {
    var p: Pair = .{ .gen = 7, .a = 1, .b = 2 };
    try testing.expectEqual(@as(?Pair, null), load(Pair, &p, 1000));
    p.gen = 8;
    try testing.expectEqual(@as(u64, 1), load(Pair, &p, 1).?.a);
    try testing.expectEqual(@as(?Pair, null), load(Pair, &p, 0));
}

const Racer = struct {
    p: Pair = .{},
    stop: std.atomic.Value(bool) = .init(false),

    fn write(r: *Racer) void {
        var i: u64 = 1;
        while (!r.stop.load(.monotonic)) : (i +%= 1) store(Pair, &r.p, .{ .a = i, .b = ~i });
    }
};

test "shm prefix: a reader racing the writer never sees words of two records" {
    if (@import("builtin").single_threaded) return error.SkipZigTest;
    var r: Racer = .{};
    const writer = try std.Thread.spawn(.{}, Racer.write, .{&r});
    // Wait for the writer to publish a first record so fast builds do not finish before it starts.
    while (@atomicLoad(u64, &r.p.gen, .acquire) < 2) std.Thread.yield() catch std.atomic.spinLoopHint();
    var seen: usize = 0;
    var last: u64 = 0;
    for (0..200_000) |_| {
        const got = load(Pair, &r.p, 64) orelse continue;
        if (got.gen == 0) continue;
        seen += 1;
        if (got.b != ~got.a or got.gen < last or got.gen != 2 * got.a) {
            r.stop.store(true, .monotonic);
            writer.join();
            return error.TornRecord;
        }
        last = got.gen;
    }
    r.stop.store(true, .monotonic);
    writer.join();
    try testing.expect(load(Pair, &r.p, 1) != null);
    try testing.expect(seen > 0);
}
