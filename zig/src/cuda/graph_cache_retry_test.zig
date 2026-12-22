//! A failed capture keeps the held graphs and is retried after a growing pause; captures failing in a row end graphs.

const std = @import("std");
const cache = @import("graph_cache.zig");
const Stream = @import("stream.zig").Stream;
const no_stream: Stream = .{ .d = undefined, .handle = null };
const equal = std.testing.expectEqual;
const Outcome = cache.Outcome;

/// A fake engine and the other rank's verdict: either side's capture can be made to fail.
const Fake = struct {
    live: usize = 0,
    eager: usize = 0,
    votes: usize = 0,
    fail_here: bool = false,
    fail_there: bool = false,
    capturing: bool = false, // the last vote was the room's, so the next one is the capture's
    slot: u8 = 0,

    fn start(f: *Fake) cache.Cache(u32) {
        var c = cache.Cache(u32).init(std.testing.allocator, .{ .ctx = f, .capture = capture, .launch = launch, .free = free }, .{});
        c.agree = .{ .ctx = f, .all = all };
        return c;
    }
    fn of(p: *anyopaque) *Fake {
        return @ptrCast(@alignCast(p));
    }
    fn capture(p: *anyopaque, _: Stream, _: cache.Body) !*anyopaque {
        const f = of(p);
        if (f.fail_here) return error.CaptureFailed;
        f.live += 1;
        return &f.slot;
    }
    fn launch(_: *anyopaque, _: *anyopaque, _: Stream) !void {}
    fn free(p: *anyopaque, _: *anyopaque) void {
        of(p).live -= 1;
    }
    fn all(p: *anyopaque, ok: bool) !bool {
        const f = of(p);
        f.votes += 1;
        defer f.capturing = !f.capturing;
        return ok and !(f.capturing and f.fail_there);
    }
    fn run(p: *anyopaque, _: Stream) !void {
        of(p).eager += 1;
    }
    fn step(f: *Fake, c: *cache.Cache(u32), key: u32) !Outcome {
        return c.run(key, no_stream, 7, .{ .ctx = f, .run = run });
    }
};

test "graph cache retry: a capture failing on another rank keeps the held graphs and is tried again later" {
    var f: Fake = .{};
    var c = f.start();
    defer c.deinit();
    try equal(Outcome.captured, try f.step(&c, 1));
    f.fail_there = true;
    try equal(Outcome.eager, try f.step(&c, 2));
    f.fail_there = false;
    try equal(@as(usize, 1), f.live); // this rank's good graph of key 2 is freed, key 1's stays
    const votes = f.votes;
    try equal(Outcome.eager, try f.step(&c, 2)); // too soon: eager, no vote
    while (c.tick + 1 < c.retry_at) try equal(Outcome.replayed, try f.step(&c, 1));
    try equal(votes, f.votes);
    try equal(Outcome.captured, try f.step(&c, 2));
    try equal(Outcome.replayed, try f.step(&c, 2));
    try equal(@as(u32, 0), c.failures);
    try equal(@as(usize, 2), f.eager);
}

test "graph cache retry: the pause doubles with each failure in a row, then graphs go off and are freed" {
    var f: Fake = .{};
    var c = f.start();
    defer c.deinit();
    try equal(Outcome.captured, try f.step(&c, 1));
    f.fail_here = true;
    for (0..cache.give_up - 1) |k| {
        try equal(Outcome.eager, try f.step(&c, 2));
        try equal(c.tick + (cache.retry_steps << @intCast(k)), c.retry_at);
        while (c.tick + 1 < c.retry_at) try equal(Outcome.replayed, try f.step(&c, 1));
    }
    try std.testing.expect(!c.failed);
    try equal(Outcome.eager, try f.step(&c, 2));
    try std.testing.expect(c.failed);
    try equal(@as(usize, 0), f.live);
    f.fail_here = false;
    try equal(Outcome.eager, try f.step(&c, 1));
}
