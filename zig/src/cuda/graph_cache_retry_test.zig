//! A failed capture keeps the held graphs and is retried after a growing pause; captures failing in a row end graphs.

const std = @import("std");
const cache = @import("graph_cache.zig");
const Stream = @import("stream.zig").Stream;
const no_stream: Stream = .{ .d = undefined, .handle = null };
const equal = std.testing.expectEqual;
const Outcome = cache.Outcome;

/// A fake engine and the other rank's verdict: capture, refresh or wait can be made to fail.
const Fake = struct {
    live: usize = 0,
    eager: usize = 0,
    votes: usize = 0,
    waits: usize = 0,
    frees: usize = 0,
    first_free_saw_wait: ?bool = null,
    fail_here: bool = false,
    fail_there: bool = false,
    fail_refresh: bool = false,
    fail_wait: bool = false,
    capturing: bool = false, // the last vote was the room's, so the next one is the capture's
    meter_enabled: bool = false,
    slot: u8 = 0,

    fn start(f: *Fake) cache.Cache(u32) {
        return f.startWith(.{}, false);
    }
    fn startWith(f: *Fake, settings: cache.Settings, with_refresh: bool) cache.Cache(u32) {
        var eng: cache.Engine = .{ .ctx = f, .capture = capture, .launch = launch, .free = free, .wait = wait };
        if (with_refresh) eng.refresh = refresh;
        var c = cache.Cache(u32).init(std.testing.allocator, eng, settings);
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
        if (f.meter_enabled) fake_avail_gib -= 0.25;
        return &f.slot;
    }
    fn refresh(p: *anyopaque, exec: *anyopaque, _: Stream, _: cache.Body) !*anyopaque {
        if (of(p).fail_refresh) return error.RefreshFailed;
        return exec;
    }
    fn wait(p: *anyopaque, _: Stream) !void {
        const f = of(p);
        if (f.fail_wait) return error.WaitFailed;
        f.waits += 1;
    }
    fn launch(_: *anyopaque, _: *anyopaque, _: Stream) !void {}
    fn free(p: *anyopaque, _: *anyopaque) void {
        const f = of(p);
        if (f.first_free_saw_wait == null) f.first_free_saw_wait = f.waits > 0;
        f.frees += 1;
        f.live -= 1;
        if (f.meter_enabled) fake_avail_gib += 0.25;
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
    fn stepFp(f: *Fake, c: *cache.Cache(u32), key: u32, fp: u64) !Outcome {
        return c.run(key, no_stream, fp, .{ .ctx = f, .run = run });
    }
    fn step(f: *Fake, c: *cache.Cache(u32), key: u32) !Outcome {
        return f.stepFp(c, key, 7);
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

test "graph cache retry: a full cache keeps held graphs when capture fails and evicts after success" {
    var f: Fake = .{};
    var c = f.startWith(.{ .max = 2, .min_keep = 1 }, false);
    defer c.deinit();
    try equal(Outcome.captured, try f.step(&c, 1));
    try equal(Outcome.captured, try f.step(&c, 2));
    try equal(@as(usize, 2), f.live);
    f.fail_here = true;
    try equal(Outcome.eager, try f.step(&c, 3));
    try equal(@as(usize, 2), c.count());
    try equal(@as(usize, 2), f.live);
    try equal(@as(u64, 0), c.stats.evicted);
    try equal(@as(usize, 0), f.waits);
    f.fail_here = false;
    while (c.tick + 1 < c.retry_at) try equal(Outcome.replayed, try f.step(&c, 1));
    f.fail_there = true;
    try equal(Outcome.eager, try f.step(&c, 3));
    f.fail_there = false;
    try equal(@as(usize, 2), c.count());
    try equal(@as(usize, 2), f.live);
    try equal(@as(u64, 0), c.stats.evicted);
    try equal(@as(usize, 0), f.waits);
    while (c.tick + 1 < c.retry_at) try equal(Outcome.replayed, try f.step(&c, 1));
    try equal(Outcome.captured, try f.step(&c, 3));
    try equal(@as(usize, 2), c.count());
    try equal(@as(usize, 2), f.live);
    try equal(@as(u64, 1), c.stats.evicted);
    try equal(@as(usize, 1), f.waits);
}

test "graph cache retry: dropAll paths inside run wait on the stream before freeing held graphs" {
    // fingerprint change with held graphs waits once before freeing; with empty cache it skips wait
    {
        var f: Fake = .{};
        var c = f.startWith(.{ .max = 2, .min_keep = 1 }, false);
        defer c.deinit();
        try equal(Outcome.captured, try f.stepFp(&c, 1, 7));
        try equal(Outcome.captured, try f.stepFp(&c, 2, 7));
        try equal(Outcome.captured, try f.stepFp(&c, 1, 8));
        try equal(@as(usize, 1), f.waits);
        try equal(@as(usize, 2), f.frees);
        try equal(@as(?bool, true), f.first_free_saw_wait);
        // empty cache after failed capture skips wait on fingerprint change
        var f2: Fake = .{};
        var c2 = f2.startWith(.{ .max = 2, .min_keep = 1 }, false);
        defer c2.deinit();
        f2.fail_here = true;
        try equal(Outcome.eager, try f2.stepFp(&c2, 1, 7));
        f2.fail_here = false;
        try equal(Outcome.captured, try f2.stepFp(&c2, 1, 8));
        try equal(@as(usize, 0), f2.waits);
    }
    // give_up consecutive capture failures wait before freeing held graphs
    {
        var f: Fake = .{};
        var c = f.startWith(.{ .max = 2, .min_keep = 1 }, false);
        defer c.deinit();
        try equal(Outcome.captured, try f.step(&c, 1));
        f.fail_here = true;
        for (0..cache.give_up) |_| {
            try equal(Outcome.eager, try f.step(&c, 2));
            if (c.failed) break;
            while (c.tick + 1 < c.retry_at) try equal(Outcome.replayed, try f.step(&c, 1));
        }
        try std.testing.expect(c.failed);
        try equal(@as(usize, 1), f.waits);
        try equal(@as(usize, 1), f.frees);
        try equal(@as(?bool, true), f.first_free_saw_wait);
    }
    // refresh failure waits before freeing held graphs
    {
        var f: Fake = .{};
        var c = f.startWith(.{ .max = 2, .min_keep = 1 }, true);
        defer c.deinit();
        try equal(Outcome.captured, try f.step(&c, 1));
        f.fail_refresh = true;
        try equal(Outcome.eager, try f.step(&c, 1));
        try std.testing.expect(c.failed);
        try equal(@as(usize, 1), f.waits);
        try equal(@as(usize, 1), f.frees);
        try equal(@as(?bool, true), f.first_free_saw_wait);
    }
}

test "graph cache retry: a fingerprint change resets capture failure backoff" {
    var f: Fake = .{};
    var c = f.startWith(.{ .max = 2, .min_keep = 1 }, false);
    defer c.deinit();
    f.fail_here = true;
    try equal(Outcome.eager, try f.stepFp(&c, 1, 7));
    while (c.tick + 1 < c.retry_at) _ = try f.stepFp(&c, 2, 7);
    try equal(Outcome.eager, try f.stepFp(&c, 1, 7));
    try equal(@as(u32, 2), c.failures);
    try std.testing.expect(c.retry_at > c.tick);
    f.fail_here = false;
    try equal(Outcome.captured, try f.stepFp(&c, 1, 8));
    try equal(@as(u32, 0), c.failures);
    try equal(@as(u64, 0), c.retry_at);
}

test "graph cache retry: wait failure during eviction after capture frees the new executable" {
    var f: Fake = .{};
    var c = f.startWith(.{ .max = 1, .min_keep = 1 }, false);
    defer c.deinit();
    try equal(Outcome.captured, try f.step(&c, 1));
    try equal(@as(usize, 1), f.live);
    f.fail_wait = true;
    try std.testing.expectError(error.WaitFailed, f.step(&c, 2));
    try equal(@as(usize, 1), f.live);
    try equal(@as(usize, 1), c.count());
    try std.testing.expect(c.has(1));
}

var fake_avail_gib: f64 = 10.0;
fn fakeMeter() ?f64 {
    return fake_avail_gib;
}

test "graph cache retry: capture_mib samples MemAvailable before post-capture eviction" {
    fake_avail_gib = 10.0;
    var f: Fake = .{ .meter_enabled = true };
    var c = f.startWith(.{ .max = 1, .min_keep = 1 }, false);
    c.meter = fakeMeter;
    defer c.deinit();
    try equal(Outcome.captured, try f.step(&c, 1));
    try equal(@as(f64, 256.0), c.stats.capture_mib);
    try equal(Outcome.captured, try f.step(&c, 2));
    try equal(@as(u64, 1), c.stats.evicted);
    try equal(@as(f64, 256.0), c.stats.capture_mib);
}
