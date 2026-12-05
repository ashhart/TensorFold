//! A pair's idle liveness, teardown, one failure name and the waits' transport reads, on the recording transport.
const std = @import("std");
const fabric = @import("fabric");
const metal = @import("metal");
const fake = fabric.mcdma.recording;
const tp = @import("src/families/flashnext/tp.zig");
const live = @import("src/families/flashnext/tp_live.zig");
const poll = @import("src/families/flashnext/tp_poll.zig");
const request_wait = @import("src/families/flashnext/tp_request_wait.zig");
const host_wait = @import("src/families/flashnext/tp_host_wait.zig");
const sync_exchange = @import("src/families/flashnext/tp_sync_exchange.zig");
const failure = @import("src/core/peer_failure.zig");
const t = std.testing;
const s = std.time.ns_per_s;
const ms = std.time.ns_per_ms;

/// The fixture with a working transport: beats and teardown post through it.
fn pair(ep: *fabric.mcdma.Endpoint, win: []u8) tp.Tp2 {
    var p = @import("pair_failure_tests.zig").pair(ep, win);
    p.rd = ep.rdma();
    p.live.flag = 0; // the peer's beat lands in the test window's first word
    return p;
}

fn beat(win: []u8, value: u64) void {
    @atomicStore(u64, @as(*u64, @ptrCast(@alignCast(win.ptr))), value, .release);
}

test "pair failure: an idle peer that stops beating is named silent within 5 s on either rank" {
    for ([_]u32{ 0, 1 }) |rank| {
        fake.reset(fabric.mcdma_abi.thunderbolt);
        const ep = try fake.ranked(rank);
        defer ep.deinit();
        var win: [64]u8 align(64) = @splat(0);
        var p = pair(ep, &win);
        p.live.step(&p, 0);
        try t.expectEqual(@as(usize, 1), fake.n); // this rank's first beat
        beat(&win, 1);
        p.live.step(&p, 1 * s); // the peer beat once, then went quiet (killed, no goodbye)
        try t.expectEqual(@as(usize, 2), fake.n);
        p.live.step(&p, 5 * s + 900 * ms);
        try t.expect(!p.failed.load(.acquire));
        p.live.step(&p, 6 * s);
        try t.expectEqualStrings("TpPeerSilent", p.failureName().?);
        try t.expectError(error.TpPeerSilent, failure.check(&p)); // rank 0 refuses; rank 1's follower ends by it
    }
}

test "pair failure: a busy pair neither beats nor judges the peer, and the idle spell after it starts a fresh grace" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.live.step(&p, 0);
    p.live.busy(); // a minute-long reply: the decode path posts no beat and reads none
    p.live.step(&p, 30 * s);
    p.live.step(&p, 60 * s);
    try t.expectEqual(@as(usize, 1), fake.n);
    try t.expect(!p.failed.load(.acquire));
    p.live.idle();
    p.live.step(&p, 64 * s);
    try t.expect(!p.failed.load(.acquire));
    p.live.step(&p, 65 * s); // five idle seconds without a beat from the peer
    try t.expectEqualStrings("TpPeerSilent", p.failureName().?);
}

test "pair failure: rank 0's idle beat reads a goodbye at once; rank 1 leaves it to its request wait" {
    for ([_]u32{ 0, 1 }) |rank| {
        fake.reset(fabric.mcdma_abi.thunderbolt);
        const ep = try fake.ranked(rank);
        defer ep.deinit();
        var win: [64]u8 align(64) = @splat(0);
        var p = pair(ep, &win);
        fake.why = "the other end said goodbye";
        p.live.step(&p, 0);
        if (rank == 0) try t.expectEqualStrings("TpPeerDown", p.failureName().?) else try t.expect(!p.failed.load(.acquire));
    }
}

test "pair failure: the beat thread beats while idle and stops within a slice" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    try p.live.startAt(&p, 0);
    std.Io.sleep(t.io, .fromMilliseconds(30), .awake) catch {};
    const began = try fabric.words.checkedNowNs();
    p.live.stop();
    try t.expect((try fabric.words.checkedNowNs()) - began < 100 * ms);
    try t.expect(fake.n >= 1 and !p.failed.load(.acquire));
}

const Finish = struct {
    var p: *tp.Tp2 = undefined;
    var polls: usize = 0;
    fn status() void {
        polls += 1;
        p.quitting.store(true, .release); // TERM reaches this rank while its producer runs
        p.stop.store(true, .release);
        if (polls == 5) metal.producer_pending = false;
    }
};

test "pair failure: a stop never cuts this Mac's own producer wait: the buffer completes and nothing is retained" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.sync.event = .{};
    p.sync.guard = failure.state(&p, host_wait.State);
    Finish.p = &p;
    Finish.polls = 0;
    metal.producer_status = Finish.status;
    metal.producer_pending = true;
    metal.command_releases = 0;
    defer {
        metal.producer_status = null;
        metal.producer_pending = false;
    }
    const queue: metal.Queue = .{};
    try p.sync.submit(queue.commandBuffer());
    try t.expect(!p.sync.abandoned and !p.failed.load(.acquire));
    try t.expectEqual(@as(usize, 5), Finish.polls);
    try t.expectEqual(@as(usize, 1), metal.command_releases);
}

const Objects = struct {
    pub fn drainUsing(_: *const Objects, waiter: anytype) !void {
        const queue: metal.Queue = .{};
        try waiter.submit(queue.commandBuffer());
    }
};

test "pair failure: a teardown that keeps GPU backing marks the process and still hangs up the link" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.sync.event = .{};
    failure.retained.store(false, .release);
    defer failure.retained.store(false, .release);
    const objects: Objects = .{};
    try t.expect(sync_exchange.prepareDrop(&p, &objects, metal.Queue{})); // a healthy teardown frees as before
    try t.expect(!failure.retained.load(.acquire));
    p.sync.drop_ready = false;
    p.sync.abandoned = true; // an incomplete producer was refused earlier
    try t.expect(!sync_exchange.prepareDrop(&p, &objects, metal.Queue{}));
    try t.expect(failure.retained.load(.acquire)); // the server exits without freeing it: no leak report
    ep.hangUp(); // the engine's retained branch: the peer hears the goodbye, the window stays
    try t.expectEqual(@as(usize, 1), fake.disconnects);
    try t.expectEqual(@as(usize, 1), fake.closes);
}

fn lastFlush() u64 {
    var i = @min(fake.n, fake.calls.len);
    while (i > 0) {
        i -= 1;
        switch (fake.calls[i]) {
            .flush => |timeout| return timeout,
            else => {},
        }
    }
    return 0;
}

test "pair failure: teardown bounds its transport calls by 2 s, not MCDMA's 60 s" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    fake.timeout_ns = 60 * s;
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    try p.rd.signal(p.peer, 0, 1);
    try p.rd.flush();
    try t.expect(lastFlush() > 30 * s); // a live pair's flush keeps the transport's own bound
    live.teardown(&p);
    try p.rd.signal(p.peer, 0, 2); // rank 0's last request, then the final flush, to a peer that may be gone
    try p.rd.flush();
    try t.expect(lastFlush() <= live.teardown_ns);
}

test "pair failure: one failure, one name: a failed post's request error is the name /health shows" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    try t.expectEqual(@as(anyerror, error.ContextFull), failure.named(&p, error.ContextFull)); // not a pair failure
    try t.expect(!p.failed.load(.acquire));
    try t.expectEqual(@as(anyerror, error.TpPeerDown), failure.named(&p, error.PeerDown)); // the transport's own word
    try t.expectEqualStrings("TpPeerDown", p.failureName().?);
    try t.expectEqual(@as(anyerror, error.TpPeerDown), failure.named(&p, error.TpGpuTimeout)); // later: same
}

const Count = struct {
    var reads: usize = 0;
    var ctx: u8 = 0;
    fn down(_: *anyopaque) bool {
        reads += 1;
        return false;
    }
    const probe: failure.Probe = .{ .ctx = &ctx, .down = down };
};
/// 10 us a poll, and a sleep its own length.
const Tick = struct {
    var ns: u64 = 0;
    var sleeps: usize = 0;
    var first_sleep_ns: u64 = 0;
    var land: ?struct { at_ns: u64, word: *u64, value: u64 } = null;
    fn reset() void {
        ns = 0;
        sleeps = 0;
        first_sleep_ns = 0;
        land = null;
    }
    pub fn now() error{ClockUnavailable}!u64 {
        ns += 10 * std.time.ns_per_us;
        if (land) |l| if (ns >= l.at_ns) @atomicStore(u64, l.word, l.value, .release);
        return ns;
    }
    pub fn pause(d: u64) void {
        if (sleeps == 0) first_sleep_ns = ns;
        sleeps += 1;
        ns += d;
    }
};

test "pair failure: waits read the transport at most once a waited millisecond, and a short handoff never" {
    var failed: std.atomic.Value(bool) = .init(false);
    var quitting: std.atomic.Value(bool) = .init(false);
    var stop: std.atomic.Value(bool) = .init(false);
    const state: host_wait.State = .{ .failed = &failed, .quitting = &quitting, .stop = &stop, .peer = Count.probe };
    var word: u64 = 0;
    Count.reads = 0;
    Tick.reset();
    try t.expectError(error.TpPeerSilent, host_wait.waitWith(Tick, &word, 1, state, 20 * ms));
    try t.expect(Count.reads >= 15 and Count.reads <= 21); // one a poll would be hundreds
    Count.reads = 0;
    Tick.reset();
    word = 1;
    try host_wait.waitWith(Tick, &word, 1, state, 20 * ms);
    try t.expectEqual(@as(usize, 0), Count.reads);
}

const Producer = struct {
    var polls: usize = 0;
    fn status() void {
        polls += 1;
        if (polls == 200) metal.producer_pending = false;
    }
};

test "pair failure: the producer wait reads the transport at most once a waited millisecond" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.peer_probe = Count.probe;
    p.sync.event = .{};
    p.sync.guard = failure.state(&p, host_wait.State);
    Count.reads = 0;
    Producer.polls = 0;
    metal.producer_status = Producer.status;
    metal.producer_pending = true;
    defer {
        metal.producer_status = null;
        metal.producer_pending = false;
    }
    const began = try fabric.words.checkedNowNs();
    const queue: metal.Queue = .{};
    try p.sync.submit(queue.commandBuffer());
    const waited_ms = ((try fabric.words.checkedNowNs()) - began) / ms;
    try t.expect(Count.reads <= waited_ms + 1 and Count.reads < 200);
}

test "pair failure: the step both ranks take spins through a normal step, then sleeps, and ends by name" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.ranked(1);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.peer_probe = Count.probe;
    p.ctrl = 1;
    const ctrl: *u64 = @ptrCast(@alignCast(&win));
    Tick.reset();
    Tick.land = .{ .at_ns = 40 * ms, .word = ctrl, .value = 1 << 6 }; // rank 0's decision, 40 ms into the step
    try t.expectEqual(@as(u64, 1 << 6), try request_wait.controlWith(Tick, &p, 0, 10 * s));
    try t.expectEqual(@as(usize, 0), Tick.sleeps); // spun through: decode never waits on a sleep
    ctrl.* = 0;
    Count.reads = 0;
    Tick.reset();
    try t.expectError(error.TpPeerSilent, request_wait.controlWith(Tick, &p, 0, 200 * ms));
    try t.expect(Tick.first_sleep_ns >= poll.step_spin_ns and Tick.sleeps > 0);
    try t.expect(Count.reads <= 200);
    try t.expectEqualStrings("TpPeerSilent", p.failureName().?);
}

/// This thread's CPU time: other tests' threads don't count.
fn cpuNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &ts);
    return @as(u64, @intCast(ts.sec)) * s + @as(u64, @intCast(ts.nsec));
}

test "pair failure: a silent step sleeps after its spin, bounded CPU on both ranks' every-step wait" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.ranked(1);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.ctrl = 1;
    const c0 = cpuNs();
    const t0 = try fabric.words.checkedNowNs();
    try t.expectError(error.TpPeerSilent, request_wait.controlWith(request_wait.Clock, &p, 0, 300 * ms));
    const wall = (try fabric.words.checkedNowNs()) - t0;
    try t.expect(cpuNs() - c0 < wall / 2); // a pure spin spends the whole bound on one core
}

const Frozen = struct {
    var polls: usize = 0;
    var first: usize = 0;
    var p: *tp.Tp2 = undefined;
    pub fn now() error{ClockUnavailable}!u64 {
        polls += 1;
        return 0;
    }
    pub fn pause(_: u64) void {
        if (first == 0) first = polls;
        p.quitting.store(true, .release);
    }
};

test "pair failure: rank 1's idle wait spins the short handoffs' poll count, then sleeps" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.ranked(1);
    defer ep.deinit();
    var win: [128]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    Frozen.polls = 0;
    Frozen.first = 0;
    Frozen.p = &p;
    try t.expect((try request_wait.waitWith(Frozen, &p, 0, 64)) == null); // a stop during the first sleep ends it
    try t.expect(Frozen.first > poll.spin_polls and Frozen.first <= poll.spin_polls + 2);
}

test {
    _ = @import("src/core/pair.zig");
}
