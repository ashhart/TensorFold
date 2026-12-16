//! Pair waits use the existing recording transport, without a peer process or Metal device.
const std = @import("std");
const fabric = @import("fabric");
const fake = fabric.mcdma.recording;
const tp = @import("src/families/flashnext/tp.zig");
const request_wait = @import("src/families/flashnext/tp_request_wait.zig");
const failure = @import("src/core/peer_failure.zig");
const t = std.testing;

pub fn pair(ep: *fabric.mcdma.Endpoint, win: []u8) tp.Tp2 {
    return .{ .rank = ep.config.rank, .peer = 1 - ep.config.rank, .ep = ep, .rd = undefined, .win = win, .wbuf = undefined, .post = undefined, .wait = undefined, .branch_pipe = undefined, .argmax_pipe = undefined, .pick_pipe = undefined, .merge_pipe = undefined, .plain_pipe = undefined, .one = undefined, .pick_tmp = undefined, .ids_pipe = undefined, .jobs = &.{}, .peer_probe = failure.probe(ep) };
}

const Release = struct {
    pair: *tp.Tp2,
    fn run(r: @This()) void {
        std.Io.sleep(t.io, .fromMilliseconds(150), .awake) catch {};
        r.pair.quitting.store(true, .release);
    }
};

test "pair failure: a fabric peer-down ends an absent host handoff before cancellation and stays quarantined" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    const release = try std.Thread.spawn(.{}, Release.run, .{Release{ .pair = &p }});
    defer release.join();
    fake.why = "the other end said goodbye";
    const began = try fabric.words.checkedNowNs();
    try t.expectError(error.TpPeerDown, p.hostWait(0, 1));
    try t.expect((try fabric.words.checkedNowNs()) - began < 100 * std.time.ns_per_ms);
    try t.expect(p.failed.load(.acquire));
    try t.expectEqualStrings("TpPeerDown", p.failureName().?);
    fake.why = "";
    try t.expectError(error.TpPeerDown, p.hostWait(0, 0));
    try t.expectError(error.TpPeerDown, p.sendRequest("", &.{}));
    try t.expectEqual(@as(usize, 0), fake.n);
    try t.expectEqual(@as(u64, 0), p.req);
}

test "pair failure: a lost lead ends the idle request wait with the same name" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.ranked(1);
    defer ep.deinit();
    var win: [128]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    const release = try std.Thread.spawn(.{}, Release.run, .{Release{ .pair = &p }});
    defer release.join();
    fake.why = "the other end said goodbye";
    try t.expect(request_wait.waiting(&p, 0));
    try t.expectError(error.TpPeerDown, request_wait.wait(&p, 0, 64));
    try t.expect(p.failed.load(.acquire));
    try t.expectEqualStrings("TpPeerDown", p.failureName().?);
    try t.expectEqual(@as(usize, 0), fake.n);
}

test "pair failure: a healthy completed handoff and an ordinary idle close do not quarantine" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [128]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    try p.hostWait(0, 0);
    try t.expect(!request_wait.waiting(&p, 0));
    p.quitting.store(true, .release);
    try t.expect((try request_wait.wait(&p, 0, 64)) == null);
    try t.expect(p.failureName() == null);
    try t.expect(!p.failed.load(.acquire));
}

test "pair failure: an older fabric library without a status hook retains the bounded handoff" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    ep.peer_status = null;
    fake.why = "unavailable optional hook";
    var failed: std.atomic.Value(bool) = .init(false);
    var quitting: std.atomic.Value(bool) = .init(false);
    var stop: std.atomic.Value(bool) = .init(false);
    var word: u64 = 0;
    const wait = @import("src/families/flashnext/tp_host_wait.zig");
    try t.expectError(error.TpPeerSilent, wait.wait(&word, 1, .{ .failed = &failed, .quitting = &quitting, .stop = &stop, .peer = failure.probe(ep) }, std.time.ns_per_ms));
    try t.expect(!failed.load(.acquire));
    try t.expectEqual(@as(usize, 0), fake.n);
}

test {
    _ = @import("src/families/flashnext/tp_host_wait.zig");
    _ = @import("pair_failure_more_tests.zig");
    _ = @import("pair_nap_tests.zig");
}

test "pair failure: progress releases an outstanding GPU exchange only after quarantine, including wrap" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    var flag: u64 = 0xffff_ffff;
    try t.expect(failure.poll(&p, &flag, 0) == null);
    try t.expectEqual(@as(u64, 0xffff_ffff), flag);
    fake.why = "the other end said goodbye";
    try t.expectEqual(@as(?anyerror, error.TpPeerDown), failure.poll(&p, &flag, 0));
    try t.expectEqual(@as(u64, 0), flag);
    fake.why = "";
    try t.expect(failure.poll(&p, &flag, 1) == null);
    try t.expectEqual(@as(u64, 1), flag);
    try t.expect(failure.poll(&p, &flag, 0) == null);
    try t.expectEqual(@as(u64, 1), flag);
    try t.expectEqual(@as(usize, 0), fake.n);
}

test "pair failure: the first failed post uses the peer-down name when its notice arrived first" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    fake.why = "the other end said goodbye";
    failure.note(&p, error.McdmaFailure);
    try t.expectEqualStrings("TpPeerDown", p.failureName().?);
    try t.expectError(error.TpPeerDown, p.hostWait(0, 0));
    fake.why = "";
    var other = pair(ep, &win);
    failure.note(&other, error.McdmaFailure);
    try t.expectEqualStrings("McdmaFailure", other.failureName().?);
}

const metal = @import("metal");
const host_wait = @import("src/families/flashnext/tp_host_wait.zig");
const Loss = struct {
    var down: std.atomic.Value(bool) = .init(false);
    fn notice() void {
        down.store(true, .release);
    }
    fn status(_: *const fabric.mcdma_abi.Peer, buf: ?[*]u8, len: usize) callconv(.c) c_int {
        if (buf) |b| if (len != 0) {
            b[0] = 0;
        };
        return if (down.load(.acquire)) 5 else 0;
    }
};

test "pair failure: host-sync producer loss retains backing and never publishes a consumer" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    ep.peer_status = Loss.status;
    Loss.down.store(false, .release);
    metal.producer_status = Loss.notice;
    metal.producer_pending = true;
    metal.command_commits = 0;
    metal.command_releases = 0;
    metal.event_signals = 0;
    defer {
        metal.producer_status = null;
        metal.producer_pending = false;
    }
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.sync.event = .{};
    p.sync.active = true;
    p.sync_queue = .{};
    p.sync.guard = failure.state(&p, host_wait.State);
    var enc: metal.ComputeEncoder = .{};
    const Job = @typeInfo(@FieldType(tp.Tp2, "jobs")).pointer.child;
    try t.expectError(error.TpPeerDown, @import("src/families/flashnext/tp_sync_exchange.zig").cut(&p, &enc, @as(?Job, null), 8, 0));
    try t.expect(p.failed.load(.acquire) and p.sync.abandoned);
    try t.expectEqualStrings("TpPeerDown", p.failureName().?);
    try t.expectEqual(@as(usize, 1), metal.command_commits);
    try t.expectEqual(@as(usize, 0), metal.command_releases);
    try t.expectEqual(@as(usize, 0), metal.event_signals);
}

test "pair failure: host-sync peer loss after producer completion refuses the handoff and publication" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    ep.peer_status = Loss.status;
    Loss.down.store(false, .release);
    metal.producer_status = Loss.notice;
    metal.producer_pending = false;
    metal.command_commits = 0;
    metal.command_releases = 0;
    metal.event_signals = 0;
    defer metal.producer_status = null;
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.sync.event = .{};
    p.sync.active = true;
    p.sync_queue = .{};
    p.sync.guard = failure.state(&p, host_wait.State);
    var enc: metal.ComputeEncoder = .{};
    const Job = @typeInfo(@FieldType(tp.Tp2, "jobs")).pointer.child;
    // rank 0's word is absent: the handoff's wait reads the notice
    try t.expectError(error.TpPeerDown, @import("src/families/flashnext/tp_sync_exchange.zig").cut(&p, &enc, @as(?Job, null), 8, 1));
    try t.expect(p.failed.load(.acquire) and !p.sync.abandoned);
    try t.expectEqual(@as(usize, 1), metal.command_commits);
    try t.expectEqual(@as(usize, 1), metal.command_releases);
    try t.expectEqual(@as(usize, 0), metal.event_signals);
}

test "pair failure: host-sync idle requests and the final publication guard observe peer down" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [128]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.sync.event = .{};
    p.sync.guard = failure.state(&p, host_wait.State);
    fake.why = "the other end said goodbye";
    metal.event_signals = 0;
    try t.expectError(error.TpPeerDown, request_wait.wait(&p, 0, 64)); // a waiting rank reads the notice
    try t.expect(p.failed.load(.acquire));
    try t.expectEqual(@as(?anyerror, error.TpPeerDown), p.sync.failure);
    try t.expectError(error.TpPeerDown, p.sync.resumeAfterPublication(.{}, .serial));
    try t.expectEqual(@as(usize, 0), metal.event_signals);
}

/// The request-ack wait's clock in a test: real time, or a fake one that raises a notice or an ack from a sleep.
const Ack = struct {
    var fake_ns: u64 = 0;
    var sleeps: usize = 0;
    var at: usize = 0; // the sleep that acts, zero for none
    var word: ?*u64 = null; // set: that sleep stores rank 1's ack; unset: it raises the peer-down notice
    const Real = struct {
        pub const now = fabric.words.checkedNowNs;
        pub const pause = fabric.words.pause;
    };
    const Fake = struct {
        pub fn now() error{ClockUnavailable}!u64 {
            fake_ns += std.time.ns_per_us;
            return fake_ns;
        }
        pub fn pause(ns: u64) void {
            fake_ns += ns;
            sleeps += 1;
            if (sleeps != at) return;
            if (word) |w| @atomicStore(u64, w, (1 << 1) | 1, .release) else fake.why = "the other end said goodbye";
        }
    };
    fn reset(act_at: usize, w: ?*u64) void {
        fake_ns = 0;
        sleeps = 0;
        at = act_at;
        word = w;
    }
    /// This thread's CPU time: other tests' threads don't count.
    fn cpuNs() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &ts);
        return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
    }
};

test "pair failure: rank 0's request-ack wait sleeps between polls and keeps its bound" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.req = 1;
    const c0 = Ack.cpuNs();
    const t0 = try fabric.words.checkedNowNs();
    try t.expectError(error.TpPeerSilent, request_wait.ackWith(Ack.Real, &p, 0, 200 * std.time.ns_per_ms));
    const wall = (try fabric.words.checkedNowNs()) - t0;
    try t.expect(wall >= 200 * std.time.ns_per_ms);
    // a wait that never sleeps spends the whole bound on one core
    try t.expect(Ack.cpuNs() - c0 < wall / 4);
    try t.expectEqualStrings("TpPeerSilent", p.failureName().?);
    try t.expectEqual(@as(usize, 0), fake.n);
}

test "pair failure: a peer-down notice ends rank 0's request-ack wait within a millisecond, asleep or not" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.req = 1;
    Ack.reset(3, null); // the third sleep raises the notice: the next read of the transport, a millisecond on, ends it
    try t.expectError(error.TpPeerDown, request_wait.ackWith(Ack.Fake, &p, 0, 300 * std.time.ns_per_s));
    try t.expect(Ack.sleeps > 3 and Ack.fake_ns <= 2 * std.time.ns_per_ms);
    try t.expectEqualStrings("TpPeerDown", p.failureName().?);
    var q = pair(ep, &win);
    q.req = 1;
    const began = try fabric.words.checkedNowNs();
    try t.expectError(error.TpPeerDown, request_wait.ack(&q, 0));
    try t.expect((try fabric.words.checkedNowNs()) - began < 100 * std.time.ns_per_ms);
    try t.expectEqualStrings("TpPeerDown", q.failureName().?);
    try t.expectEqual(@as(usize, 0), fake.n);
}

test "pair failure: rank 1's answer still ends rank 0's request-ack wait, before or during its sleeps" {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [64]u8 align(64) = @splat(0);
    const word: *u64 = @ptrCast(&win);
    var p = pair(ep, &win);
    p.req = 1;
    word.* = (1 << 1) | 1;
    try t.expect(try request_wait.ack(&p, 0));
    word.* = 1 << 1; // rank 1 could not restore the resume state
    try t.expect(!try request_wait.ack(&p, 0));
    word.* = 0;
    Ack.reset(2, word); // the answer lands during the second sleep
    try t.expect(try request_wait.ackWith(Ack.Fake, &p, 0, 300 * std.time.ns_per_s));
    try t.expectEqual(@as(usize, 2), Ack.sleeps);
    try t.expect(p.failureName() == null);
    try t.expect(!p.failed.load(.acquire));
}
