//! TF_FLASHNEXT_TP_HOST_NAP's pair waits on a recorded clock: when a rank sleeps, and that each wait returns the same.
const std = @import("std");
const fabric = @import("fabric");
const fake = fabric.mcdma.recording;
const poll = @import("src/families/flashnext/tp_poll.zig");
const host_wait = @import("src/families/flashnext/tp_host_wait.zig");
const request_wait = @import("src/families/flashnext/tp_request_wait.zig");
const pair = @import("pair_failure_tests.zig").pair;
const t = std.testing;
const us = std.time.ns_per_us;
const ms = std.time.ns_per_ms;

/// Every read moves the clock 1 us and a sleep its own length; the awaited word lands once the clock reaches `land_ns`.
const Clock = struct {
    var now_ns: u64 = 0;
    var sleeps: [8192]u64 = undefined;
    var n: usize = 0;
    var first_sleep_ns: ?u64 = null;
    var word: ?*u64 = null;
    var value: u64 = 0;
    var land_ns: u64 = std.math.maxInt(u64);
    var broken = false;
    fn reset(w: ?*u64, v: u64, at: u64) void {
        now_ns = 0;
        n = 0;
        first_sleep_ns = null;
        word = w;
        value = v;
        land_ns = at;
    }
    pub fn now() !u64 {
        if (broken) return error.ClockUnavailable;
        const out = now_ns;
        now_ns += us;
        land();
        return out;
    }
    pub fn pause(ns: u64) void {
        if (first_sleep_ns == null) first_sleep_ns = now_ns;
        if (n < sleeps.len) sleeps[n] = ns;
        n += 1;
        now_ns += ns;
        land();
    }
    fn land() void {
        if (word) |w| if (now_ns >= land_ns) @atomicStore(u64, w, value, .release);
    }
    fn slept() []const u64 {
        return sleeps[0..@min(n, sleeps.len)];
    }
};

fn expectAll(want: u64, got: []const u64) !void {
    try t.expect(got.len > 0);
    for (got) |ns| try t.expectEqual(want, ns);
}

fn expectDoubling(got: []const u64) !void {
    try t.expect(got.len > 6);
    var want: u64 = poll.sleep_ns;
    for (got) |ns| {
        try t.expectEqual(want, ns);
        want = @min(want * 2, poll.nap_max_ns);
    }
}

test "pair nap: the default backoff sleeps sleep_ns every time; napping doubles from there to 1 ms" {
    Clock.reset(null, 0, 0);
    var plain: poll.Backoff = .{};
    for (0..12) |_| plain.pause(Clock, poll.spin_ns);
    try expectAll(poll.sleep_ns, Clock.slept());
    Clock.reset(null, 0, 0);
    var nap = poll.Backoff.napping(.{});
    try t.expectEqual(plain.limit_ns, nap.limit_ns);
    try t.expectEqual(plain.limit_polls, nap.limit_polls);
    for (0..12) |_| nap.pause(Clock, poll.spin_ns);
    try t.expectEqualSlices(u64, &.{ 50 * us, 100 * us, 200 * us, 400 * us, 800 * us, ms, ms, ms, ms, ms, ms, ms }, Clock.slept());
}

/// Rank 1's idle wait for request 1, which lands at `at`; returns the request's head and the clock when it returned.
fn idle(nap: bool, at: u64) !struct { head: usize, ended: u64 } {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.ranked(1);
    defer ep.deinit();
    var win: [128]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.host_nap = nap;
    Clock.reset(@ptrCast(@alignCast(&win)), 1, at);
    const got = (try request_wait.waitWith(Clock, &p, 0, 64)).?;
    try t.expect(!p.failed.load(.acquire));
    return .{ .head = @intFromPtr(got.head) - @intFromPtr(&win), .ended = Clock.now_ns };
}

test "pair nap: rank 1's idle request wait keeps 50 us sleeps unset and naps up to 1 ms with the flag" {
    const plain = try idle(false, 20 * ms);
    try expectAll(poll.sleep_ns, Clock.slept());
    try t.expect(Clock.n > 300);
    try t.expect(plain.ended - 20 * ms <= poll.sleep_ns + 2 * us);
    const nap = try idle(true, 20 * ms);
    try expectDoubling(Clock.slept());
    try t.expect(Clock.n < 40);
    try t.expect(nap.ended - 20 * ms <= poll.nap_max_ns + 2 * us);
    try t.expectEqual(plain.head, nap.head);
    try t.expectEqual(@as(usize, 64), nap.head);
}

/// Rank 1's wait for step 1's decision, which lands at `at`; returns the word it read.
fn step(nap: bool, at: u64) !u64 {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.ranked(1);
    defer ep.deinit();
    var win: [128]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.host_nap = nap;
    p.ctrl = 1;
    Clock.reset(@ptrCast(@alignCast(&win)), (1 << 6) | (3 << 1), at);
    return request_wait.controlWith(Clock, &p, 0, 10 * std.time.ns_per_s);
}

test "pair nap: the step both ranks take spins through 50 ms of skew unset and 1 ms with the flag" {
    try t.expectEqual(@as(u64, (1 << 6) | (3 << 1)), try step(false, 20 * ms));
    try t.expectEqual(@as(usize, 0), Clock.n);
    try t.expectEqual(@as(u64, (1 << 6) | (3 << 1)), try step(false, 60 * ms));
    try t.expect((Clock.first_sleep_ns orelse 0) >= poll.step_spin_ns);
    try expectAll(poll.sleep_ns, Clock.slept());
    try t.expectEqual(@as(u64, (1 << 6) | (3 << 1)), try step(true, 20 * ms));
    const slept_at = Clock.first_sleep_ns orelse 0;
    try t.expect(slept_at >= poll.nap_step_spin_ns and slept_at < poll.nap_step_spin_ns + 10 * us);
    try expectAll(poll.sleep_ns, Clock.slept());
    try t.expectEqual(@as(u64, (1 << 6) | (3 << 1)), try step(true, 500 * us));
    try t.expectEqual(@as(usize, 0), Clock.n);
}

/// Rank 0's wait for rank 1's answer to request 1 (`value` landing at `at`) under a 10 ms bound.
fn ack(nap: bool, value: u64, at: u64) !bool {
    fake.reset(fabric.mcdma_abi.thunderbolt);
    const ep = try fake.endpoint(fake.cx);
    defer ep.deinit();
    var win: [128]u8 align(64) = @splat(0);
    var p = pair(ep, &win);
    p.host_nap = nap;
    p.req = 1;
    Clock.reset(@ptrCast(@alignCast(&win)), value, at);
    return request_wait.ackWith(Clock, &p, 0, 10 * ms);
}

test "pair nap: rank 0's answer wait naps with the flag and its bound still ends it within one nap" {
    try t.expect(try ack(false, 3, 4 * ms));
    try expectAll(poll.sleep_ns, Clock.slept());
    try t.expect(try ack(true, 3, 4 * ms));
    try expectDoubling(Clock.slept());
    try t.expect(!try ack(true, 2, 4 * ms));
    for ([_]bool{ false, true }) |nap| {
        try t.expectError(error.TpPeerSilent, ack(nap, 0, std.math.maxInt(u64)));
        const sleep: u64 = if (nap) poll.nap_max_ns else poll.sleep_ns;
        try t.expect(Clock.now_ns >= 10 * ms and Clock.now_ns <= 10 * ms + sleep + 4 * us);
    }
}

test "pair nap: a host-synchronized wait from a napping backoff returns the word and keeps its timeout" {
    var failed: std.atomic.Value(bool) = .init(false);
    var quitting: std.atomic.Value(bool) = .init(false);
    var stop: std.atomic.Value(bool) = .init(false);
    const state: host_wait.State = .{ .failed = &failed, .quitting = &quitting, .stop = &stop };
    var word: u64 = 0;
    Clock.reset(&word, 7, 5 * ms);
    try host_wait.waitFrom(Clock, &word, 7, state, 300 * ms, poll.Backoff.napping(.{}));
    try expectDoubling(Clock.slept());
    word = 0;
    Clock.reset(null, 0, 0);
    try t.expectError(error.TpPeerSilent, host_wait.waitFrom(Clock, &word, 7, state, 300 * ms, poll.Backoff.napping(.{})));
    try t.expect(Clock.now_ns >= 300 * ms and Clock.now_ns <= 300 * ms + poll.nap_max_ns + 4 * us);
    Clock.reset(null, 0, 0);
    try t.expectError(error.TpPeerSilent, host_wait.waitWith(Clock, &word, 7, state, 300 * ms));
    try expectAll(poll.sleep_ns, Clock.slept());
}

test "pair nap: a pair without the field keeps the existing waits" {
    const Bare = struct { req: u64 = 0 };
    var b: Bare = .{};
    try t.expect(!request_wait.napping(&b));
}
