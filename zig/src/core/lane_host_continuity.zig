const std = @import("std");
const fill = @import("lane_host_fill.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

pub const Policy = enum {
    stock,
    fcfs,
    adaptive,
    interactive,
    unified,

    pub fn measured(p: Policy) bool {
        return p == .adaptive or p == .interactive;
    }
};

const max_rounds = 96;
const max_ns = 3200 * std.time.ns_per_ms;

pub const Window = struct {
    start: ?i96 = null,
    rounds: u8 = 0,

    fn hold(w: *Window, now: i96, rounds: i64, round_ns: u64) bool {
        if (rounds <= 0 or rounds > max_rounds or round_ns == 0) return false;
        if (w.start == null) {
            if (round_ns > max_ns / @as(u64, @intCast(rounds))) return false;
            w.start = now;
        }
        const elapsed = @as(i128, now) - w.start.?;
        if (elapsed < 0 or elapsed >= max_ns or w.rounds >= max_rounds) return false;
        w.rounds += 1;
        return true;
    }
};

fn shouldWait(h: *LaneHost, at: usize) bool {
    if (h.core.backend.chunk_invariant or h.srpt.on or h.share.debt_ns > 0) return false;
    const pending = h.filling.items[at];
    if (pending.fill_began or pending.fill_wait >= fill.preference_rounds) return false;
    if (fill.remaining(h, pending) <= @max(fill.Share.short_rows, h.info_.prefill_step)) return false;
    var longest: i64 = 0;
    for (h.core.live.items) |s| {
        if (s.finished or s.paused) continue;
        longest = @max(longest, s.budgetLeft());
    }
    if (longest == 0) return false;
    const balance = &h.share.balance;
    return balance.window.hold(std.Io.Clock.awake.now(h.io).nanoseconds, longest, balance.round_ns);
}

pub fn visit(h: *LaneHost, at: usize) void {
    if (h.share.policy == .interactive and shouldWait(h, at)) return;
    h.share.balance.window = .{};
    @import("lane_host_adaptive.zig").visit(h, at);
}

pub fn exercise(comptime fixture: anytype, comptime Calls: type) !void {
    const t = std.testing;
    try t.expectEqual(Policy.interactive, fill.Share.policyOf(" interactive "));
    for ([_]i96{ max_ns - 1, max_ns, max_ns + 1, -1 }, [_]bool{ true, false, false, false }) |now, allowed| {
        var deadline: Window = .{ .start = 0 };
        try t.expectEqual(allowed, deadline.hold(now, 1, 1));
    }
    var w: Window = .{};
    try t.expect(!w.hold(0, 97, 1));
    try t.expect(!w.hold(0, 10, 0));
    try t.expect(!w.hold(0, 64, 60_000_000));
    try t.expect(w.hold(10, 64, 30_000_000));
    try t.expect(!w.hold(10 + max_ns, 1, 1));
    w = .{};
    for (0..max_rounds) |_| try t.expect(w.hold(0, 1, 1));
    try t.expect(!w.hold(0, 1, 1));
    try fixture(struct {
        fn body(h: *LaneHost, calls: *Calls) !void {
            h.core.backend.chunk_invariant = false;
            h.share.balance.round_ns = 30_000_000;
            fill.run(h);
            try t.expectEqual(0, calls.n);
            h.filling.items[0].fill_wait = fill.preference_rounds;
            fill.run(h);
            try t.expectEqual(1, calls.n);
            try t.expectEqual(0, calls.caps[0]);
            try t.expectEqual(0, h.share.balance.window.rounds);
        }
    }.body, true, &.{2048}, .{ .policy = .interactive });
    try fixture(struct {
        fn body(h: *LaneHost, calls: *Calls) !void {
            h.core.backend.chunk_invariant = false;
            h.share.balance.round_ns = 30_000_000;
            fill.run(h);
            try t.expectEqual(1, calls.n);
            try t.expectEqual(0, calls.caps[0]);
        }
    }.body, true, &.{128}, .{ .policy = .interactive });
    try fixture(struct {
        fn body(h: *LaneHost, calls: *Calls) !void {
            h.core.backend.chunk_invariant = false;
            h.share.balance.round_ns = 30_000_000;
            fill.run(h);
            try t.expectEqual(1, h.share.balance.window.rounds);
            h.core.live.items[0].paused = true;
            fill.run(h);
            try t.expectEqual(1, calls.n);
            try t.expectEqual(0, h.share.balance.window.rounds);
            h.core.live.items[0].paused = false;
        }
    }.body, true, &.{2048}, .{ .policy = .interactive });
    try fixture(struct {
        fn body(h: *LaneHost, calls: *Calls) !void {
            h.core.backend.chunk_invariant = false;
            h.share.balance.round_ns = 30_000_000;
            fill.run(h);
            try t.expectEqual(0, calls.n);
            h.filling.items[0].fill_wait = fill.preference_rounds;
            h.filling.items[1].fill_wait = fill.preference_rounds;
            const oldest = &h.filling.items[0].stream;
            fill.run(h);
            try t.expectEqual(1, calls.n);
            try t.expectEqual(oldest, calls.streams[0]);
        }
    }.body, true, &.{ 4096, 2048 }, .{ .policy = .interactive });
}
