//! Opt-in low-latency spin-wait helper for Metal 4 shared event completion before kernel wait fallback.
const std = @import("std");
const builtin = @import("builtin");
const objc = @import("objc.zig");
const sys = @import("sys");

const darwin = builtin.os.tag == .macos or builtin.os.tag == .ios;
/// TF_METAL4_SPIN_US=N (1..50000) spins on signaledValue before waiting; 0 (default) keeps the direct wait.
pub const env_name = "TF_METAL4_SPIN_US";
pub const max_spin_us: u32 = 50_000;

/// Configured spin ceiling in microseconds; malformed values are refused at startup and read as off here.
pub fn budgetUs() !u32 {
    return sys.environment.read(u32, env_name, 0);
}

fn monoNs() u64 {
    var t: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * 1_000_000_000 + @as(u64, @intCast(t.nsec));
}

/// Polls `ctx.signaled()` until it reaches `v` or `budget_us` elapses on `ctx.nowNs()`.
pub fn spinReachWith(budget_us: u32, v: u64, ctx: anytype) bool {
    if (ctx.signaled() >= v) return true;
    if (budget_us == 0) return false;
    const deadline = ctx.nowNs() +| @as(u64, budget_us) * 1000;
    var iters: u32 = 0;
    while (true) : (iters += 1) {
        if (ctx.signaled() >= v) return true;
        std.atomic.spinLoopHint();
        if ((iters & 63) == 63 and ctx.nowNs() >= deadline) return false;
    }
}

/// Spins briefly on `event.signaledValue` when `TF_METAL4_SPIN_US > 0`; returns true if reached.
pub fn spinReach(event: objc.Id, v: u64) bool {
    if (objc.msg(u64, event, "signaledValue", .{}) >= v) return true;
    if (!darwin) return false;
    const us = budgetUs() catch 0;
    if (us == 0) return false;
    const Live = struct {
        ev: objc.Id,
        pub fn signaled(s: @This()) u64 {
            return objc.msg(u64, s.ev, "signaledValue", .{});
        }
        pub fn nowNs(_: @This()) u64 {
            return monoNs();
        }
    };
    return spinReachWith(us, v, Live{ .ev = event });
}

test "metal4 spinReachWith respects zero budget, immediate reach, mid-spin reach, and timeout" {
    const Fake = struct {
        polls: u32 = 0,
        reach_at: u32 = 9999,
        clock_ns: u64 = 1_000,
        clock_step: u64 = 10_000,
        clock_calls: u32 = 0,
        pub fn signaled(s: *@This()) u64 {
            s.polls += 1;
            return if (s.polls >= s.reach_at) 5 else 4;
        }
        pub fn nowNs(s: *@This()) u64 {
            s.clock_calls += 1;
            const cur = s.clock_ns;
            s.clock_ns += s.clock_step;
            return cur;
        }
    };
    var immediate = Fake{ .reach_at = 1 };
    try std.testing.expect(spinReachWith(0, 5, &immediate));
    try std.testing.expectEqual(@as(u32, 1), immediate.polls);
    try std.testing.expectEqual(@as(u32, 0), immediate.clock_calls);

    var off = Fake{ .reach_at = 2 };
    try std.testing.expect(!spinReachWith(0, 5, &off));
    try std.testing.expectEqual(@as(u32, 1), off.polls);
    try std.testing.expectEqual(@as(u32, 0), off.clock_calls);

    var mid = Fake{ .reach_at = 10 };
    try std.testing.expect(spinReachWith(50, 5, &mid));
    try std.testing.expectEqual(@as(u32, 10), mid.polls);

    var expired = Fake{ .reach_at = 10_000, .clock_step = 20_000 };
    try std.testing.expect(!spinReachWith(10, 5, &expired));
    try std.testing.expectEqual(@as(u32, 65), expired.polls);
}
