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

/// Idle/drained safety check for Metal 4 residency-set purge and no-copy munmap boundaries.
pub fn checkIdleBoundary(unsent: usize, tick: u64, reached: bool, signaled: u64, failures: u32, reported: u32) !void {
    if (unsent != 0) return error.MetalCommandUnsubmitted;
    if (tick > 0 and !reached) return error.MetalCommandTimeout;
    if (signaled < tick) return error.MetalCommandIncomplete;
    if (failures != reported) return error.MetalDeviceFailed;
}

/// Enforce an idle/drained Metal 4 queue boundary across registered queues, optionally purging dropped buffers.
pub fn syncQueues(any: bool, reg_count: *const std.atomic.Value(u32), registry: anytype, wait_ms: u64, purge: bool) !void {
    if (!any or reg_count.load(.acquire) == 0) return;
    const pool = objc.Pool.push();
    defer pool.pop();
    for (registry) |*r| if (r.load(.acquire)) |q| try idleBoundary(q, wait_ms, purge);
}

/// Enforce an idle/drained Metal 4 queue boundary and optionally purge dropped residency-set allocations.
pub fn idleBoundary(q: anytype, wait_ms: u64, purge: bool) !void {
    q.lock();
    const unsent0, const target = .{ q.unsent, q.tick };
    q.unlock();
    if (unsent0 != 0) return error.MetalCommandUnsubmitted;
    if (target > 0 and !q.reach(target, wait_ms)) return error.MetalCommandTimeout;
    q.lock();
    defer q.unlock();
    const signaled = objc.msg(u64, q.event, "signaledValue", .{});
    try checkIdleBoundary(q.unsent, q.tick, true, signaled, q.failures.load(.acquire), q.reported);
    if (purge and (q.dropped.items.len > 0 or q.set_dirty)) {
        for (q.dropped.items) |id| objc.msg(void, q.set, "removeAllocation:", .{id});
        q.dropped.clearRetainingCapacity();
        objc.msg(void, q.set, "commit", .{});
        if (q.set_grew) objc.msg(void, q.set, "requestResidency", .{});
        q.set_dirty = false;
        q.set_grew = false;
    }
}

/// End an uncommitted Metal 4 slot and clear `unsent` so idle boundaries unblock after discard().
pub fn abandonSlot(s: anytype, use: u32) void {
    const q = s.q;
    q.lock();
    defer q.unlock();
    if (s.use == use and s.open) {
        if (comptime @hasDecl(@TypeOf(s.*), "endUncommitted"))
            s.endUncommitted()
        else
            objc.msg(void, s.cb, "endCommandBuffer", .{});
        s.open = false;
        q.unsent -= 1;
    }
}

test "metal4 abandonSlot ends an open slot once and unblocks checkIdleBoundary" {
    const FakeQueue = struct {
        unsent: usize = 1,
        tick: u64 = 0,
        pub fn lock(_: *@This()) void {}
        pub fn unlock(_: *@This()) void {}
    };
    const FakeSlot = struct {
        q: *FakeQueue,
        use: u32 = 3,
        open: bool = true,
        ended: u32 = 0,
        pub fn endUncommitted(self: *@This()) void {
            self.ended += 1;
        }
    };
    var fq = FakeQueue{};
    var fs = FakeSlot{ .q = &fq };
    try std.testing.expectError(error.MetalCommandUnsubmitted, checkIdleBoundary(fq.unsent, fq.tick, true, 0, 0, 0));
    abandonSlot(&fs, 2); // stale use is a no-op
    try std.testing.expectEqual(@as(usize, 1), fq.unsent);
    try std.testing.expect(fs.open);
    abandonSlot(&fs, 3);
    try std.testing.expectEqual(@as(usize, 0), fq.unsent);
    try std.testing.expect(!fs.open);
    try std.testing.expectEqual(@as(u32, 1), fs.ended);
    try checkIdleBoundary(fq.unsent, fq.tick, true, 0, 0, 0);
    abandonSlot(&fs, 3); // idempotent second call must not underflow
    try std.testing.expectEqual(@as(usize, 0), fq.unsent);
    try std.testing.expectEqual(@as(u32, 1), fs.ended);
}

test "metal4 checkIdleBoundary refuses unsent, timed out, incomplete, or faulted queues" {
    try checkIdleBoundary(0, 0, true, 0, 0, 0);
    try checkIdleBoundary(0, 7, true, 7, 1, 1);
    try std.testing.expectError(error.MetalCommandUnsubmitted, checkIdleBoundary(1, 0, true, 0, 0, 0));
    try std.testing.expectError(error.MetalCommandTimeout, checkIdleBoundary(0, 5, false, 4, 0, 0));
    try std.testing.expectError(error.MetalCommandIncomplete, checkIdleBoundary(0, 5, true, 4, 0, 0));
    try std.testing.expectError(error.MetalDeviceFailed, checkIdleBoundary(0, 5, true, 5, 2, 1));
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
