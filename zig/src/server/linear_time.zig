//! Timing for linear-time tests: two sizes run in turn on the thread's CPU clock, each keeping its fastest run.
const std = @import("std");
const builtin = @import("builtin");
const windows = std.os.windows;

extern "kernel32" fn QueryThreadCycleTime(thread: windows.HANDLE, cycles: *u64) callconv(.winapi) windows.BOOL;

/// Each size's fastest run: `ns` for limits in time, `work` to compare the two, in cycles on Windows.
pub const Fastest = struct { ns: [2]u64, work: [2]u64 };

/// The thread's CPU clock where it counts to the microsecond, so other work on the machine adds nothing; else awake.
pub fn clock(io: std.Io) std.Io.Clock {
    const r = std.Io.Clock.cpu_thread.resolution(io) catch return .awake;
    return if (r.nanoseconds > 0 and r.nanoseconds <= std.time.ns_per_us) .cpu_thread else .awake;
}

/// This thread's work so far: its cycles on Windows, where `clock` can only give awake, else ns on `c`.
fn work(c: std.Io.Clock) !u64 {
    if (builtin.os.tag != .windows) return @intCast(c.now(std.testing.io).nanoseconds);
    var cycles: u64 = undefined;
    if (!QueryThreadCycleTime(windows.GetCurrentThread(), &cycles).toBool()) return error.NoCycleTime;
    return cycles;
}

/// Limits for `check`: `scale` repeats of `run(ctx, 0)` timed together against one `run(ctx, 1)`.
pub const Limits = struct {
    rounds: usize = 3,
    scale: usize = 8,
    max_ratio: u64 = 3,
    min_large_ns: u64 = 0,
};

/// Result of `check`: whether the final pass stayed within `Limits`, plus its best timings.
pub const Check = struct {
    ok: bool,
    ns: [2]u64,
    work: [2]u64,
};

/// One timed pass of `rounds` samples: `scale` repeats of `run(ctx, 0)` against one `run(ctx, 1)`.
fn pass(rounds: usize, scale: usize, large_first: bool, ctx: anytype, comptime run: fn (@TypeOf(ctx), usize) anyerror!void) !Fastest {
    std.debug.assert(rounds > 0 and scale > 0);
    const io = std.testing.io;
    const c = clock(io);
    var best: Fastest = .{ .ns = @splat(std.math.maxInt(u64)), .work = @splat(std.math.maxInt(u64)) };
    const order: [2]usize = if (large_first) .{ 1, 0 } else .{ 0, 1 };
    for (0..rounds) |_| for (order) |i| {
        const reps: usize = if (i == 0) scale else 1;
        const start = c.now(io);
        const done = try work(c);
        for (0..reps) |_| try run(ctx, i);
        best.work[i] = @min(best.work[i], try work(c) -| done);
        best.ns[i] = @min(best.ns[i], @as(u64, @intCast(@max(0, start.durationTo(c.now(io)).nanoseconds))));
    };
    return best;
}

/// True when `f` stays inside `lim`'s large-run time floor or scaled work ratio.
pub fn within(f: Fastest, lim: Limits) bool {
    if (lim.min_large_ns > 0 and f.ns[1] <= lim.min_large_ns) return true;
    return f.work[1] <= lim.max_ratio *| @max(f.work[0], 1);
}

/// The fastest of `rounds` runs each of `run(ctx, 0)` and `run(ctx, 1)`, taken in turn so load slows both alike.
pub fn fastest(rounds: usize, ctx: anytype, comptime run: fn (@TypeOf(ctx), usize) anyerror!void) !Fastest {
    return pass(rounds, 1, false, ctx, run);
}

/// Checks linear scaling (`scale` small runs vs 1 large) and confirms once in reverse order on a miss.
pub fn check(lim: Limits, ctx: anytype, comptime run: fn (@TypeOf(ctx), usize) anyerror!void) !Check {
    const first = try pass(lim.rounds, lim.scale, false, ctx, run);
    if (within(first, lim)) return .{ .ok = true, .ns = first.ns, .work = first.work };
    const confirm = try pass(lim.rounds, lim.scale, true, ctx, run);
    return .{ .ok = within(confirm, lim), .ns = confirm.ns, .work = confirm.work };
}

test "fastest's work leaves out a sleep in a run" {
    if (builtin.os.tag != .windows and clock(std.testing.io) != .cpu_thread) return error.SkipZigTest;
    const Nap = struct {
        fn run(_: void, i: usize) anyerror!void {
            if (i == 1) return std.Io.sleep(std.testing.io, .fromMilliseconds(50), .awake);
            for (0..1 << 20) |n| std.mem.doNotOptimizeAway(n);
        }
    };
    const f = try fastest(3, {}, Nap.run);
    try std.testing.expect(f.work[1] < f.work[0]);
}

test "the CPU clock leaves out a sleep that the awake clock counts" {
    const io = std.testing.io;
    if (clock(io) != .cpu_thread) return error.SkipZigTest;
    const cpu = std.Io.Clock.cpu_thread.now(io);
    const awake = std.Io.Clock.awake.now(io);
    try std.Io.sleep(io, .fromMilliseconds(50), .awake);
    try std.testing.expect(awake.durationTo(std.Io.Clock.awake.now(io)).nanoseconds >= 50 * std.time.ns_per_ms);
    try std.testing.expect(cpu.durationTo(std.Io.Clock.cpu_thread.now(io)).nanoseconds < 25 * std.time.ns_per_ms);
}

test "within honors large-run floor, ratio boundary, zero-work guard, and saturating math" {
    const ms = std.time.ns_per_ms;
    const lim: Limits = .{ .rounds = 3, .scale = 8, .max_ratio = 3, .min_large_ns = 20 * ms };
    try std.testing.expect(within(.{ .ns = .{ 1 * ms, 20 * ms }, .work = .{ 1, 1000 } }, lim));
    try std.testing.expect(!within(.{ .ns = .{ 1 * ms, 20 * ms + 1 }, .work = .{ 100, 301 } }, lim));
    try std.testing.expect(within(.{ .ns = .{ 1 * ms, 20 * ms + 1 }, .work = .{ 100, 300 } }, lim));

    const no_floor: Limits = .{ .rounds = 3, .scale = 8, .max_ratio = 3 };
    try std.testing.expect(within(.{ .ns = .{ 0, 0 }, .work = .{ 0, 0 } }, no_floor));
    try std.testing.expect(within(.{ .ns = .{ 0, 0 }, .work = .{ 0, 3 } }, no_floor));
    try std.testing.expect(!within(.{ .ns = .{ 0, 0 }, .work = .{ 0, 4 } }, no_floor));
    try std.testing.expect(within(.{ .ns = .{ 0, 0 }, .work = .{ std.math.maxInt(u64), std.math.maxInt(u64) } }, no_floor));
}

test "check passes linear work, catches quadratic work deterministically, and confirms in reverse order" {
    const Probe = struct {
        quadratic: bool,
        calls: [2]usize = .{ 0, 0 },
        events: [64]u8 = @splat(0),
        n_events: usize = 0,
        fn run(self: *@This(), i: usize) anyerror!void {
            self.calls[i] += 1;
            if (self.n_events < self.events.len) {
                self.events[self.n_events] = @intCast(i);
                self.n_events += 1;
            }
            var acc: u64 = 0;
            if (!self.quadratic) {
                const steps: usize = if (i == 0) 1 << 15 else 8 << 15;
                for (0..steps) |k| {
                    acc +%= k ^ 0x5a5a;
                    std.mem.doNotOptimizeAway(acc);
                }
            } else {
                const n: usize = if (i == 0) 256 else 2048;
                for (0..n) |a| for (0..n) |b| {
                    acc +%= a ^ b;
                    std.mem.doNotOptimizeAway(acc);
                };
            }
        }
    };

    var linear: Probe = .{ .quadratic = false };
    const lin_res = try check(.{ .rounds = 3, .scale = 8, .max_ratio = 3 }, &linear, Probe.run);
    try std.testing.expect(lin_res.ok);
    try std.testing.expectEqual(8 * linear.calls[1], linear.calls[0]);
    try std.testing.expect(linear.calls[1] == 3 or linear.calls[1] == 6);

    var quad: Probe = .{ .quadratic = true };
    const quad_res = try check(.{ .rounds = 3, .scale = 8, .max_ratio = 3 }, &quad, Probe.run);
    try std.testing.expect(!quad_res.ok);
    try std.testing.expectEqual(@as(usize, 48), quad.calls[0]);
    try std.testing.expectEqual(@as(usize, 6), quad.calls[1]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 1 }, quad.events[0..9]);
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 0, 0, 0, 0, 0, 0, 0 }, quad.events[27..36]);
}
