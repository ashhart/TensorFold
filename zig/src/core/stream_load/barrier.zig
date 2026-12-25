//! Weight readiness as one counter: units [0, frontier) are in place, published in order, awaited by the forward.
const std = @import("std");

/// The loading thread publishes or fails; any other thread waits. Units published before a failure stay usable.
pub const Barrier = struct {
    io: std.Io,
    units: u32,
    /// Stored with release once a unit's weights are fenced: a thread that loads it past the unit sees them.
    frontier: std.atomic.Value(u32) = .init(0),
    mutex: std.Io.Mutex = .init,
    moved: std.Io.Condition = .init, // the frontier moved, or the load failed
    failure: ?anyerror = null, // the first one, guarded by `mutex`

    pub fn init(io: std.Io, units: u32) Barrier {
        return .{ .io = io, .units = units };
    }

    /// Whether `unit`'s weights are in place: one load, all a forward pays for a unit that is.
    pub fn ready(b: *const Barrier, unit: u32) bool {
        return unit < b.frontier.load(.acquire);
    }

    /// Whether every unit is in place, after which an engine can drop the barrier.
    pub fn complete(b: *const Barrier) bool {
        return b.frontier.load(.acquire) == b.units;
    }

    /// `unit`'s weights are in place and fenced. Units are published once each and in order.
    pub fn publish(b: *Barrier, unit: u32) anyerror!void {
        b.mutex.lockUncancelable(b.io);
        defer b.mutex.unlock(b.io);
        if (b.failure) |err| return err;
        if (unit >= b.units or unit != b.frontier.load(.monotonic)) return error.OutOfOrder;
        b.frontier.store(unit + 1, .release);
        b.moved.broadcast(b.io);
    }

    /// The load stopped with `err`: every wait past the frontier ends with it, or with an earlier failure.
    pub fn fail(b: *Barrier, err: anyerror) void {
        b.mutex.lockUncancelable(b.io);
        defer b.mutex.unlock(b.io);
        if (b.failure == null) b.failure = err;
        b.moved.broadcast(b.io);
    }

    /// Returns once `unit` is in place, or with the load's error. The loading thread never waits here.
    pub fn wait(b: *Barrier, unit: u32) anyerror!void {
        if (b.ready(unit)) return;
        if (unit >= b.units) return error.BadUnit;
        b.mutex.lockUncancelable(b.io);
        defer b.mutex.unlock(b.io);
        while (!b.ready(unit)) {
            if (b.failure) |err| return err;
            b.moved.waitUncancelable(b.io, &b.mutex);
        }
    }

    /// `wait` for at most `limit`, then false, so a round can feed the stall watchdog or drop a cancelled request.
    pub fn waitFor(b: *Barrier, unit: u32, limit: std.Io.Duration) anyerror!bool {
        if (b.ready(unit)) return true;
        if (unit >= b.units) return error.BadUnit;
        const timeout: std.Io.Timeout = .{ .duration = .{ .raw = limit, .clock = .awake } };
        const deadline = timeout.toDeadline(b.io);
        b.mutex.lockUncancelable(b.io);
        defer b.mutex.unlock(b.io);
        while (!b.ready(unit)) {
            if (b.failure) |err| return err;
            b.moved.waitTimeout(b.io, &b.mutex, deadline) catch |err| switch (err) {
                error.Timeout => return b.ready(unit),
                error.Canceled => return error.Canceled,
            };
        }
        return true;
    }
};

const t = std.testing;

test "stream load barrier: units are published once each and in order, and a unit never planned is refused" {
    var b = Barrier.init(t.io, 2);
    try t.expect(!b.ready(0) and !b.complete());
    try t.expectError(error.OutOfOrder, b.publish(1));
    try b.publish(0);
    try t.expect(b.ready(0) and !b.ready(1) and !b.complete());
    try t.expectError(error.OutOfOrder, b.publish(0));
    try b.publish(1);
    try t.expect(b.ready(1) and b.complete());
    try t.expectError(error.OutOfOrder, b.publish(2));
    try b.wait(1);
    // a wait for a unit past the last one would never end
    try t.expectError(error.BadUnit, b.wait(2));
    try t.expectError(error.BadUnit, b.waitFor(2, .fromMilliseconds(1)));
}

test "stream load barrier: a sleeping forward wakes for its unit and reads what was written before the publish" {
    const Forward = struct {
        barrier: *Barrier,
        weights: *const [3]u64,
        seen: [3]u64 = @splat(0),
        result: anyerror!void = {},

        fn run(f: *@This()) void {
            for (&f.seen, f.weights, 0..) |*s, *w, unit| {
                f.barrier.wait(@intCast(unit)) catch |err| {
                    f.result = err;
                    return;
                };
                s.* = w.*;
            }
        }
    };
    var b = Barrier.init(t.io, 3);
    var weights: [3]u64 = @splat(0);
    var forward: Forward = .{ .barrier = &b, .weights = &weights };
    const thread = try std.Thread.spawn(.{}, Forward.run, .{&forward});
    for (&weights, 0..) |*w, unit| {
        // most runs find the forward asleep here; the ones that do not take the single-load path
        std.Io.sleep(t.io, .fromMilliseconds(2), .awake) catch {};
        w.* = 1000 + unit;
        b.publish(@intCast(unit)) catch |err| b.fail(err);
    }
    thread.join();
    try forward.result;
    try t.expectEqualSlices(u64, &.{ 1000, 1001, 1002 }, &forward.seen);
}

test "stream load barrier: a failure wakes every sleeper with the first error and leaves published units usable" {
    const Waiter = struct {
        barrier: *Barrier,
        unit: u32,
        result: anyerror!void = {},

        fn run(w: *@This()) void {
            w.result = w.barrier.wait(w.unit);
        }
    };
    var b = Barrier.init(t.io, 4);
    try b.publish(0);
    var waiters: [3]Waiter = undefined;
    var threads: [3]std.Thread = undefined;
    for (&waiters, &threads, 1..) |*w, *thread, unit| {
        w.* = .{ .barrier = &b, .unit = @intCast(unit) };
        thread.* = try std.Thread.spawn(.{}, Waiter.run, .{w});
    }
    b.fail(error.ReadFailed);
    b.fail(error.LoadCancelled); // later than the read's failure, which stays the reason
    for (threads) |thread| thread.join();
    for (waiters) |w| try t.expectError(error.ReadFailed, w.result);
    try b.wait(0);
    try t.expect(b.ready(0) and !b.complete());
    try t.expectError(error.ReadFailed, b.publish(1));
    try t.expectError(error.ReadFailed, b.waitFor(1, .fromMilliseconds(1)));
}

test "stream load barrier: a bounded wait gives up without its unit and succeeds once it is published" {
    var b = Barrier.init(t.io, 1);
    try t.expect(!try b.waitFor(0, .fromMilliseconds(1)));
    try b.publish(0);
    try t.expect(try b.waitFor(0, .fromMilliseconds(1)));
}
