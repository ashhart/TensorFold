//! The ring's lend after a fence wait, with each waiter parked between its wakeup and its relock at a chosen moment.
const std = @import("std");
const rows = @import("rows.zig");
const fx = @import("ple_stage_test.zig");
const t = std.testing;

/// std.testing.io, except that a woken fence waiter on a `parked` thread stops before it relocks until `hold` opens.
const Pause = struct {
    var vtable: std.Io.VTable = undefined;
    threadlocal var parked: bool = false;
    var hold: std.atomic.Value(u32) = .init(1);
    var woke: std.atomic.Value(usize) = .init(0);
    var fence: ?*const u32 = null; // the ring's condition: mutex waits take the same call and pass through

    fn ring(f: *fx.File, slabs: *fx.Slabs) !*fx.Ring {
        hold.store(1, .release);
        woke.store(0, .release);
        vtable = t.io.vtable.*;
        vtable.futexWaitUncancelable = futexWait;
        const io: std.Io = .{ .userdata = t.io.userdata, .vtable = &vtable };
        const r = try fx.Ring.create(t.allocator, io, f, &fx.shards, fx.maximum, .{ slabs.set(0), slabs.set(1) });
        fence = &r.changed.epoch.raw;
        return r;
    }

    fn futexWait(data: ?*anyopaque, ptr: *const u32, expected: u32) void {
        t.io.vtable.futexWaitUncancelable(data, ptr, expected);
        if (parked and ptr == fence) {
            _ = woke.fetchAdd(1, .acq_rel);
            while (hold.load(.acquire) != 0) std.Thread.yield() catch {};
        }
    }
};

/// What one consumer thread's acquire returned.
const Got = struct {
    table: ?*const rows.Table = null,
    err: ?anyerror = null,
    done: std.atomic.Value(bool) = .init(false),

    fn run(g: *Got, r: *fx.Ring, gen: u64, park: bool) void {
        Pause.parked = park;
        defer g.done.store(true, .release);
        g.table = r.acquire(gen) catch |err| {
            g.err = err;
            return;
        };
    }

    /// Waits a bounded while for the consumer: a ring that blocks it on the wrong work fails instead of hanging.
    fn finished(g: *Got) bool {
        for (0..fx.patience) |_| {
            if (g.done.load(.acquire)) return true;
            std.Thread.yield() catch {};
        }
        return false;
    }
};

fn waits(r: *fx.Ring, n: usize) void {
    while (fx.waitCount(r) < n) std.Thread.yield() catch {};
}

/// A waiter on generation 1 is parked after its wakeup while 1 is rolled back, retired and staged again in its slot.
fn restaged(in_flight: bool) !void {
    var f = fx.File.init();
    var slabs: fx.Slabs = .{};
    const r = try Pause.ring(&f, &slabs);
    defer r.destroy();
    f.gate.store(1, .release);
    try r.stage(1, &.{ 1, 2, 3 });
    fx.inFlight(&f, 0);
    var got: Got = .{};
    const consumer = try std.Thread.spawn(.{}, Got.run, .{ &got, r, 1, true });
    defer consumer.join();
    errdefer {
        f.gate.store(0, .release);
        Pause.hold.store(0, .release);
    }
    waits(r, 1);
    r.rollback(0);
    f.gate.store(0, .release);
    r.settle(); // the cancelled read lands and its slot is retired
    try t.expectEqual(@as(usize, 1), r.stats.cancelled);
    if (in_flight) f.gate.store(1, .release);
    const entered = f.entered.load(.acquire);
    try r.stage(1, &.{ 40, 41, 2 }); // the same generation, other rows, in the slot the waiter still points at
    try t.expect(r.slots[0].ticket != r.slots[1].ticket and r.slots[0].gen == 1);
    if (in_flight) fx.inFlight(&f, entered) else r.settle();
    while (Pause.woke.load(.acquire) == 0) std.Thread.yield() catch {};
    Pause.hold.store(0, .release);
    try t.expect(got.finished()); // never left waiting on the replacement's read
    try t.expectEqual(@as(?anyerror, error.NotStaged), got.err);
    try t.expectEqual(@as(?*const rows.Table, null), got.table);
    f.gate.store(0, .release);
    const table = try r.acquire(1); // the new instance still goes to its own consumer
    try fx.expectSync(table, &.{ 40, 41, 2 });
    try r.release(1);
}

test "async PLE stage: a waiter whose generation is rolled back, retired and restaged before it relocks gets nothing" {
    try restaged(false);
    try restaged(true);
}

/// Two waiters on one fence: the first is lent the table; the second relocks while it is held, or after reuse.
fn twoWaiters(reused: bool) !void {
    var f = fx.File.init();
    var slabs: fx.Slabs = .{};
    const r = try Pause.ring(&f, &slabs);
    defer r.destroy();
    const ids = [_]u32{ 5, 70, 5, 9 };
    f.gate.store(1, .release);
    try r.stage(1, &ids);
    fx.inFlight(&f, 0);
    var first: Got = .{};
    var second: Got = .{};
    const late = try std.Thread.spawn(.{}, Got.run, .{ &second, r, 1, true });
    defer late.join();
    errdefer {
        f.gate.store(0, .release);
        Pause.hold.store(0, .release);
    }
    waits(r, 1);
    const early = try std.Thread.spawn(.{}, Got.run, .{ &first, r, 1, false });
    waits(r, 2);
    f.gate.store(0, .release);
    early.join();
    try fx.expectSync(first.table orelse return error.TestUnexpectedResult, &ids);
    if (reused) {
        try r.release(1);
        try r.stage(1, &ids); // the released rows are reused unread: a new instance of generation 1
        try t.expectEqual(@as(usize, 1), r.stats.reused);
    }
    while (Pause.woke.load(.acquire) == 0) std.Thread.yield() catch {};
    Pause.hold.store(0, .release);
    try t.expect(second.finished());
    try t.expectEqual(@as(?anyerror, error.NotStaged), second.err);
    try t.expectEqual(@as(?*const rows.Table, null), second.table);
    if (reused) {
        try fx.expectSync(try r.acquire(1), &ids);
        try r.release(1);
    } else {
        try r.release(1); // the one lend, released once
        try t.expectError(error.NotHeld, r.release(1));
    }
}

test "async PLE stage: of two waiters on one fence only one is lent the table, before or after it is reused" {
    try twoWaiters(false);
    try twoWaiters(true);
}
