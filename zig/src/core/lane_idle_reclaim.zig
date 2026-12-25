//! The worker reclaims only while its existing host mutex excludes every request arrival and queued work.
const std = @import("std");
pub const grace_ns: i96 = 10 * std.time.ns_per_s;

pub const Owner = struct {
    ctx: *anyopaque,
    reclaim: *const fn (*anyopaque, bool) anyerror!void,
    restore: ?*const fn (*anyopaque) anyerror!void = null,
    since: ?i96 = null,
    transient_done: bool = false,
    slots_done: bool = false,

    pub fn reset(o: *Owner) void {
        o.since = null;
        o.transient_done = false;
        o.slots_done = false;
    }

    /// Both phases wait out grace_ns of continuous idle; only a successful drain advances one, a failure retries.
    pub fn poll(o: *Owner, now: i96, busy: bool) void {
        if (busy) return o.reset();
        if (o.transient_done and o.slots_done) return;
        if (o.since == null or now < o.since.?) o.since = now;
        if (@as(i128, now) - o.since.? < grace_ns) return;
        if (!o.transient_done) {
            o.reclaim(o.ctx, false) catch return;
            o.transient_done = true;
        }
        if (!o.slots_done) {
            o.reclaim(o.ctx, true) catch return;
            o.slots_done = true;
        }
    }
};

fn hasPendingCancels(h: anytype) bool {
    const T = @typeInfo(@TypeOf(h)).pointer.child;
    if (h.cancels.items.len != 0) return true;
    if (comptime @hasField(T, "cancel_overflow_len")) if (h.cancel_overflow_len != 0) return true;
    if (comptime @hasField(T, "cancel_all_on_oom")) if (h.cancel_all_on_oom) return true;
    return false;
}

fn hasWork(h: anytype) bool {
    return h.closing.load(.acquire) or h.queued.items.len != 0 or h.admitted.items.len != 0 or
        h.filling.items.len != 0 or hasPendingCancels(h) or h.core.activeCount() != 0 or
        h.lone_job != null or h.scores.asks.items.len != 0 or h.mem_ops.asks.items.len != 0 or
        h.lesson_open or h.lessons.items.len != 0 or
        @import("lane_activity.zig").hasPendingDiskWrites(h);
}

/// Observe active work under the host lock, without a clock read or backend operation on an active request.
pub fn observeBusy(h: anytype) void {
    if (h.idle_reclaim) |*o| if (hasWork(h)) o.reset();
}

/// After ending the worker activity and idle cache writes, still under the host lock.
pub fn step(h: anytype) void {
    const o = if (h.idle_reclaim) |*owner| owner else return;
    if (hasWork(h)) return o.reset();
    o.poll(std.Io.Clock.awake.now(h.io).toNanoseconds(), false);
}

test "Metal idle release: even a request that finishes within one worker turn resets the grace" {
    const activity = @import("lane_activity.zig");
    const H = struct { idle_reclaim: ?Owner, weight_release: ?activity.WeightRelease = null };
    const Counter = struct {
        calls: usize = 0,
        fn reclaim(ctx: *anyopaque, _: bool) !void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.calls += 1;
        }
    };
    var counter: Counter = .{};
    var h: H = .{ .idle_reclaim = .{ .ctx = &counter, .reclaim = Counter.reclaim, .since = 0, .transient_done = true } };
    try activity.restoreWork(&h);
    try std.testing.expect(h.idle_reclaim.?.since == null);
    try std.testing.expect(!h.idle_reclaim.?.transient_done);
    try std.testing.expectEqual(@as(usize, 0), counter.calls);
}

test "Metal idle release: extreme clock readings never overflow the elapsed idle time" {
    const Calls = struct {
        log: [16]bool = undefined,
        n: usize = 0,
        fn reclaim(ctx: *anyopaque, slots: bool) !void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.log[c.n] = slots;
            c.n += 1;
        }
    };
    const lo = std.math.minInt(i96);
    const hi = std.math.maxInt(i96);
    var calls: Calls = .{};
    var o: Owner = .{ .ctx = &calls, .reclaim = Calls.reclaim };
    o.poll(lo, false);
    o.poll(lo + grace_ns, false);
    try std.testing.expectEqualSlices(bool, &.{ false, true }, calls.log[0..calls.n]);
    o.poll(hi, false);
    try std.testing.expectEqual(@as(usize, 2), calls.n);
    o.poll(hi, true);
    o.poll(lo, false);
    o.poll(hi, false);
    try std.testing.expectEqualSlices(bool, &.{ false, true, false, true }, calls.log[0..calls.n]);
    o.reset();
    o.poll(hi, false);
    o.poll(lo, false);
    try std.testing.expectEqual(@as(?i96, lo), o.since);
    o.poll(lo + grace_ns - 1, false);
    try std.testing.expectEqual(@as(usize, 4), calls.n);
}

test "Metal idle release: requests spaced under the grace never reclaim or restore Metal scratch" {
    const activity = @import("lane_activity.zig");
    const Ledger = struct {
        transient: usize = 0,
        slots: usize = 0,
        restores: usize = 0,
        parked: bool = false,
        fn reclaim(ctx: *anyopaque, slots: bool) !void {
            const l: *@This() = @ptrCast(@alignCast(ctx));
            if (slots) l.slots += 1 else l.transient += 1;
            l.parked = true;
        }
        fn restore(ctx: *anyopaque) !void {
            const l: *@This() = @ptrCast(@alignCast(ctx));
            if (!l.parked) return;
            l.restores += 1;
            l.parked = false;
        }
    };
    const H = struct { idle_reclaim: ?Owner, weight_release: ?activity.WeightRelease = null };
    var ledger: Ledger = .{};
    var h: H = .{ .idle_reclaim = .{ .ctx = &ledger, .reclaim = Ledger.reclaim, .restore = Ledger.restore } };
    const o = &h.idle_reclaim.?;
    const poll_ns: i96 = 100 * std.time.ns_per_ms;
    var now: i96 = 0;
    for (0..32) |_| {
        try activity.restoreWork(&h);
        o.poll(now, true);
        now += poll_ns;
        const idle_at = now;
        while (now < idle_at + grace_ns - 1) : (now += poll_ns) o.poll(now, false);
        now = idle_at + grace_ns - 1;
        o.poll(now, false);
    }
    try std.testing.expectEqual(Ledger{}, ledger);
    o.poll(now + 1, false);
    try std.testing.expectEqual(@as(usize, 1), ledger.transient);
    try std.testing.expectEqual(@as(usize, 1), ledger.slots);
    try activity.restoreWork(&h);
    try std.testing.expectEqual(@as(usize, 1), ledger.restores);
}

test "Metal idle release: every host work category prevents reclamation and resets the episode" {
    const Items = struct { items: []const u8 = &.{} };
    const Asks = struct { asks: Items = .{} };
    const Core = struct {
        active: usize = 0,
        fn activeCount(c: *const @This()) usize {
            return c.active;
        }
    };
    const H = struct {
        io: std.Io = std.testing.io,
        idle_reclaim: ?Owner,
        closing: std.atomic.Value(bool) = .init(false),
        queued: Items = .{},
        admitted: Items = .{},
        filling: Items = .{},
        cancels: Items = .{},
        lessons: Items = .{},
        pieces: Items = .{},
        finals: Items = .{},
        scores: Asks = .{},
        mem_ops: Asks = .{},
        lesson_open: bool = false,
        lone_job: ?u8 = null,
        core: *Core,
    };
    const Calls = struct {
        count: usize = 0,
        fn reclaim(ctx: *anyopaque, _: bool) !void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.count += 1;
        }
    };
    for (0..11) |case| {
        var core: Core = .{};
        var calls: Calls = .{};
        var h: H = .{ .core = &core, .idle_reclaim = .{ .ctx = &calls, .reclaim = Calls.reclaim, .since = 0 } };
        switch (case) {
            0 => h.queued.items = &.{1},
            1 => h.admitted.items = &.{1},
            2 => h.filling.items = &.{1},
            3 => h.cancels.items = &.{1},
            4 => core.active = 1,
            5 => h.lone_job = 1,
            6 => h.scores.asks.items = &.{1},
            7 => h.mem_ops.asks.items = &.{1},
            8 => h.lesson_open = true,
            9 => h.lessons.items = &.{1},
            else => h.closing.store(true, .release),
        }
        observeBusy(&h);
        step(&h);
        try std.testing.expect(h.idle_reclaim.?.since == null);
        try std.testing.expectEqual(@as(usize, 0), calls.count);
    }
}

test "Metal idle release: a refused restoration rearms idle cleanup for partially restored buffers" {
    const activity = @import("lane_activity.zig");
    const Refuse = struct {
        fn reclaim(_: *anyopaque, _: bool) !void {}
        fn restore(_: *anyopaque) !void {
            return error.PlantedRestore;
        }
    };
    const H = struct { idle_reclaim: ?Owner, weight_release: ?activity.WeightRelease = null };
    var ctx: u8 = 0;
    var h: H = .{ .idle_reclaim = .{ .ctx = &ctx, .reclaim = Refuse.reclaim, .restore = Refuse.restore, .since = 0, .transient_done = true, .slots_done = true } };
    try std.testing.expectError(error.Busy, activity.restoreWork(&h));
    try std.testing.expect(h.idle_reclaim.?.since == null);
    try std.testing.expect(!h.idle_reclaim.?.transient_done and !h.idle_reclaim.?.slots_done);
}

test "Metal idle release: pending SSD disk or imprint writes hold reclamation until drained" {
    const activity = @import("lane_activity.zig");
    const Items = struct { items: []const u8 = &.{} };
    const Asks = struct { asks: Items = .{} };
    const Core = struct {
        fn activeCount(_: *const @This()) usize {
            return 0;
        }
    };
    const Disk = struct {
        pending: bool = false,
        pub fn hasPendingDiskWrites(d: *const @This()) bool {
            return d.pending;
        }
    };
    const Imprint = struct {
        key: ?u64 = null,
        fail: bool = false,
        pub fn pendingWrite(im: *const @This()) !?u64 {
            if (im.fail) return error.ImprintRead;
            return im.key;
        }
    };
    const Store = struct { disk: ?*Disk = null, imprint: ?*Imprint = null };
    const H = struct {
        io: std.Io = std.testing.io,
        idle_reclaim: ?Owner,
        closing: std.atomic.Value(bool) = .init(false),
        queued: Items = .{},
        admitted: Items = .{},
        filling: Items = .{},
        cancels: Items = .{},
        lessons: Items = .{},
        scores: Asks = .{},
        mem_ops: Asks = .{},
        lesson_open: bool = false,
        lone_job: ?u8 = null,
        core: *Core,
        cache: ?*Store = null,
    };
    const Calls = struct {
        count: usize = 0,
        fn reclaim(ctx: *anyopaque, _: bool) !void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.count += 1;
        }
    };
    var core: Core = .{};
    var disk: Disk = .{};
    var imprint: Imprint = .{};
    var store: Store = .{ .disk = &disk, .imprint = &imprint };
    var calls: Calls = .{};
    var h: H = .{ .core = &core, .cache = &store, .idle_reclaim = .{ .ctx = &calls, .reclaim = Calls.reclaim, .since = 0 } };
    for (0..3) |case| {
        disk.pending = case == 0;
        imprint.key = if (case == 1) 42 else null;
        imprint.fail = case == 2;
        h.idle_reclaim.?.since = 0;
        try std.testing.expect(activity.hasPendingDiskWrites(&h));
        observeBusy(&h);
        step(&h);
        try std.testing.expect(h.idle_reclaim.?.since == null);
        try std.testing.expectEqual(@as(usize, 0), calls.count);
    }
    disk.pending = false;
    imprint.key = null;
    imprint.fail = false;
    try std.testing.expect(!activity.hasPendingDiskWrites(&h));
    step(&h);
    try std.testing.expect(h.idle_reclaim.?.since != null);
    const start = h.idle_reclaim.?.since.?;
    h.idle_reclaim.?.poll(start + grace_ns, false);
    try std.testing.expectEqual(@as(usize, 2), calls.count);
}
