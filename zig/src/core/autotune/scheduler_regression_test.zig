//! Admission interleavings, retained reference epochs and current-clock callback grants.

const std = @import("std");
const t = std.testing;
const gov = @import("governor.zig");
const store = @import("profile.zig");
const fx = @import("autotune_test.zig");
const harness = @import("idle_scheduler_test.zig");
const a = t.allocator;

test "regression admission at every signal checkpoint excludes start and poll" {
    for ([_]bool{ true, false }) |starting| for (0..8) |offset| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: harness.Fake = .{};
        var s = try f.scheduler(&p, &.{fx.fast150});
        if (!starting) _ = try s.tick();
        f.arrive_check = f.checks + offset;
        _ = try s.tick();
        try t.expectEqual(@as(usize, 0), f.wasted);
        f.arrive_check = null;
        try s.stop();
    };
}

test "regression between ticks admission returns only after pending device work is quiescent" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: harness.Fake = .{ .pending = true };
    var s = try f.scheduler(&p, &.{fx.fast150});
    _ = try s.tick();
    try f.signals.requestBegin();
    defer f.signals.requestEnd() catch unreachable;
    defer s.stop() catch unreachable;
    try t.expect(!f.active);
    try t.expectEqual(@as(usize, 1), f.cancels);
    _ = try s.tick();
    try t.expectEqual(@as(usize, 1), f.cancels);
}

const ArrivalAllocator = struct {
    signals: *gov.Signals,
    calls: usize = 0,
    overlap: usize = 0,

    fn allocator(self: *ArrivalAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = alloc,
            .resize = std.mem.Allocator.noResize,
            .remap = std.mem.Allocator.noRemap,
            .free = free,
        } };
    }

    fn alloc(ptr: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *ArrivalAllocator = @ptrCast(@alignCast(ptr));
        self.overlap += @intFromBool(self.signals.active_requests.load(.acquire) != 0);
        self.calls += 1;
        if (self.calls == 1) self.signals.requestBegin() catch {};
        return a.rawAlloc(len, alignment, ra);
    }

    fn free(_: *anyopaque, bytes: []u8, alignment: std.mem.Alignment, ra: usize) void {
        a.rawFree(bytes, alignment, ra);
    }
};

test "regression request during first reservation prevents second allocation" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: harness.Fake = .{};
    var allocator: ArrivalAllocator = .{ .signals = &f.signals };
    const outcome = gov.Scheduler.init(allocator.allocator(), &p, &f.signals, f.runner(), f.clock(), .cuda, .mixed, &.{fx.fast150}, .{}, .{});
    if (outcome) |_| return error.ExpectedBusy else |err| try t.expectEqual(error.Busy, err);
    try t.expectEqual(@as(usize, 1), allocator.calls);
    try t.expectEqual(@as(usize, 0), allocator.overlap);
}

test "regression reference epoch changes immediately after reference completion" {
    try referenceEpoch(0);
}

test "regression reference epoch changes between completed candidates" {
    try referenceEpoch(1);
}

fn referenceEpoch(completed: u32) !void {
    {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: harness.Fake = .{};
        var s = try f.scheduler(&p, &.{ fx.fast150, fx.fast300 });
        for (0..100) |_| {
            f.time = @max(f.time, s.ready_at);
            _ = try s.tick();
            if (s.reference != null and !s.in_flight and s.measured == 0 and
                s.counts.tested == completed) break;
        }
        try t.expect(s.reference != null and s.measured == 0 and s.warmups == 0);
        const cursor = s.cursor;
        const counts = s.counts;
        const winner = p.winnerFor(.mixed);
        try f.signals.requestBegin();
        try f.signals.requestEnd();
        try t.expectEqual(.yielding, try s.tick());
        try t.expectEqual(null, s.reference);
        try t.expectEqual(cursor, s.cursor);
        try t.expectEqualDeep(counts, s.counts);
        try t.expectEqualDeep(winner, p.winnerFor(.mixed));
        const before = f.seen_len;
        try harness.drive(&s, &f);
        try t.expect(f.seen[before].eql(@import("knobs.zig").CandidateConfig.canonical));
        try t.expectEqual(@as(u32, 2), s.counts.tested);
    }
}

test "regression signal time exhaustion refuses new start and poll" {
    for ([_]bool{ true, false }) |starting| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: harness.Fake = .{};
        var s = try f.scheduler(&p, &.{fx.fast150});
        if (!starting) _ = try s.tick();
        s.deadline = f.time + 100;
        f.check_ns = 60;
        const calls = f.starts + f.polls;
        try t.expectEqual(.exhausted, try s.tick());
        try t.expectEqual(calls, f.starts + f.polls);
        try t.expect(!f.active and p.blacklisted.items.len == 0);
    }
}

test "regression grants use current remaining wall and trial time" {
    for ([_]bool{ true, false }) |wall| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: harness.Fake = .{ .pending = true };
        var s = try f.scheduler(&p, &.{fx.fast150});
        _ = try s.tick();
        if (wall) s.deadline = f.time + 200_000 else s.budget.trial_ns = 200_000;
        f.check_ns = 10_000;
        _ = try s.tick();
        const remaining = if (wall) s.deadline - f.bound_time else s.budget.trial_ns - (f.bound_time - s.trial_started);
        try t.expect(f.last_bound <= remaining);
        try s.stop();
    }
}

test "regression callback overrun cancels without blacklisting" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: harness.Fake = .{};
    var s = try f.scheduler(&p, &.{fx.fast150});
    s.deadline = f.time + 100;
    f.callback_ns = 100;
    try t.expectEqual(.exhausted, try s.tick());
    try t.expect(!f.active and p.blacklisted.items.len == 0);
}

test "regression a signal exhausting trial time prevents polling without rejection" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: harness.Fake = .{};
    var s = try f.scheduler(&p, &.{fx.fast150});
    _ = try s.tick();
    s.budget.trial_ns = 100;
    f.check_ns = 60;
    const polls = f.polls;
    try t.expectEqual(.cooldown, try s.tick());
    try t.expectEqual(polls, f.polls);
    try t.expect(!f.active and p.blacklisted.items.len == 0);
    f.check_ns = 0;
    s.budget.trial_ns = std.time.ns_per_ms;
    try harness.drive(&s, &f);
    try t.expect(p.winnerFor(.mixed).?.sealed());
}

test "regression start grant reflects time spent in final signal check" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: harness.Fake = .{};
    var s = try f.scheduler(&p, &.{fx.fast150});
    s.deadline = f.time + 200_000;
    f.check_ns = 10_000;
    _ = try s.tick();
    try t.expect(f.last_bound <= s.deadline - f.bound_time);
    try s.stop();
}

const Concurrent = struct {
    signals: *gov.Signals,
    phase: std.atomic.Value(u8) = .init(0),
    busy: bool = false,
    overlap: bool = false,

    fn worker(self: *Concurrent) void {
        while (self.phase.load(.acquire) != 1) std.atomic.spinLoopHint();
        self.signals.requestBegin() catch |err| {
            self.busy = err == error.Busy;
        };
        self.overlap = self.signals.active_requests.load(.acquire) != 0;
        self.phase.store(2, .release);
    }

    fn shouldYield(ptr: *anyopaque) bool {
        const self: *Concurrent = @ptrCast(@alignCast(ptr));
        if (self.phase.load(.acquire) == 3) {
            self.phase.store(1, .release);
            while (self.phase.load(.acquire) != 2) std.atomic.spinLoopHint();
        }
        return false;
    }

    fn start(_: *anyopaque, _: @import("knobs.zig").CandidateConfig, _: gov.Work, _: u64) gov.TrialError!void {}
    fn poll(_: *anyopaque, _: u64) gov.TrialError!gov.Step {
        return .pending;
    }
    fn cancel(_: *anyopaque) void {}
};

test "regression concurrent admission during a slice is unadmitted until retry" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    var f: harness.Fake = .{};
    var context: Concurrent = .{ .signals = &f.signals };
    const runner: gov.TrialRunner = .{ .ptr = &context, .vtable = &.{
        .should_yield = Concurrent.shouldYield,
        .start = Concurrent.start,
        .poll = Concurrent.poll,
        .cancel = Concurrent.cancel,
    } };
    var s = try gov.Scheduler.init(a, &p, &f.signals, runner, f.clock(), .cuda, .mixed, &.{fx.fast150}, .{}, .{});
    const thread = try std.Thread.spawn(.{}, Concurrent.worker, .{&context});
    context.phase.store(3, .release);
    _ = try s.tick();
    thread.join();
    try t.expect(context.busy and !context.overlap);
    try f.signals.requestBegin();
    try t.expectEqual(@as(u32, 1), f.signals.active_requests.load(.acquire));
    try f.signals.requestEnd();
    try s.stop();
}
