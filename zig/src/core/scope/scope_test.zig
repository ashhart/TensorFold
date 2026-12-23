//! Deterministic Scope tests: every wait is on an atomic counter or the cancel token, never on wall-clock time.
const std = @import("std");
const scope = @import("root.zig");
const Scope = scope.Scope;
const CancelToken = scope.CancelToken;
const Reason = scope.Reason;
const testing = std.testing;
const gpa = testing.allocator;
const Counter = std.atomic.Value(usize);

fn spinUntil(c: *const Counter, n: usize) void {
    while (c.load(.acquire) < n) std.Thread.yield() catch {};
}

fn spinCancelled(t: *const CancelToken) void {
    while (!t.isCancelled()) std.Thread.yield() catch {};
}

const Probe = struct {
    started: Counter = .init(0),
    running: Counter = .init(0),
    exited: Counter = .init(0),
    saw_cancel: Counter = .init(0),

    fn enter(p: *Probe) void {
        _ = p.running.fetchAdd(1, .acq_rel);
        _ = p.started.fetchAdd(1, .acq_rel);
    }

    fn leave(p: *Probe) void {
        _ = p.exited.fetchAdd(1, .acq_rel);
        _ = p.running.fetchSub(1, .acq_rel);
    }
};

fn succeed(p: *Probe, sum: *Counter, v: usize) void {
    p.enter();
    defer p.leave();
    _ = sum.fetchAdd(v, .acq_rel);
}

fn failAfterAll(p: *Probe, n: usize) error{Boom}!void {
    p.enter();
    defer p.leave();
    spinUntil(&p.started, n);
    return error.Boom;
}

fn awaitCancel(p: *Probe, t: *const CancelToken) error{Cancelled}!void {
    p.enter();
    defer p.leave();
    spinCancelled(t);
    _ = p.saw_cancel.fetchAdd(1, .acq_rel);
    return error.Cancelled;
}

fn awaitCancelQuiet(p: *Probe, t: *const CancelToken) void {
    awaitCancel(p, t) catch {};
}

/// Cleanups run on the owner thread, so the log needs no atomics; it records what each cleanup observed.
const Log = struct {
    order: [16]usize = undefined,
    len: usize = 0,
    max_running: usize = 0,
    max_active: usize = 0,
    min_exited: usize = std.math.maxInt(usize),
};

const Entry = struct {
    log: *Log,
    probe: *Probe,
    scope: *Scope,
    id: usize,

    fn run(e: *Entry) void {
        e.log.order[e.log.len] = e.id;
        e.log.len += 1;
        e.log.max_running = @max(e.log.max_running, e.probe.running.load(.acquire));
        e.log.max_active = @max(e.log.max_active, e.scope.active());
        e.log.min_exited = @min(e.log.min_exited, e.probe.exited.load(.acquire));
    }
};

fn register(s: *Scope, entries: []Entry, log: *Log, probe: *Probe, first: usize) !void {
    for (entries, first..) |*e, id| {
        e.* = .{ .log = log, .probe = probe, .scope = s, .id = id };
        try s.deferCleanup(e, Entry.run);
    }
}

test "all tasks succeed, every thread joins, then cleanups run newest first; deinit is idempotent" {
    var probe: Probe = .{};
    var sum: Counter = .init(0);
    var log: Log = .{};
    var entries: [4]Entry = undefined;
    var s: Scope = .init(gpa, .{ .max_tasks = 8 });
    defer s.deinit();
    try register(&s, entries[0..2], &log, &probe, 0);
    for (1..5) |v| try s.spawn(succeed, .{ &probe, &sum, v });
    try register(&s, entries[2..4], &log, &probe, 2);
    for (5..9) |v| try s.spawn(succeed, .{ &probe, &sum, v });
    try testing.expectError(error.ScopeFull, s.spawn(succeed, .{ &probe, &sum, 9 }));
    try s.wait();
    try testing.expectEqual(36, sum.load(.acquire));
    try testing.expectEqualSlices(usize, &.{ 3, 2, 1, 0 }, log.order[0..log.len]);
    try testing.expectEqual(0, log.max_active);
    try testing.expectEqual(8, log.min_exited);
    try testing.expectError(error.ScopeCancelled, s.spawn(succeed, .{ &probe, &sum, 1 }));
    s.deinit();
    try testing.expectEqual(Reason.none, s.token.reason());
    try testing.expectEqual(4, log.len);
}

test "first error cancels siblings, waits for all of them, then cleans up and returns that error" {
    var probe: Probe = .{};
    var log: Log = .{};
    var entries: [3]Entry = undefined;
    var s: Scope = .init(gpa, .{});
    defer s.deinit();
    try register(&s, &entries, &log, &probe, 0);
    for (0..3) |_| try s.spawn(awaitCancel, .{ &probe, &s.token });
    try s.spawn(failAfterAll, .{ &probe, 4 });
    // Siblings fail only after observing the cancel that follows the recorded error, so `Boom` always wins.
    try testing.expectError(error.Boom, s.wait());
    try testing.expectEqual(3, probe.saw_cancel.load(.acquire));
    try testing.expectEqual(4, probe.exited.load(.acquire));
    try testing.expectEqual(Reason.task_failed, s.token.reason());
    try testing.expectEqualSlices(usize, &.{ 2, 1, 0 }, log.order[0..log.len]);
    try testing.expectEqual(4, log.min_exited);
}

fn awaitFirstExit(p: *Probe, t: *const CancelToken) void {
    p.enter();
    defer p.leave();
    spinUntil(&p.exited, 1);
    if (t.isCancelled()) _ = p.saw_cancel.fetchAdd(1, .acq_rel);
}

test "fail_fast = false records the error without cancelling siblings" {
    var probe: Probe = .{};
    var s: Scope = .init(gpa, .{ .fail_fast = false });
    defer s.deinit();
    for (0..3) |_| try s.spawn(awaitFirstExit, .{ &probe, &s.token });
    try s.spawn(failAfterAll, .{ &probe, 4 });
    try testing.expectError(error.Boom, s.wait());
    try testing.expectEqual(0, probe.saw_cancel.load(.acquire));
    try testing.expectEqual(Reason.none, s.token.reason());
}

test "external cancel stops workers cleanly and rejects late spawns" {
    var probe: Probe = .{};
    var sum: Counter = .init(0);
    var s: Scope = .init(gpa, .{});
    defer s.deinit();
    for (0..4) |_| try s.spawn(awaitCancelQuiet, .{ &probe, &s.token });
    spinUntil(&probe.started, 4);
    s.cancel();
    try testing.expectError(error.ScopeCancelled, s.spawn(succeed, .{ &probe, &sum, 1 }));
    try s.wait();
    try testing.expectEqual(4, probe.saw_cancel.load(.acquire));
    try testing.expectEqual(0, probe.running.load(.acquire));
    try testing.expectEqual(Reason.requested, s.token.reason());
}

fn bailEarly(probe: *Probe, log: *Log, n: usize, wait_started: bool) !void {
    var entries: [8]Entry = undefined;
    var s: Scope = .init(gpa, .{});
    defer s.deinit();
    try register(&s, entries[0..n], log, probe, 0);
    for (0..n) |_| try s.spawn(awaitCancelQuiet, .{ probe, &s.token });
    if (wait_started) spinUntil(&probe.started, n);
    return error.Bail;
}

test "early return through defer deinit joins every thread and runs every cleanup" {
    for ([_]bool{ true, false }) |wait_started| {
        var probe: Probe = .{};
        var log: Log = .{};
        try testing.expectError(error.Bail, bailEarly(&probe, &log, 6, wait_started));
        try testing.expectEqual(0, probe.running.load(.acquire));
        try testing.expectEqual(6, probe.exited.load(.acquire));
        try testing.expectEqualSlices(usize, &.{ 5, 4, 3, 2, 1, 0 }, log.order[0..log.len]);
        try testing.expectEqual(0, log.max_running);
    }
}

fn untilDeadline(p: *Probe, t: *CancelToken, clock: *const Counter) void {
    p.enter();
    defer p.leave();
    while (!t.pollDeadline(clock.load(.acquire))) std.Thread.yield() catch {};
}

test "deadline cancels from a caller-supplied clock" {
    var t: CancelToken = .{};
    try testing.expect(!t.pollDeadline(std.math.maxInt(u64) - 1));
    t.setDeadline(1000);
    try testing.expect(!t.pollDeadline(999));
    try testing.expect(t.pollDeadline(1000));
    t.cancel();
    try testing.expectEqual(Reason.deadline, t.reason());
    try testing.expectError(error.Cancelled, t.check());
    var probe: Probe = .{};
    var clock: Counter = .init(0);
    var s: Scope = .init(gpa, .{});
    defer s.deinit();
    s.token.setDeadline(50);
    for (0..3) |_| try s.spawn(untilDeadline, .{ &probe, &s.token, &clock });
    spinUntil(&probe.started, 3);
    clock.store(49, .release);
    try testing.expect(!s.isCancelled());
    clock.store(50, .release);
    try s.wait();
    try testing.expectEqual(Reason.deadline, s.token.reason());
    try testing.expectEqual(3, probe.exited.load(.acquire));
}

test "an unset deadline never cancels, even when polled at 0, maxInt(u64) - 1 or maxInt(u64)" {
    const max = std.math.maxInt(u64);
    for ([_]u64{ 0, max - 1, max }) |now| {
        var t: CancelToken = .{};
        try testing.expect(!t.pollDeadline(now));
        try testing.expectEqual(Reason.none, t.reason());
    }
    var t: CancelToken = .{};
    for ([_]u64{ 0, max - 1, max, max, 0 }) |now| try testing.expect(!t.pollDeadline(now));
    try testing.expectEqual(Reason.none, t.reason());
    try t.check();
}

test "an explicit maxInt(u64) deadline fires at maxInt(u64) and not one tick earlier" {
    const max = std.math.maxInt(u64);
    var t: CancelToken = .{};
    t.setDeadline(max);
    try testing.expect(!t.pollDeadline(0));
    try testing.expect(!t.pollDeadline(max - 1));
    try testing.expectEqual(Reason.none, t.reason());
    try testing.expect(t.pollDeadline(max));
    try testing.expectEqual(Reason.deadline, t.reason());
    try testing.expect(t.pollDeadline(0));
}

fn expectFiresAt(t: *CancelToken, at: u64) !void {
    try testing.expect(!t.pollDeadline(at - 1));
    try testing.expectEqual(Reason.none, t.reason());
    try testing.expect(t.pollDeadline(at));
    try testing.expectEqual(Reason.deadline, t.reason());
}

test "setDeadline keeps the earliest deadline whichever order maxInt(u64) and 100 arrive in" {
    const max = std.math.maxInt(u64);
    var tighten: CancelToken = .{};
    tighten.setDeadline(max);
    tighten.setDeadline(100);
    try expectFiresAt(&tighten, 100);
    var keep: CancelToken = .{};
    keep.setDeadline(100);
    keep.setDeadline(max);
    try expectFiresAt(&keep, 100);
    var zero: CancelToken = .{};
    zero.setDeadline(max);
    zero.setDeadline(0);
    try testing.expect(zero.pollDeadline(0));
    try testing.expectEqual(Reason.deadline, zero.reason());
}

const DeadlineRace = struct {
    token: CancelToken = .{},
    go: Counter = .init(0),
    setters_done: Counter = .init(0),
    early: Counter = .init(0),

    fn set(r: *DeadlineRace, deadline_ns: u64) void {
        spinUntil(&r.go, 1);
        for (0..64) |_| r.token.setDeadline(deadline_ns);
        _ = r.setters_done.fetchAdd(1, .acq_rel);
    }

    fn poll(r: *DeadlineRace, setters: usize) void {
        spinUntil(&r.go, 1);
        while (r.setters_done.load(.acquire) < setters) {
            if (r.token.pollDeadline(99)) _ = r.early.fetchAdd(1, .acq_rel);
            std.Thread.yield() catch {};
        }
    }
};

test "concurrent setDeadline calls with maxInt(u64) keep the earliest deadline and polls never fire early" {
    const max = std.math.maxInt(u64);
    const deadlines = [_]u64{ max, 100, max - 1, 1000, max, 101, max };
    var r: DeadlineRace = .{};
    var s: Scope = .init(gpa, .{});
    defer s.deinit();
    for (deadlines) |d| try s.spawn(DeadlineRace.set, .{ &r, d });
    for (0..3) |_| try s.spawn(DeadlineRace.poll, .{ &r, deadlines.len });
    r.go.store(1, .release);
    try s.wait();
    try testing.expectEqual(0, r.early.load(.acquire));
    try expectFiresAt(&r.token, 100);
}

const Job = struct { probe: *Probe, sum: *Counter, v: usize = 0, outcome: enum { add, boom, wait, lose, win } };

fn runJob(t: *const CancelToken, j: Job) !void {
    j.probe.enter();
    defer j.probe.leave();
    switch (j.outcome) {
        .add => _ = j.sum.fetchAdd(j.v, .acq_rel),
        .boom => return error.Boom,
        .wait => {
            spinCancelled(t);
            return error.Cancelled;
        },
        .lose => return error.Lost,
        .win => {
            spinUntil(&j.probe.exited, 1);
            try t.check();
        },
    }
}

test "all joins every item and returns the first failure" {
    var probe: Probe = .{};
    var sum: Counter = .init(0);
    var ok: [5]Job = undefined;
    for (&ok, 1..) |*j, v| j.* = .{ .probe = &probe, .sum = &sum, .v = v, .outcome = .add };
    try scope.all(gpa, Job, &ok, runJob);
    try testing.expectEqual(15, sum.load(.acquire));

    const w: Job = .{ .probe = &probe, .sum = &sum, .outcome = .wait };
    const bad = [_]Job{ w, w, .{ .probe = &probe, .sum = &sum, .outcome = .boom }, w };
    try testing.expectError(error.Boom, scope.all(gpa, Job, &bad, runJob));
    try testing.expectEqual(0, probe.running.load(.acquire));
}

test "race returns the first success, cancels the rest, and reports failure when nobody wins" {
    var probe: Probe = .{};
    var sum: Counter = .init(0);
    const base: Job = .{ .probe = &probe, .sum = &sum, .outcome = .wait };
    var field = [_]Job{ base, base, base, base };
    field[0].outcome = .lose;
    field[2].outcome = .win;
    try testing.expectEqual(2, try scope.race(gpa, Job, &field, runJob));
    try testing.expectEqual(0, probe.running.load(.acquire));

    const lost = [_]Job{.{ .probe = &probe, .sum = &sum, .outcome = .lose }};
    try testing.expectError(error.Lost, scope.race(gpa, Job, &lost, runJob));
    try testing.expectError(error.NoWinner, scope.race(gpa, Job, &.{}, runJob));
}

fn spawnSibling(s: *Scope, p: *Probe, sum: *Counter) !void {
    p.enter();
    defer p.leave();
    try s.spawn(succeed, .{ p, sum, 7 });
}

test "a task may spawn into its own scope before it closes" {
    var probe: Probe = .{};
    var sum: Counter = .init(0);
    var s: Scope = .init(gpa, .{});
    defer s.deinit();
    try s.spawn(spawnSibling, .{ &s, &probe, &sum });
    spinUntil(&probe.started, 2);
    try s.wait();
    try testing.expectEqual(7, sum.load(.acquire));
    try testing.expectEqual(2, probe.exited.load(.acquire));
}

test "32 rounds of spawn, cancel, fail and early exit leave no thread or allocation behind" {
    for (0..32) |round| {
        var probe: Probe = .{};
        var sum: Counter = .init(0);
        var log: Log = .{};
        var entries: [3]Entry = undefined;
        const n = 2 + round % 7;
        {
            var s: Scope = .init(gpa, .{});
            defer s.deinit();
            try register(&s, &entries, &log, &probe, 0);
            switch (round % 4) {
                0 => {
                    for (0..n) |_| try s.spawn(awaitCancelQuiet, .{ &probe, &s.token });
                    s.cancel();
                    try s.wait();
                },
                1 => {
                    for (1..n) |_| try s.spawn(awaitCancel, .{ &probe, &s.token });
                    try s.spawn(failAfterAll, .{ &probe, n });
                    try testing.expectError(error.Boom, s.wait());
                },
                2 => for (0..n) |_| try s.spawn(awaitCancelQuiet, .{ &probe, &s.token }),
                else => {
                    for (0..n) |v| try s.spawn(succeed, .{ &probe, &sum, v });
                    try s.wait();
                    try testing.expectEqual(n * (n - 1) / 2, sum.load(.acquire));
                },
            }
        }
        try testing.expectEqual(0, probe.running.load(.acquire));
        try testing.expectEqual(n, probe.exited.load(.acquire));
        try testing.expectEqualSlices(usize, &.{ 2, 1, 0 }, log.order[0..log.len]);
        try testing.expectEqual(n, log.min_exited);
    }
}
