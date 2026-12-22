//! A prompt-only request (an embedding or a readout) submitted and waited on until the engine's terminal event.
const std = @import("std");
const api = @import("engine_api");

/// The terminal events' sink: the finish reason, and whether any token came (a prompt-only reply has none).
pub const Completion = struct {
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    reason: ?api.Reason = null,
    unexpected_tokens: bool = false,

    pub fn event(ptr: *anyopaque, _: api.Id, value: *const api.Event) void {
        const c: *Completion = @ptrCast(@alignCast(ptr));
        c.mutex.lockUncancelable(c.io);
        defer c.mutex.unlock(c.io);
        switch (value.*) {
            .tokens => |tokens| c.unexpected_tokens = c.unexpected_tokens or tokens.len != 0,
            .finished => |f| c.reason = f.reason,
            else => {},
        }
    }
};

/// How the request ended: its answer is in its output (`length` and no token), it failed, or it was cancelled.
pub const Ended = enum { done, failed, cancelled };

/// The wait's pacing: `fast_polls` at 1 ms, then 4 ms, 8 ms and 10 ms; a cancel is re-sent every `recancel_ms`.
pub const Pace = struct {
    fast_polls: u32 = 32,
    slow_polls: u32 = 16,
    max_ms: u32 = 10,
    recancel_ms: u32 = 100,

    /// The sleep after poll `n` (from 0): 1 ms while fast, then 4 and 8 ms for `slow_polls` each, then `max_ms`.
    pub fn delayMs(p: Pace, n: u32) u32 {
        if (n < p.fast_polls) return 1;
        const step = (n - p.fast_polls) / @max(p.slow_polls, 1);
        const ms: u32 = if (step == 0) 4 else if (step == 1) 8 else p.max_ms;
        return @min(ms, p.max_ms);
    }
};

/// Submits `ask` and polls for its finish; a gone client cancels it (re-sent), and the wait outlasts the engine.
pub fn run(engine: api.Engine, io: std.Io, id: api.Id, ask: *const api.Request, gone: anytype) api.SubmitError!Ended {
    const pace: Pace = .{};
    var done: Completion = .{ .io = io };
    try engine.submit(id, ask, .{ .ctx = &done, .event = Completion.event });
    var cancelling = false;
    var polls: u32 = 0;
    var since_cancel_ms: u32 = 0;
    while (true) {
        done.mutex.lockUncancelable(io);
        const reason = done.reason;
        const bad = done.unexpected_tokens;
        done.mutex.unlock(io);
        if (reason) |why| {
            if (cancelling or why == .cancelled) return .cancelled;
            return if (why != .length or bad) .failed else .done;
        }
        if (cancelling and since_cancel_ms >= pace.recancel_ms) {
            engine.cancel(id); // an early cancel can race the engine's admission, which ignores unknown ids
            since_cancel_ms = 0;
        }
        if (!cancelling and gone.check()) {
            engine.cancel(id);
            cancelling = true;
        }
        const ms = pace.delayMs(polls);
        polls +|= 1;
        if (cancelling) since_cancel_ms +|= ms;
        std.Io.sleep(io, .fromMilliseconds(ms), .awake) catch {};
    }
}

const t = std.testing;

const Fake = struct {
    mode: enum { now, tokens, empty_tokens, stop, failed, cancelled, later, never } = .now,
    finish_after_ms: u32 = 0,
    ignore_cancels: u32 = 0,
    final: api.Reason = .cancelled,
    submits: usize = 0,
    cancels: std.atomic.Value(u32) = .init(0),
    honoured: bool = false,
    sink: api.Sink = undefined,
    id: api.Id = 0,
    thread: ?std.Thread = null,
    last_write_alive: bool = false,
    output: ?*u32 = null,

    fn engine(f: *Fake) api.Engine {
        return .{ .ctx = f, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn cast(ptr: *anyopaque) *Fake {
        return @ptrCast(@alignCast(ptr));
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .text_generation = false, .context_window = 64 };
    }
    fn finish(f: *Fake, reason: api.Reason) void {
        f.sink.event(f.sink.ctx, f.id, &.{ .finished = .{ .reason = reason } });
    }
    fn submit(ptr: *anyopaque, id: api.Id, ask: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const f = cast(ptr);
        f.submits += 1;
        if (ask.max_tokens != 0) return error.InvalidRequest;
        f.sink = sink;
        f.id = id;
        switch (f.mode) {
            .now => f.finish(.length),
            .tokens => {
                sink.event(sink.ctx, id, &.{ .tokens = &.{120} });
                f.finish(.length);
            },
            .empty_tokens => {
                sink.event(sink.ctx, id, &.{ .tokens = &.{} });
                f.finish(.length);
            },
            .stop => f.finish(.stop),
            .failed => f.finish(.failed),
            .cancelled => f.finish(.cancelled),
            .later => f.thread = std.Thread.spawn(.{}, later, .{f}) catch return error.Busy,
            .never => {},
        }
    }
    fn later(f: *Fake) void {
        // A coarse system timer can wake a sleep before the requested awake time has elapsed.
        const start = std.Io.Clock.awake.now(t.io);
        for (0..1000) |_| {
            const ms = elapsedMs(start);
            if (ms >= f.finish_after_ms) break;
            std.Io.sleep(t.io, .fromMilliseconds(@intCast(f.finish_after_ms - ms)), .awake) catch @panic("sleep failed");
        } else @panic("awake clock did not reach the requested delay");
        if (f.output) |o| o.* = 42;
        f.last_write_alive = true;
        f.finish(.length);
    }
    fn cancel(ptr: *anyopaque, id: api.Id) void {
        const f = cast(ptr);
        const n = f.cancels.fetchAdd(1, .seq_cst) + 1;
        if (id != f.id or f.honoured or n <= f.ignore_cancels or f.mode != .never) return;
        f.honoured = true;
        f.thread = std.Thread.spawn(.{}, cancelLater, .{f}) catch return f.finish(f.final);
    }
    fn cancelLater(f: *Fake) void {
        std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
        if (f.output) |o| o.* = 7;
        f.last_write_alive = true;
        f.finish(f.final);
    }
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn join(f: *Fake) void {
        if (f.thread) |th| th.join();
        f.thread = null;
    }
};

const Present = struct {
    checks: *u32,
    pub fn check(p: @This()) bool {
        p.checks.* += 1;
        return false;
    }
};

const Gone = struct {
    pub fn check(_: @This()) bool {
        return true;
    }
};

const prompt_ask: api.Request = .{ .prompt = &.{ 1, 2, 3, 4 }, .max_tokens = 0, .drafts = false };

fn elapsedMs(from: std.Io.Timestamp) u64 {
    const ns = from.durationTo(std.Io.Clock.awake.now(t.io)).toNanoseconds();
    return @intCast(@divTrunc(@max(ns, 0), std.time.ns_per_ms));
}

test "prompt-only wait: a finished request returns its exact end without polling or cancelling" {
    const Case = struct { mode: @FieldType(Fake, "mode"), ended: Ended };
    const cases = [_]Case{
        .{ .mode = .now, .ended = .done },
        .{ .mode = .empty_tokens, .ended = .done },
        .{ .mode = .tokens, .ended = .failed },
        .{ .mode = .stop, .ended = .failed },
        .{ .mode = .failed, .ended = .failed },
        .{ .mode = .cancelled, .ended = .cancelled },
    };
    for (cases) |c| {
        var f: Fake = .{ .mode = c.mode };
        var checks: u32 = 0;
        try t.expectEqual(c.ended, try run(f.engine(), t.io, 3, &prompt_ask, Present{ .checks = &checks }));
        try t.expectEqual(@as(u32, 0), checks);
        try t.expectEqual(@as(u32, 0), f.cancels.load(.seq_cst));
        try t.expectEqual(@as(usize, 1), f.submits);
    }
}

test "prompt-only wait: a refused submit returns its error and never cancels" {
    var f: Fake = .{};
    var checks: u32 = 0;
    const long: api.Request = .{ .prompt = &.{ 1, 2 }, .max_tokens = 1, .drafts = false };
    try t.expectError(error.InvalidRequest, run(f.engine(), t.io, 3, &long, Present{ .checks = &checks }));
    try t.expectEqual(@as(u32, 0), checks);
    try t.expectEqual(@as(u32, 0), f.cancels.load(.seq_cst));
}

test "prompt-only wait: polls back off from 1 ms to 10 ms in bounded steps" {
    const p: Pace = .{};
    var total: u64 = 0;
    for (0..32) |n| try t.expectEqual(@as(u32, 1), p.delayMs(@intCast(n)));
    for (32..48) |n| try t.expectEqual(@as(u32, 4), p.delayMs(@intCast(n)));
    for (48..64) |n| try t.expectEqual(@as(u32, 8), p.delayMs(@intCast(n)));
    for ([_]u32{ 64, 65, 1000, std.math.maxInt(u32) }) |n| try t.expectEqual(@as(u32, 10), p.delayMs(n));
    for (0..164) |n| total += p.delayMs(@intCast(n));
    try t.expectEqual(@as(u64, 32 + 64 + 128 + 1000), total);
    const tight: Pace = .{ .fast_polls = 0, .slow_polls = 0, .max_ms = 2 };
    for ([_]u32{ 0, 1, 2, 100 }) |n| try t.expect(tight.delayMs(n) >= 1 and tight.delayMs(n) <= 2);
}

test "prompt-only wait: a long request is polled at most about every 10 ms after its fast start" {
    var f: Fake = .{ .mode = .later, .finish_after_ms = 300 };
    defer f.join();
    var out: u32 = 0;
    f.output = &out;
    var checks: u32 = 0;
    const start = std.Io.Clock.awake.now(t.io);
    try t.expectEqual(Ended.done, try run(f.engine(), t.io, 3, &prompt_ask, Present{ .checks = &checks }));
    const ms = elapsedMs(start);
    try t.expect(f.last_write_alive and out == 42);
    try t.expect(ms >= 300);
    try t.expect(checks <= 64 + 1 + ms / 10);
    try t.expect(checks < 200);
    try t.expectEqual(@as(u32, 0), f.cancels.load(.seq_cst));
}

test "prompt-only wait: a gone client cancels at once, re-sends the cancel and waits for the engine's last write" {
    for ([_]u32{ 0, 1, 3 }) |ignored| {
        var f: Fake = .{ .mode = .never, .ignore_cancels = ignored };
        defer f.join();
        var out: u32 = 0;
        f.output = &out;
        const start = std.Io.Clock.awake.now(t.io);
        try t.expectEqual(Ended.cancelled, try run(f.engine(), t.io, 5, &prompt_ask, Gone{}));
        const ms = elapsedMs(start);
        try t.expect(f.honoured and f.last_write_alive and out == 7);
        try t.expectEqual(ignored + 1, f.cancels.load(.seq_cst));
        try t.expect(ms >= 100 * @as(u64, ignored));
        try t.expect(f.cancels.load(.seq_cst) <= 1 + ms / 100);
    }
}

test "prompt-only wait: once cancelling, any finish counts as cancelled" {
    for ([_]api.Reason{ .length, .stop, .failed, .cancelled }) |reason| {
        var f: Fake = .{ .mode = .never, .ignore_cancels = 1, .final = reason };
        defer f.join();
        try t.expectEqual(Ended.cancelled, try run(f.engine(), t.io, 9, &prompt_ask, Gone{}));
        try t.expectEqual(@as(u32, 2), f.cancels.load(.seq_cst));
    }
}

test "prompt-only wait: a client that leaves mid-request cancels then, not before" {
    const Leaves = struct {
        checks: *u32,
        pub fn check(l: @This()) bool {
            l.checks.* += 1;
            return l.checks.* >= 40;
        }
    };
    var f: Fake = .{ .mode = .never };
    defer f.join();
    var checks: u32 = 0;
    try t.expectEqual(Ended.cancelled, try run(f.engine(), t.io, 2, &prompt_ask, Leaves{ .checks = &checks }));
    try t.expectEqual(@as(u32, 40), checks);
    try t.expectEqual(@as(u32, 1), f.cancels.load(.seq_cst));
}
