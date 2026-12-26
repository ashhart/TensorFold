//! Structured concurrency: a `Scope` owns the threads it spawns, joins every one, then runs its cleanups LIFO.
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

/// Why a token was cancelled; the first reason sticks and later cancels never overwrite it.
pub const Reason = enum(u8) { none, requested, task_failed, deadline, settled };

/// A shared cancel flag that tasks poll; deadlines compare against a caller-supplied monotonic `now_ns`.
pub const CancelToken = struct {
    state: std.atomic.Value(Reason) = .init(.none),
    deadline_lock: std.atomic.Mutex = .unlocked,
    /// `null` means no deadline, so every `u64`, `maxInt(u64)` included, stays a real deadline value.
    deadline_ns: ?u64 = null,

    pub fn cancel(t: *CancelToken) void {
        t.cancelWith(.requested);
    }

    pub fn cancelWith(t: *CancelToken, why: Reason) void {
        assert(why != .none);
        _ = t.state.cmpxchgStrong(.none, why, .acq_rel, .acquire);
    }

    pub fn isCancelled(t: *const CancelToken) bool {
        return t.state.load(.acquire) != .none;
    }

    pub fn reason(t: *const CancelToken) Reason {
        return t.state.load(.acquire);
    }

    /// Keeps the earliest deadline set so far, so a later, looser deadline never postpones cancellation.
    pub fn setDeadline(t: *CancelToken, deadline_ns: u64) void {
        t.lockDeadline();
        defer t.deadline_lock.unlock();
        if (t.deadline_ns) |current| if (current <= deadline_ns) return;
        t.deadline_ns = deadline_ns;
    }

    /// Cancels with `.deadline` once `now_ns` reaches the deadline; returns whether the token is cancelled.
    pub fn pollDeadline(t: *CancelToken, now_ns: u64) bool {
        if (t.isCancelled()) return true;
        t.lockDeadline();
        const due = if (t.deadline_ns) |deadline_ns| now_ns >= deadline_ns else false;
        t.deadline_lock.unlock();
        if (due) t.cancelWith(.deadline);
        return t.isCancelled();
    }

    pub fn check(t: *const CancelToken) error{Cancelled}!void {
        if (t.isCancelled()) return error.Cancelled;
    }

    fn lockDeadline(t: *CancelToken) void {
        while (!t.deadline_lock.tryLock()) std.Thread.yield() catch {};
    }
};

pub const Options = struct {
    /// Most threads one scope may ever spawn; spawns past it fail with `error.ScopeFull`.
    max_tasks: usize = 64,
    /// A task error cancels the token with `.task_failed` so siblings stop early.
    fail_fast: bool = true,
};

pub const SpawnError = error{ ScopeCancelled, ScopeFull, OutOfMemory } || std.Thread.SpawnError;

const Cleanup = struct {
    ctx: *anyopaque,
    run: *const fn (*anyopaque) void,
};

/// Owns spawned threads and cleanups; it must not move after the first `spawn`, and only its owner may wait.
pub const Scope = struct {
    gpa: Allocator,
    options: Options,
    token: CancelToken = .{},
    mutex: std.atomic.Mutex = .unlocked,
    threads: std.ArrayList(std.Thread) = .empty,
    cleanups: std.ArrayList(Cleanup) = .empty,
    first_error: ?anyerror = null,
    live: std.atomic.Value(usize) = .init(0),
    closing: bool = false,
    joined: usize = 0,

    pub fn init(gpa: Allocator, options: Options) Scope {
        return .{ .gpa = gpa, .options = options };
    }

    /// Runs `@call(.auto, func, args)` on a new thread; `func` returns `void` or an error union of `void`.
    pub fn spawn(s: *Scope, comptime func: anytype, args: anytype) SpawnError!void {
        const Task = Runner(func, @TypeOf(args));
        s.lock();
        defer s.mutex.unlock();
        if (s.closing or s.token.isCancelled()) return error.ScopeCancelled;
        if (s.threads.items.len >= s.options.max_tasks) return error.ScopeFull;
        try s.threads.ensureUnusedCapacity(s.gpa, 1);
        _ = s.live.fetchAdd(1, .acq_rel);
        const thread = std.Thread.spawn(.{}, Task.run, .{ s, args }) catch |err| {
            _ = s.live.fetchSub(1, .acq_rel);
            return err;
        };
        s.threads.appendAssumeCapacity(thread);
    }

    /// Registers `func(ctx)` to run after every thread has joined, newest first; on error nothing is registered.
    pub fn deferCleanup(s: *Scope, ctx: anytype, comptime func: fn (@TypeOf(ctx)) void) Allocator.Error!void {
        const Thunk = struct {
            fn run(p: *anyopaque) void {
                func(@ptrCast(@alignCast(p)));
            }
        };
        s.lock();
        defer s.mutex.unlock();
        try s.cleanups.append(s.gpa, .{ .ctx = ctx, .run = Thunk.run });
    }

    pub fn cancel(s: *Scope) void {
        s.token.cancel();
    }

    pub fn isCancelled(s: *const Scope) bool {
        return s.token.isCancelled();
    }

    /// Threads spawned and not yet returned from their task.
    pub fn active(s: *const Scope) usize {
        return s.live.load(.acquire);
    }

    /// Closes the scope, joins every thread, runs every cleanup, then returns the first task error.
    pub fn wait(s: *Scope) anyerror!void {
        s.joinAll();
        s.runCleanups();
        if (s.first_error) |err| return err;
    }

    /// Cancels unless `wait` already ran, then joins, cleans up and frees; calling it again does nothing.
    pub fn deinit(s: *Scope) void {
        s.lock();
        const waited = s.closing;
        s.mutex.unlock();
        if (!waited) s.token.cancel();
        s.joinAll();
        s.runCleanups();
        s.threads.deinit(s.gpa);
        s.threads = .empty;
        s.joined = 0;
        s.cleanups.deinit(s.gpa);
        s.cleanups = .empty;
    }

    fn lock(s: *Scope) void {
        while (!s.mutex.tryLock()) std.Thread.yield() catch {};
    }

    fn fail(s: *Scope, err: anyerror) void {
        s.lock();
        if (s.first_error == null) s.first_error = err;
        s.mutex.unlock();
        if (s.options.fail_fast) s.token.cancelWith(.task_failed);
    }

    fn joinAll(s: *Scope) void {
        s.lock();
        s.closing = true;
        const threads = s.threads.items;
        s.mutex.unlock();
        // A closed scope refuses spawns, so this slice is final and only the owner advances `joined`.
        for (threads[s.joined..]) |thread| thread.join();
        s.joined = threads.len;
    }

    fn runCleanups(s: *Scope) void {
        while (true) {
            s.lock();
            const cleanup = s.cleanups.pop();
            s.mutex.unlock();
            const c = cleanup orelse return;
            c.run(c.ctx);
        }
    }

    fn Runner(comptime func: anytype, comptime Args: type) type {
        const Result = @typeInfo(@TypeOf(func)).@"fn".return_type.?;
        const bad = "Scope.spawn: a task must return void or !void";
        const fallible = switch (@typeInfo(Result)) {
            .void => false,
            .error_union => |eu| eu.payload == void or @compileError(bad),
            else => @compileError(bad),
        };
        return struct {
            fn run(s: *Scope, args: Args) void {
                defer _ = s.live.fetchSub(1, .acq_rel);
                if (fallible) {
                    @call(.auto, func, args) catch |err| s.fail(err);
                } else {
                    @call(.auto, func, args);
                }
            }
        };
    }
};

/// Runs `func(token, item)` per item on its own thread; the first failure cancels the rest and is returned.
pub fn all(gpa: Allocator, comptime T: type, items: []const T, comptime func: anytype) anyerror!void {
    var s: Scope = .init(gpa, .{ .max_tasks = items.len });
    defer s.deinit();
    for (items) |item| s.spawn(func, .{ &s.token, item }) catch |err| switch (err) {
        error.ScopeCancelled => break,
        else => |e| return e,
    };
    return s.wait();
}

/// Runs `func(token, item)` for every item; the first to succeed wins and cancels the rest with `.settled`.
pub fn race(gpa: Allocator, comptime T: type, items: []const T, comptime func: anytype) anyerror!usize {
    const none = std.math.maxInt(usize);
    const Race = struct {
        scope: Scope,
        winner: std.atomic.Value(usize) = .init(none),

        fn run(r: *@This(), index: usize, item: T) anyerror!void {
            try func(&r.scope.token, item);
            if (r.winner.cmpxchgStrong(none, index, .acq_rel, .acquire) != null) return;
            r.scope.token.cancelWith(.settled);
        }
    };
    var r: Race = .{ .scope = .init(gpa, .{ .max_tasks = items.len, .fail_fast = false }) };
    defer r.scope.deinit();
    for (items, 0..) |item, i| r.scope.spawn(Race.run, .{ &r, i, item }) catch |err| switch (err) {
        error.ScopeCancelled => break,
        else => |e| return e,
    };
    r.scope.wait() catch |err| {
        if (r.winner.load(.acquire) == none) return err;
    };
    const winner = r.winner.load(.acquire);
    return if (winner == none) error.NoWinner else winner;
}

test {
    _ = @import("scope_test.zig");
}
