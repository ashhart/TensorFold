//! The CPU pool's generation barrier: a caller and two workers in every interleaving of jobs, wraps and deinit.
const std = @import("std");
const mc = @import("root.zig");

// Generations shrink to two bits: jobs take 0 and 1, the two wraps 2 and 3, as `cpu_pool.zig` does in u32.
const Gen = u2;
const wrap_a: Gen = 3;
const wrap_b: Gen = 2;
const workers = 2;
const job_size = 2;

const Variant = struct {
    /// Never alternate the wrap: the single-sentinel ABA found in review of #11516.
    one_wrap: bool = false,
    /// Shut down by adding one to the generation instead of storing the next wrap.
    bump_shutdown: bool = false,
    /// Let the caller shut the pool down; without it only jobs and wraps run.
    deinit: bool = true,
};

const Caller = enum { idle, barrier, job, joining, done };
const Pc = enum { check, gate, asleep, claim, task, exited };
const Worker = struct { pc: Pc = .check, seen: Gen = 0 };

const Pool = struct {
    caller: Caller = .idle,
    generation: Gen = 0,
    wrap: Gen = wrap_a,
    unwrapped: u2 = 0,
    stop: bool = false,
    /// The job generation the claim counter is tagged with, its unclaimed indices and its unfinished ones.
    tag: Gen = 0,
    open: u2 = 0,
    pending: u2 = 0,
    worker: [workers]Worker = @splat(.{}),
    /// A history bit: some worker acknowledged a barrier that had no acknowledgement left to take.
    over_ack: bool = false,
};

const Kind = enum { run, barrier_done, caller_task, job_done, shutdown, joined, exit, wait, ack, take_job, sleep, wake, claim, finish, leave };

const Move = struct {
    kind: Kind,
    /// The worker taking the step; null for the caller.
    who: ?u1 = null,

    pub fn format(m: Move, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (m.who) |i| try w.print("w{d} {s}", .{ i, @tagName(m.kind) }) else try w.print("caller {s}", .{@tagName(m.kind)});
    }
};

fn PoolModel(comptime variant: Variant) type {
    return struct {
        pub const State = Pool;
        pub const Action = Move;

        pub fn next(s: Pool, out: *mc.Successors(Pool, Move)) !void {
            try idleSteps(s, out);
            if (callerStep(s)) |t| try out.emit(.{ .kind = t.kind }, t.state);
            for (0..workers) |i| if (workerStep(s, @intCast(i))) |t| try out.emit(.{ .kind = t.kind, .who = @intCast(i) }, t.state);
        }

        const Taken = struct { kind: Kind, state: Pool };

        fn callerStep(s: Pool) ?Taken {
            var t = s;
            switch (s.caller) {
                .idle => return null,
                .barrier => {
                    if (s.unwrapped != 0) return null;
                    if (!variant.one_wrap) t.wrap = if (s.wrap == wrap_a) wrap_b else wrap_a;
                    openJob(&t, 0);
                    return .{ .kind = .barrier_done, .state = t };
                },
                .job => if (s.open > 0) {
                    t.open -= 1;
                    t.pending -= 1;
                    return .{ .kind = .caller_task, .state = t };
                } else if (s.pending == 0) {
                    t.caller = .idle;
                    return .{ .kind = .job_done, .state = t };
                } else return null,
                .joining => {
                    for (s.worker) |w| if (w.pc != .exited) return null;
                    t.caller = .done;
                    return .{ .kind = .joined, .state = t };
                },
                .done => return null,
            }
        }

        // An idle caller either runs the next job or shuts the pool down.
        fn idleSteps(s: Pool, out: *mc.Successors(Pool, Move)) !void {
            if (s.caller != .idle) return;
            var t = s;
            const gen = s.generation +% 1;
            if (gen == wrap_b) {
                t.unwrapped = workers;
                publish(&t, s.wrap);
                t.caller = .barrier;
            } else openJob(&t, gen);
            try out.emit(.{ .kind = .run }, t);
            if (!variant.deinit) return;
            t = s;
            t.stop = true;
            publish(&t, if (variant.bump_shutdown) s.generation +% 1 else s.wrap);
            t.caller = .joining;
            try out.emit(.{ .kind = .shutdown }, t);
        }

        fn openJob(t: *Pool, gen: Gen) void {
            t.tag = gen;
            t.open = job_size;
            t.pending = job_size;
            publish(t, gen);
            t.caller = .job;
        }

        fn publish(t: *Pool, gen: Gen) void {
            t.generation = gen;
            for (&t.worker) |*w| if (w.pc == .asleep) {
                w.pc = .check;
            };
        }

        fn workerStep(s: Pool, i: u1) ?Taken {
            var t = s;
            const w = &t.worker[i];
            const kind: Kind = switch (w.pc) {
                .asleep, .exited => return null,
                .check => if (s.stop) .exit else if (s.generation == w.seen) .wait else if (s.generation >= wrap_b) .ack else .take_job,
                .gate => if (s.generation == w.seen) .sleep else .wake,
                .claim => if (s.tag == w.seen and s.open > 0) .claim else .leave,
                .task => .finish,
            };
            switch (kind) {
                .exit => w.pc = .exited,
                .wait => w.pc = .gate,
                .sleep => w.pc = .asleep,
                .wake, .leave => w.pc = .check,
                .ack => {
                    w.seen = s.generation;
                    if (t.unwrapped == 0) t.over_ack = true else t.unwrapped -= 1;
                },
                .take_job => {
                    w.seen = s.generation;
                    w.pc = .claim;
                },
                .claim => {
                    t.open -= 1;
                    w.pc = .task;
                },
                .finish => {
                    t.pending -= 1;
                    w.pc = .claim;
                },
                else => unreachable,
            }
            return .{ .kind = kind, .state = t };
        }

        pub fn invariant(s: Pool) ?[]const u8 {
            if (s.over_ack) return "barrier_over_acknowledged";
            for (s.worker) |w| {
                if (w.pc == .asleep and s.generation != w.seen) return "lost_wakeup";
                if (w.pc == .task and s.stop) return "task_after_shutdown";
                if (w.pc == .task and (s.caller != .job or w.seen != s.tag)) return "worker_outlived_its_job";
                if (s.caller == .done and w.pc != .exited) return "use_after_shutdown";
            }
            return null;
        }

        pub fn isTerminalAllowed(s: Pool) bool {
            return s.caller == .done;
        }
    };
}

const cfg: mc.Config = .{ .max_depth = 256 };

test "two alternating wraps never lose a wakeup, reuse a worker early or hang a full-cycle deinit" {
    const gpa = std.testing.allocator;
    const full = try mc.explore(PoolModel(.{}), gpa, .{}, cfg);
    try std.testing.expectEqual(mc.Stats{ .states_visited = 1356, .transitions_checked = 3262, .max_depth_reached = 32 }, full.ok);
    const jobs_only = try mc.explore(PoolModel(.{ .deinit = false }), gpa, .{}, cfg);
    try std.testing.expectEqual(mc.Stats{ .states_visited = 990, .transitions_checked = 2510, .max_depth_reached = 31 }, jobs_only.ok);
}

fn deadlockTrace(comptime variant: Variant, buf: []u8) !struct { []const u8, Pool } {
    const gpa = std.testing.allocator;
    const result = try mc.explore(PoolModel(variant), gpa, .{}, cfg);
    defer result.deinit(gpa);
    try std.testing.expect(result == .deadlock);
    var w: std.Io.Writer = .fixed(buf);
    try mc.formatTrace(&w, result.deadlock.trace);
    return .{ w.buffered(), try mc.replay(PoolModel(variant), gpa, .{}, result.deadlock.trace.actions) };
}

const two_jobs_and_a_wrap =
    \\1: caller run
    \\2: caller caller_task
    \\3: caller caller_task
    \\4: caller job_done
    \\5: caller run
    \\6: w0 ack
    \\7: w0 wait
    \\8: w1 ack
    \\9: caller barrier_done
    \\10: caller caller_task
    \\11: caller caller_task
    \\12: caller job_done
    \\
;

test "one wrap value deadlocks the second barrier: a worker gated on wrap_a sleeps through its republish" {
    var buf: [1024]u8 = undefined;
    const trace, const last = try deadlockTrace(.{ .one_wrap = true, .deinit = false }, &buf);
    try std.testing.expectEqualStrings(two_jobs_and_a_wrap ++
        \\13: caller run
        \\14: caller caller_task
        \\15: caller caller_task
        \\16: caller job_done
        \\17: caller run
        \\18: w0 sleep
        \\19: w1 wait
        \\20: w1 sleep
        \\
    , trace);
    try std.testing.expectEqual(Caller.barrier, last.caller);
    try std.testing.expectEqual(@as(u2, workers), last.unwrapped);
    for (last.worker) |w| try std.testing.expectEqual(Worker{ .pc = .asleep, .seen = wrap_a }, w);
}

test "one wrap value deadlocks deinit after a full cycle: shutdown stores the wrap a gated worker holds" {
    var buf: [1024]u8 = undefined;
    const trace, const last = try deadlockTrace(.{ .one_wrap = true }, &buf);
    try std.testing.expectEqualStrings(two_jobs_and_a_wrap ++
        \\13: caller shutdown
        \\14: w0 sleep
        \\15: w1 exit
        \\
    , trace);
    try std.testing.expectEqual(Caller.joining, last.caller);
    try std.testing.expectEqual(Worker{ .pc = .asleep, .seen = wrap_a }, last.worker[0]);
}

test "a shutdown that adds one lands on wrap_b after the second cycle and strands a gated worker" {
    var buf: [1024]u8 = undefined;
    const trace, const last = try deadlockTrace(.{ .bump_shutdown = true }, &buf);
    try std.testing.expectEqual(@as(usize, 30), std.mem.count(u8, trace, "\n"));
    try std.testing.expect(std.mem.endsWith(u8, trace, "\n17: w0 ack\n18: w0 wait\n19: w1 ack\n20: caller barrier_done\n" ++
        "21: caller caller_task\n22: caller caller_task\n23: caller job_done\n24: caller run\n25: caller caller_task\n" ++
        "26: caller caller_task\n27: caller job_done\n28: caller shutdown\n29: w0 sleep\n30: w1 exit\n"));
    try std.testing.expectEqual(Caller.joining, last.caller);
    try std.testing.expectEqual(Worker{ .pc = .asleep, .seen = wrap_b }, last.worker[0]);
    try std.testing.expectEqual(wrap_b, last.generation);
}
