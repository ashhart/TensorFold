//! GPU-event calibration, steady-state convergence, and hold monotonicity guards for HIP DFlash2.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const absorbs = @import("absorb.zig");
const context = @import("context.zig");
const util = @import("util.zig");

const dr = lanes.drafter;
const Ctx = context.Ctx;

/// Steady-state convergence tolerance for drafter holds (3%).
pub const hold_steady_tol: f64 = 0.03;
pub const max_steady_reps: usize = 5;

/// Reusable pair of HIP timing events (`hip.Event.elapsedMs`) with automatic host-clock fallback on invalid readings.
pub const EventTimer = struct {
    t0: ?hip.Event = null,
    t1: ?hip.Event = null,

    pub fn init(driver: *const hip.Runtime) EventTimer {
        var t0 = hip.Event.init(driver, true) catch return .{};
        const t1 = hip.Event.init(driver, true) catch {
            t0.deinit();
            return .{};
        };
        return .{ .t0 = t0, .t1 = t1 };
    }

    pub fn deinit(self: *EventTimer) void {
        if (self.t1) |*e| e.deinit();
        if (self.t0) |*e| e.deinit();
        self.* = .{};
    }

    /// Times one GPU-queued operation `run(ctx)` via hardware events (falling back to host awake clock if unavailable).
    pub fn time(self: *const EventTimer, stream: hip.Stream, io: std.Io, ctx: anytype, comptime run: fn (@TypeOf(ctx)) anyerror!void) !f64 {
        const host_t0 = std.Io.Clock.awake.now(io);
        if (self.t0) |t0| if (self.t1) |t1| {
            try t0.record(stream);
            try run(ctx);
            try t1.record(stream);
            try t1.synchronize();
            const host_ms = util.ms(io, host_t0);
            const gpu_ms: f64 = @floatCast(hip.Event.elapsedMs(t0, t1) catch 0);
            return if (std.math.isFinite(gpu_ms) and gpu_ms > 0) gpu_ms else host_ms;
        };
        try run(ctx);
        try stream.synchronize();
        return util.ms(io, host_t0);
    }
};

/// Takes 2..5 runs until two consecutive runs agree within `tol`, else median of 5 (rejects stalls and boost spikes).
pub fn sampleSteadyTol(tol: f64, ctx: anytype, comptime runOnce: fn (@TypeOf(ctx)) anyerror!f64) !f64 {
    var samples: [max_steady_reps]f64 = undefined;
    for (0..max_steady_reps) |i| {
        samples[i] = try runOnce(ctx);
        if (i >= 1) {
            const a = samples[i - 1];
            const b = samples[i];
            const lo = @min(a, b);
            if (lo > 0 and @abs(b - a) <= tol * lo) {
                return 0.5 * (a + b);
            }
        }
    }
    std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
    return samples[max_steady_reps / 2];
}

/// Backward-min monotonicity clamp over drafter whole-block hold timings ordered by ascending stream count.
pub fn sanitizeHoldMonotonic(holds: []lanes.depth.HoldCost) void {
    if (holds.len < 2) return;
    var i = holds.len - 1;
    while (i > 0) : (i -= 1) {
        if (holds[i - 1].ms > holds[i].ms) holds[i - 1].ms = holds[i].ms;
    }
}

/// True when a drafter hold timing inverted against a wider stream count or spiked implausibly above its predecessor.
pub fn holdAnchorSuspicious(holds: []const lanes.depth.HoldCost, i: usize) bool {
    if (i >= holds.len) return false;
    const cur = holds[i];
    if (cur.ms <= 0) return true;
    const inv = i + 1 < holds.len and cur.ms > holds[i + 1].ms * 1.005;
    const jump = i > 0 and cur.ms > holds[i - 1].ms * 3.0;
    return inv or jump;
}

/// Times a single context's init hold step (`d.step_ms`) and deferred absorb pass (`d.absorb_ms`) via GPU events.
pub fn warmAndTimeInit(d: anytype, ctx: *Ctx) !void {
    var timer = EventTimer.init(d.t.driver);
    defer timer.deinit();
    const D = @TypeOf(d);
    var quickest = [2]f64{ std.math.inf(f64), std.math.inf(f64) };
    if (d.tree_nodes > 0 or d.t.full_block) {
        const WarmCtx = struct {
            d: D,
            timer: *const EventTimer,
            ctx: *Ctx,
            depth: usize,
            fn exec(x: @This()) anyerror!void {
                try x.d.warm(x.ctx, x.depth);
            }
            fn run(x: @This()) anyerror!f64 {
                return x.timer.time(x.d.t.stream, x.d.io, x, exec);
            }
        };
        const wc: WarmCtx = .{ .d = d, .timer = &timer, .ctx = ctx, .depth = d.c.block - 1 };
        quickest[1] = try sampleSteadyTol(hold_steady_tol, wc, WarmCtx.run);
        quickest[0] = quickest[1];
    } else {
        const StepCtx = struct {
            d: D,
            ctx: *Ctx,
            depth: usize,
            fn exec(x: @This()) anyerror!void {
                try x.d.warm(x.ctx, x.depth);
            }
        };
        for (0..8) |_| for (&quickest, [2]usize{ 1, d.c.block - 1 }) |*q, depth| {
            const sc: StepCtx = .{ .d = d, .ctx = ctx, .depth = depth };
            q.* = @min(q.*, try timer.time(d.t.stream, d.io, sc, StepCtx.exec));
        };
    }
    d.step_ms = if (d.tree_nodes > 0) util.fixedStepMs(quickest[1], d.tree_nodes) else if (d.t.full_block) util.fixedStepMs(quickest[1], d.c.block - 1) else util.stepMs(quickest[0], quickest[1], d.c.block);
    std.log.info("dflash2 hip: hold of 1 draft {d:.2} ms, {d} drafts {d:.2} ms; step {d:.3} ms", .{ quickest[0], d.c.block - 1, quickest[1], d.step_ms });
    const AbsCtx = struct {
        d: D,
        timer: *const EventTimer,
        ctx: *Ctx,
        fn exec(x: @This()) anyerror!void {
            try absorbs.run(x.d, &.{x.d.blankRow(x.ctx)});
        }
        fn run(x: @This()) anyerror!f64 {
            x.ctx.clear();
            const dt = try x.timer.time(x.d.t.stream, x.d.io, x, exec);
            x.d.queued = false;
            x.d.absorb_ring.queued = 0;
            return dt;
        }
    };
    const ac: AbsCtx = .{ .d = d, .timer = &timer, .ctx = ctx };
    _ = try AbsCtx.run(ac);
    d.absorb_ms = try sampleSteadyTol(hold_steady_tol, ac, AbsCtx.run);
}

/// Whole-block holds timed at `util.hold_counts` via GPU events, pre-capturing HIP graphs for 1..cap stream counts.
pub fn timeHolds(d: anytype, comptime max_streams: usize) !void {
    if (!d.t.full_block) return;
    const cap = @min(d.pool.items.len, d.frame_streams);
    if (cap == 0) return;
    const D = @TypeOf(d);
    var items: [max_streams]dr.Hold = undefined;
    var contexts: [max_streams]*Ctx = undefined;
    var abs_items: [max_streams]absorbs.Item = undefined;
    for (0..cap) |i| {
        const o = d.pool.items[i];
        o.ctx.clear();
        contexts[i] = &o.ctx;
        abs_items[i] = d.blankRow(&o.ctx);
        items[i] = .{ .stream = undefined, .pending = 0, .position = 2, .depth = @intCast(d.c.block - 1) };
    }
    try absorbs.run(d, abs_items[0..cap]);
    defer for (d.pool.items[0..cap]) |o| o.ctx.clear();
    var timer = EventTimer.init(d.t.driver);
    defer timer.deinit();
    const FrameCtx = struct {
        d: D,
        timer: *const EventTimer,
        items: []const dr.Hold,
        contexts: []const *Ctx,
        fn exec(x: @This()) anyerror!void {
            try x.d.frames(x.items, x.contexts);
        }
        fn run(x: @This()) anyerror!f64 {
            return x.timer.time(x.d.t.stream, x.d.io, x, exec);
        }
    };
    d.n_holds = 0;
    for (1..cap + 1) |n| {
        const timed_n = std.mem.indexOfScalar(usize, &util.hold_counts, n) != null;
        if (!timed_n and !d.t.graphs) continue;
        try d.frames(items[0..n], contexts[0..n]);
        if (!timed_n) continue;
        const fc: FrameCtx = .{ .d = d, .timer = &timer, .items = items[0..n], .contexts = contexts[0..n] };
        const steady = try sampleSteadyTol(hold_steady_tol, fc, FrameCtx.run);
        d.holds[d.n_holds] = .{ .streams = @intCast(n), .depth = @intCast(d.c.block - 1), .ms = steady };
        d.n_holds += 1;
    }
    for (0..d.n_holds) |hi| {
        if (!holdAnchorSuspicious(d.holds[0..d.n_holds], hi)) continue;
        const n: usize = d.holds[hi].streams;
        const fc: FrameCtx = .{ .d = d, .timer = &timer, .items = items[0..n], .contexts = contexts[0..n] };
        d.holds[hi].ms = try sampleSteadyTol(hold_steady_tol, fc, FrameCtx.run);
    }
    sanitizeHoldMonotonic(d.holds[0..d.n_holds]);
    if (d.times.holds == 0) d.times = .{};
    for (d.holds[0..d.n_holds]) |hc| {
        std.log.info("dflash2 hip: whole-block hold of {d} streams {d:.2} ms", .{ hc.streams, hc.ms });
    }
}
