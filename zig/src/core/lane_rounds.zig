//! A family's round planner under the lane host: prompts in pieces between the other streams' decode rounds.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const host = @import("lane_host.zig");
const lane_stream = @import("lane_stream.zig");
const learn = @import("lane_host_learn.zig");
const status = @import("lane_host_status.zig");
const ends = @import("lane_host_end.zig");
const rows_host = @import("lane_host_rows.zig");
const pressure = @import("lane_host_pressure.zig");
const load = @import("lane_host_load.zig");
const LaneHost = host.LaneHost;
const Job = LaneHost.Job;
const Allocator = std.mem.Allocator;

/// A family's round planner: admissions, then `admitted`, begins, prompt pieces, a decode round, finals, `after`.
pub const Rounds = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const Test = if (@import("builtin").is_test) struct {
        pub fn step(h: *LaneHost) bool {
            return round(h, h.rounds.?);
        }
        /// Ends every request a stepped host still holds (a family's test has no engine thread to stop).
        pub fn close(h: *LaneHost) void {
            ends.closeAll(h);
        }
    } else struct {};

    /// Why a request stays queued (wait_reason.zig): the planner names it with its `wait` or `skip`.
    pub const Wait = @import("wait_reason.zig").Wait;
    pub const Verdict = union(enum) { admit, wait: Wait, skip: Wait, refuse };
    pub const Piece = struct { key: usize, start: u64, end: u64, save: bool, run: bool = true };
    pub const Ask = struct { key: usize, prompt: []const u32, max_tokens: u32, submitted_s: f64 };

    pub const VTable = struct {
        /// An admission pass starts (a lane is free and requests wait).
        begin_admit: *const fn (ctx: *anyopaque) void,
        /// The next queued request: start it, wait (it and those behind) or skip it, each naming why, or refuse it.
        admit: *const fn (ctx: *anyopaque, ask: Ask, words: *[]const u8) Verdict,
        /// The pass is decided: what runs before the admitted streams begin.
        admitted: *const fn (ctx: *anyopaque) anyerror!void,
        /// Around an admitted request's stream begin (`damaged`: its saved prefix could not be restored).
        arm: *const fn (ctx: *anyopaque, key: usize) void,
        began: *const fn (ctx: *anyopaque, key: usize, damaged: bool) void,
        /// This round's pieces, in order, and the requests whose prompts are in.
        plan: *const fn (ctx: *anyopaque, pieces: *std.ArrayList(Piece), finals: *std.ArrayList(usize)) anyerror!void,
        /// A request left: finished, cancelled, failed or refused, started or not.
        left: *const fn (ctx: *anyopaque, key: usize) void,
        /// After the round: the pieces' seconds and the decode round's. Prompt finals belong to piece_s.
        after: *const fn (ctx: *anyopaque, piece_s: f64, decode_s: f64) void,
        /// Finish pending prompt work before measuring decode on the same stream.
        sync: ?*const fn (ctx: *anyopaque) anyerror!void = null,
    };
};

/// Makes and frees a request's copy proposer (`prompt` and `eos` outlive it).
pub const Proposers = struct {
    ctx: *anyopaque,
    make: *const fn (ctx: *anyopaque, gpa: Allocator, prompt: []const u32, eos: []const u32) anyerror!lanes.proposer.Proposer,
    free: *const fn (ctx: *anyopaque, p: lanes.proposer.Proposer) void,
};

/// One round under the family's planner; false when it did nothing (nothing to admit, prefill or decode).
fn round(h: *LaneHost, rd: Rounds) bool {
    var did = false;
    // the admission pass, decided whole before any of it runs
    var admits: std.ArrayList(*Job) = .empty;
    defer admits.deinit(h.gpa);
    var refused: std.ArrayList(struct { job: *Job, why: []const u8 }) = .empty;
    defer refused.deinit(h.gpa);
    h.lock();
    // a stale device takes no reply (`learn.refuse` ends the queued ones), as in the default loop
    if (!h.stale.load(.acquire) and h.queued.items.len > 0 and h.admitted.items.len < h.info_.lanes and !pressure.holds(h) and !h.disk.holding()) {
        rd.vtable.begin_admit(rd.ctx);
        var free = h.info_.lanes - h.admitted.items.len;
        var i: usize = 0;
        var rest: ?Rounds.Wait = null; // why the jobs from `i` on wait, when the planner said
        while (i < h.queued.items.len and free > 0 and !pressure.holds(h)) {
            const job = h.queued.items[i];
            var why: []const u8 = "";
            const v = rd.vtable.admit(rd.ctx, .{ .key = @intFromPtr(job), .prompt = job.request.prompt, .max_tokens = job.request.max_tokens, .submitted_s = seconds(job.submitted) }, &why);
            switch (v) {
                .admit => {
                    if (h.admitted.append(h.gpa, job)) |_| {} else |_| break;
                    if (admits.append(h.gpa, job)) |_| {} else |_| {
                        _ = h.admitted.pop();
                        break;
                    }
                    job.noteAdmission();
                    _ = h.queued.orderedRemove(i);
                    free -= 1;
                },
                .wait => |r| {
                    rest = r;
                    break;
                },
                .skip => |r| {
                    job.wait_reason = r;
                    i += 1;
                },
                .refuse => {
                    if (refused.append(h.gpa, .{ .job = job, .why = why })) |_| {} else |_| break;
                    _ = h.queued.orderedRemove(i);
                    h.load.failures[@backingInt(load.Failure.planner_refused)] += 1; // its reply: a failure, no code
                },
            }
        }
        // those behind a wait wait with it (FIFO); else the pass ran out of lanes, or pressure came
        const behind: Rounds.Wait = rest orelse if (pressure.holds(h)) .memory_pressure else .engine_busy;
        for (h.queued.items[@min(i, h.queued.items.len)..]) |job| job.wait_reason = behind;
    } else {
        const why: Rounds.Wait = if (h.stale.load(.acquire)) .engine_unavailable else if (pressure.holds(h)) .memory_pressure else .engine_busy;
        for (h.queued.items) |job| job.wait_reason = why;
    }
    h.unlock();
    for (refused.items) |x| h.finish(x.job, .failed, x.why);
    rd.vtable.admitted(rd.ctx) catch |e| {
        ends.failed(h, e);
        ends.failAll(h, h.words(e));
        return true;
    };
    for (admits.items) |job| {
        did = true;
        if (!lane_stream.open(h, job)) continue;
        rd.vtable.arm(rd.ctx, @intFromPtr(job));
        const b = h.core.beginStream(&job.stream) catch |e| {
            _ = ends.dropFailed(h, job, e);
            continue;
        };
        if (b.damaged) load.fellBack(h, job); // its saved prefix was dropped: it prefills from 0 and is still served
        rd.vtable.began(rd.ctx, @intFromPtr(job), b.damaged);
    }
    // this round's pieces, a decode round of the streams decoding, then the prompts whose rows are in
    rd.vtable.plan(rd.ctx, &h.pieces, &h.finals) catch |e| {
        ends.failed(h, e);
        ends.failAll(h, h.words(e));
        return true;
    };
    const t0 = std.Io.Clock.awake.now(h.io).toNanoseconds();
    if (h.core.cfg.piece_runs and h.core.backend.vtable.pieces != null) {
        // bounded calls for the round's pieces; a failed batch drops each affected job once
        var list: [16]lanes.backend.Backend.Piece = undefined;
        var jobs: [16]*Job = undefined;
        var at: usize = 0;
        while (at < h.pieces.items.len) {
            var n: usize = 0;
            while (at < h.pieces.items.len and n < list.len) : (at += 1) {
                const piece = h.pieces.items[at];
                if (!piece.run) continue;
                did = true;
                const job: *Job = @ptrFromInt(piece.key);
                if (job.stream.finished) continue;
                list[n] = .{ .stream = &job.stream, .start = piece.start, .end = piece.end, .save = piece.save };
                jobs[n] = job;
                n += 1;
            }
            if (n > 0) h.core.pieces(list[0..n]) catch |e| {
                ends.failed(h, e);
                for (jobs[0..n], 0..) |job, i| {
                    const seen = for (jobs[0..i]) |previous| {
                        if (previous == job) break true;
                    } else false;
                    if (!seen) dropPiece(h, job, h.words(e));
                }
            };
        }
    } else for (h.pieces.items) |piece| {
        if (!piece.run) continue;
        did = true;
        const job: *Job = @ptrFromInt(piece.key);
        if (job.stream.finished) continue;
        h.core.piece(&job.stream, piece.start, piece.end, piece.save) catch |e| {
            ends.failed(h, e);
            dropPiece(h, job, h.words(e));
        };
    }
    // Wait here so the writer does not absorb prompt GPU time when it synchronizes the same stream.
    if (h.pieces.items.len > 0 and h.core.activeCount() > 0 and !syncRound(h, rd)) return true;
    const t1 = std.Io.Clock.awake.now(h.io).toNanoseconds();
    // Config.join_tail: a joined prompt's last token decodes in this round's window; else its own runs after
    const join = h.core.cfg.join_tail;
    // A replay final consumes prompt rows, so billing it to the writer would repay the joining prompt's debt.
    var finals_ns: i96 = 0;
    if (join and h.finals.items.len > 0) {
        did = true;
        const f0 = std.Io.Clock.awake.now(h.io).toNanoseconds();
        runFinals(h);
        if (h.core.activeCount() > 0 and !syncRound(h, rd)) return true;
        finals_ns = std.Io.Clock.awake.now(h.io).toNanoseconds() - f0;
    }
    var stepped = false;
    if (h.core.activeCount() > 0) {
        did = true;
        const lt = @import("lane_trace.zig");
        var traced = if (h.trace) |t| lt.Event.round(t, h.core.live.items.len) else undefined;
        h.core.step() catch |e| {
            if (h.trace) |t| t.endFailed(&traced);
            ends.failRound(h, e);
            return true;
        };
        if (h.trace) |t| t.end(&traced);
        stepped = true;
    }
    if (!join and h.finals.items.len > 0) {
        did = true;
        // Flush ready writers before a slow final and retain the jobs whose finals still hold pointers.
        if (stepped) deliverReady(h, h.finals.items);
        const f0 = std.Io.Clock.awake.now(h.io).toNanoseconds();
        runFinals(h);
        finals_ns = std.Io.Clock.awake.now(h.io).toNanoseconds() - f0;
    }
    const t2 = std.Io.Clock.awake.now(h.io).toNanoseconds();
    deliverReady(h, &.{});
    rd.vtable.after(rd.ctx, seconds(t1 - t0 + finals_ns), seconds(t2 - t1 - finals_ns));
    return did;
}

fn syncRound(h: *LaneHost, rd: Rounds) bool {
    const wait = rd.vtable.sync orelse return true;
    wait(rd.ctx) catch |err| {
        ends.failed(h, err);
        ends.failAll(h, h.words(err));
        return false;
    };
    return true;
}

/// Deliver ready tokens while keeping the jobs in `skip` alive until their final pass consumes them.
fn deliverReady(h: *LaneHost, skip: []const usize) void {
    var i: usize = 0;
    while (i < h.admitted.items.len) {
        const job = h.admitted.items[i];
        if (job.started and std.mem.indexOfScalar(usize, skip, @intFromPtr(job)) == null and h.deliver(job)) continue; // it left the list: the next job slid into slot i
        i += 1;
    }
}

/// A job whose piece failed: dropped and taken out of this round's finals (`drop` frees the job).
fn dropPiece(h: *LaneHost, job: *Job, message: []const u8) void {
    const key = @intFromPtr(job);
    for (h.pieces.items) |*piece| if (piece.key == key) {
        piece.run = false;
    };
    var i: usize = 0;
    while (i < h.finals.items.len) {
        if (h.finals.items[i] == key) _ = h.finals.orderedRemove(i) else i += 1;
    }
    load.failed(h, .backend_prompt);
    _ = h.drop(job, message);
}

/// The prompts whose rows are in: each stream's last row (Engine.finishStream), then it decodes with the rounds.
fn runFinals(h: *LaneHost) void {
    if (h.core.cfg.replay_runs) {
        // Prepare every final before finishing any, with no singleton tail skipped by prepareFinals.
        var ss: [16]*lanes.Stream = undefined;
        var remaining: usize = 0;
        for (h.finals.items) |key| {
            const job: *Job = @ptrFromInt(key);
            if (!job.stream.finished) remaining += 1;
        }
        var at: usize = 0;
        while (remaining > 0) {
            const cap: usize = if (remaining == 17) 15 else ss.len;
            var n: usize = 0;
            while (at < h.finals.items.len and n < cap) : (at += 1) {
                const job: *Job = @ptrFromInt(h.finals.items[at]);
                if (job.stream.finished) continue;
                ss[n] = &job.stream;
                n += 1;
            }
            h.core.prepareFinals(ss[0..n]) catch |e| {
                ends.failed(h, e);
                ends.failAll(h, h.words(e));
                return;
            };
            remaining -= n;
        }
    }
    if (h.core.cfg.join_tail and h.core.cfg.join_drafts) {
        // the round's finals together: the joined prompts' first drafts in one pass (Engine.finishStreams)
        var ss: [16]*lanes.Stream = undefined;
        var jobs: [16]*Job = undefined;
        var errs: [16]?anyerror = undefined;
        var at: usize = 0;
        while (at < h.finals.items.len) {
            var n: usize = 0;
            while (at < h.finals.items.len and n < ss.len) : (at += 1) {
                const job: *Job = @ptrFromInt(h.finals.items[at]);
                if (job.stream.finished) continue;
                ss[n] = &job.stream;
                jobs[n] = job;
                n += 1;
            }
            const joined = h.core.finishStreams(ss[0..n], errs[0..n]) catch |e| blk: {
                for (errs[0..n]) |*x| x.* = e;
                break :blk 0;
            };
            // a round's line when its finished prompts' first drafts joined in one pass
            if (joined > 0) std.log.info("join drafts: {d} of {d} finished prompts drafted in one pass", .{ joined, n });
            for (jobs[0..n], errs[0..n]) |job, x| {
                if (x) |e| {
                    _ = if (e == error.Cancelled) h.cancel(job) else ends.dropFailed(h, job, e);
                    continue;
                }
                h.prefilled(job, job.began);
            }
        }
        return;
    }
    for (h.finals.items) |key| {
        const job: *Job = @ptrFromInt(key);
        if (job.stream.finished) continue;
        h.core.finishStream(&job.stream) catch |e| {
            _ = if (e == error.Cancelled) h.cancel(job) else ends.dropFailed(h, job, e);
            continue;
        };
        h.prefilled(job, job.began);
    }
}

/// The engine thread under a round planner; an idle round waits for an arrival, a cancel or a short timeout.
pub fn run(h: *LaneHost, rd: Rounds) void {
    if (h.folded_memory == null) return loop(false, h, rd); // learning off: main's loop, memory ops compiled out
    return loop(true, h, rd);
}

fn loop(comptime memory: bool, h: *LaneHost, rd: Rounds) void {
    while (true) {
        @import("lane_host_backlog.zig").step(h); // holds precede activity: waits are idle
        var activity = @import("lane_activity.zig").Work.enter(h);
        defer activity.end();
        ends.takeCancels(h);
        pressure.step(h);
        rows_host.answer(h);
        @import("lane_host_score.zig").answer(h);
        learn.refuse(h);
        if (memory) @import("lane_host_memory.zig").answerOneInFlight(h);
        h.lock();
        @import("lane_idle_reclaim.zig").observeBusy(h);
        if (h.closing.load(.acquire)) {
            const left = h.queued.items.len + h.admitted.items.len;
            h.unlock();
            if (h.lesson_open) {
                h.learner.?.abort(h.learner.?.ctx);
                h.lesson_open = false;
            }
            if (left == 0) return rows_host.flush(h);
            ends.closeAll(h);
            continue;
        }
        const work = h.admitted.items.len > 0 or (h.queued.items.len > 0 and h.admitted.items.len < h.info_.lanes);
        if (memory and !work and @import("lane_host_memory.zig").ready(h)) {
            h.unlock();
            @import("lane_host_memory.zig").answer(h);
            continue;
        }
        if (!work and learn.ready(h)) {
            h.unlock();
            learn.step(h);
            continue;
        }
        if (!work) {
            if (@import("lane_activity.zig").idleRows(h, &activity)) continue;
            @import("lane_idle_reclaim.zig").step(h);
            if (!@import("lane_host_end.zig").hasPendingCancels(h) and (!memory or h.mem_ops.asks.items.len == 0)) h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
            h.unlock();
            continue;
        }
        h.unlock();
        const did = round(h, rd);
        status.noteLive(h);
        if (!did) {
            h.lock();
            if (!@import("lane_host_end.zig").hasPendingCancels(h)) h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .fromMilliseconds(20), .clock = .awake } }) catch {};
            h.unlock();
        }
    }
}

fn seconds(ns: i96) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e9;
}
