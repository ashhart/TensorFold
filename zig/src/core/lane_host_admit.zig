//! Which queued request a lane host admits next: the head, or one behind a head that waits for pool room.
const std = @import("std");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const lanes = @import("lanes");
const prefix = @import("lane_host_prefix.zig");
const fetch = @import("lane_host_fetch.zig");
const pressure = @import("lane_host_pressure.zig");
const ledger = @import("lane_host_ledger.zig");
const Wait = @import("wait_reason.zig").Wait;

/// The queued job to admit (its index), or null to hold, each job held stores why; the caller holds the lock.
pub fn pick(h: *LaneHost) ?usize {
    if (pressure.holds(h)) return hold(h, .memory_pressure); // under memory pressure nothing starts or is read ahead
    if (h.disk.holding()) return null; // a flush waits for the requests in flight: nothing starts or is read ahead
    if (!h.stale.load(.acquire)) fetch.queue(h); // disk states read ahead for queued requests, a lane free or not
    // a stale device takes no reply: `learn.refuse` ends the queued ones instead
    if (h.stale.load(.acquire)) return hold(h, .engine_unavailable);
    if (h.queued.items.len == 0 or h.admitted.items.len >= @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes)) return hold(h, .engine_busy);
    prefix.release(h); // requests whose awaited cut is in (or will not come) go on first
    const now: i96 = if (h.priority_age_ns > 0) std.Io.Clock.awake.now(h.io).toNanoseconds() else 0;
    while (true) { // a request that waits for a cut another prompt is filling stays queued, passed over
        const at = chooseAt(h, now) orelse return null;
        if (!prefix.waits(h, h.queued.items[at])) return at;
        h.queued.items[at].wait_reason = .prefix_cut;
    }
}

/// Every queued job waits for `why`; no job is picked.
fn hold(h: *LaneHost, why: Wait) ?usize {
    for (h.queued.items) |j| j.wait_reason = why;
    return null;
}

/// Whether queued `job` is passed over: it waits for another fill's cut or for its disk state's read.
fn passed(h: *LaneHost, job: *const Job) bool {
    return passedFor(h, job) != null;
}

/// What queued `job` is passed over for (null: it is not).
fn passedFor(h: *LaneHost, job: *const Job) ?Wait {
    if (prefix.waiting(job)) return .prefix_cut;
    if (fetch.held(h, job)) return .state_read;
    return null;
}

/// Whether every queued request waits for a cut or a read: an idle engine sleeps until a read wakes it (lock held).
pub fn holds(h: *LaneHost) bool {
    for (h.queued.items) |j| if (!passed(h, j)) return false;
    return h.queued.items.len > 0;
}

/// The head, or one behind a head that waits for pool room, passing over prefix and read waiters.
fn chooseAt(h: *LaneHost, now: i96) ?usize {
    const ordinary = for (h.queued.items, 0..) |j, i| {
        j.wait_reason = passedFor(h, j) orelse break i;
    } else return null;
    const first = promoted(h, now, ordinary);
    if (h.info_.admit == null and !ledger.priced(h)) return first;
    // alone: the whole pool is free (kept prefixes give their blocks back); a ledger counts leases, not live streams
    if (if (ledger.priced(h)) !ledger.outstanding(h) else h.core.activeCount() == 0) return first;
    const head = h.queued.items[first];
    if (fits(h, head)) return first;
    const room: Wait = if (ledger.priced(h)) .ledger_bytes else .pool_room;
    head.wait_reason = room;
    if (head.waits_since == null) head.waits_since = h.admissions;
    const rest = if (h.priority_age_ns <= 0) first + 1 else 0;
    // it waits on the streams admitted before it waited: while one runs, later requests that fit go first; then none do
    for (h.admitted.items) |j| if (j.seq < head.waits_since.?) {
        for (h.queued.items[rest..], rest..) |j2, i| {
            if (i == first) continue;
            j2.wait_reason = passedFor(h, j2) orelse if (fits(h, j2)) return i else room;
        }
        return null;
    };
    // the rest stay behind the head that waits for room
    for (h.queued.items[rest..], rest..) |j2, i| {
        if (i != first) j2.wait_reason = passedFor(h, j2) orelse room;
    }
    return null;
}

/// Whether `job` fits now: the host's ledger when it has one, else the family's own pool.
fn fits(h: *const LaneHost, job: *const Job) bool {
    if (ledger.priced(h)) return ledger.fits(h, job);
    const a = h.info_.admit.?;
    return a.fits(a.ctx, @intCast(job.request.prompt.len), job.request.max_tokens);
}

/// The oldest eligible background job past the opt-in age that came before the ordinary head, else that head.
fn promoted(h: *LaneHost, now: i96, ordinary: usize) usize {
    if (h.priority_age_ns <= 0) return ordinary;
    // only one submitted before the head may pass it: later arrivals never do, so every request is reached in time
    const head = h.queued.items[ordinary].submitted;
    for (h.queued.items[ordinary..], ordinary..) |j, i| {
        if (!j.request.background or now - j.submitted < h.priority_age_ns or j.submitted >= head) continue;
        j.wait_reason = passedFor(h, j) orelse return i;
    }
    return ordinary;
}

/// TENSORFOLD_PRIORITY_AGE_MS in nanoseconds; 0 keeps foreground-first FIFO.
pub fn ageFromEnv() i96 {
    const ms = @import("sys").environment.read(u32, "TENSORFOLD_PRIORITY_AGE_MS", 0) catch return 0;
    return @as(i96, ms) * std.time.ns_per_ms;
}

/// Whether to admit several at once: prompts batch (beside chunked fills up to many_rows), two wait, two lanes free.
pub fn batches(h: *LaneHost) bool {
    if (!h.core.batchesPrompts()) return false;
    if (h.core.fills() and h.core.backend.vtable.many_rows == 0) return false;
    h.lock();
    defer h.unlock();
    const lanes_now = @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
    return h.queued.items.len >= 2 and lanes_now -| h.admitted.items.len >= 2;
}

/// Every queued request a lane is free for, prompts in one pass (lone and warm ones as before); false: none taken.
pub fn many(h: *LaneHost) bool {
    var jobs: [lanes.Engine.max_together_v15]*Job = undefined;
    var began: [lanes.Engine.max_together_v15]i96 = undefined;
    const limit = @min(jobs.len, lanes.Engine.maxTogether());
    var n: usize = 0;
    var took = false;
    while (n < limit) {
        const job = switch (h.takeJob()) {
            .none => break,
            .failed => {
                took = true;
                continue;
            },
            .job => |j| j,
        };
        took = true;
        const at = h.setup(job) orelse continue;
        // a prompt-only job ends through `launch`: after `addStreams` nothing would complete it
        if (h.startsAlone(job) or job.stream.promptOnly() or (h.core.fills() and !h.core.batchable(&job.stream))) { // long, image, resumed: filled
            _ = h.launch(job, at);
            continue;
        }
        jobs[n] = job;
        began[n] = at;
        n += 1;
    }
    if (n == 0) return took;
    if (n == 1) return h.launch(jobs[0], began[0]);
    var streams: [lanes.Engine.max_together_v15]*lanes.Stream = undefined;
    for (jobs[0..n], 0..) |job, i| streams[i] = &job.stream;
    var errs: [lanes.Engine.max_together_v15]?anyerror = undefined;
    var done: [lanes.Engine.max_together_v15]bool = undefined;
    const load = @import("lane_host_load.zig");
    const t0 = load.clock(h);
    const BatchHook = struct {
        host: *LaneHost,
        jobs: []*Job,
        began: []i96,
        errs: []?anyerror,
        done: []bool,
        t0: i96,
        fired: bool = false,

        fn onCommitted(ptr: *anyopaque) void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            if (c.fired) return;
            c.fired = true;
            // Credit the shared prefill pass once before any per-job `prefilled` runs so `busy_ns` stays exact.
            load.creditBatch(c.host, c.jobs, c.done, c.t0);
            for (c.jobs, c.began, c.errs) |job, at, err| {
                if (err != null) continue;
                c.host.prefilled(job, at);
                c.host.send(job);
            }
        }
    };
    var hook_ctx: BatchHook = .{
        .host = h,
        .jobs = jobs[0..n],
        .began = began[0..n],
        .errs = errs[0..n],
        .done = done[0..n],
        .t0 = t0,
    };
    h.core.addStreams(streams[0..n], errs[0..n], .{
        .done = done[0..n],
        .committed = lanes.backend.Committed{ .ptr = &hook_ctx, .call = BatchHook.onCommitted },
    });
    if (!hook_ctx.fired) load.creditBatch(h, jobs[0..n], done[0..n], t0); // legacy / addEach fallback: credit once here
    for (jobs[0..n], began[0..n], errs[0..n]) |job, at, err| {
        if (err) |e| {
            _ = h.failedPass(job, e);
            continue;
        }
        h.prefilled(job, at);
        _ = h.deliver(job);
    }
    return took;
}

fn testEvent(_: *anyopaque, _: @import("engine_api.zig").Id, _: *const @import("engine_api.zig").Event) void {}

fn testJob(h: *LaneHost, request: *const @import("engine_api.zig").Request, submitted: i96) Job {
    return .{ .host = h, .id = 1, .request = request, .sink = .{ .ctx = h, .event = testEvent }, .submitted = submitted };
}

test "priority aging: default FIFO, threshold, prefix holds and pool room" {
    const a = std.testing.allocator;
    var cfg = try lanes.Config.init(a, .{}, 1, 0);
    defer cfg.deinit(a);
    var core: lanes.Engine = undefined;
    core.cfg = &cfg;
    core.live = .empty;
    defer core.live.deinit(a);
    var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    defer h.queued.deinit(a);
    defer h.admitted.deinit(a);
    const foreground: @import("engine_api.zig").Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 1 };
    const background: @import("engine_api.zig").Request = .{ .prompt = &.{ 4, 5, 6 }, .max_tokens = 1, .background = true };
    const long_prompt: [64]u32 = @splat(7);
    const long: @import("engine_api.zig").Request = .{ .prompt = &long_prompt, .max_tokens = 1, .background = true };
    var first = testJob(&h, &foreground, 95 * std.time.ns_per_s);
    var aged = testJob(&h, &background, 60 * std.time.ns_per_s);
    var young = testJob(&h, &background, 90 * std.time.ns_per_s);
    try h.queued.append(a, &first);
    try h.queued.append(a, &aged);
    try h.queued.append(a, &young);
    const now = 100 * std.time.ns_per_s;
    h.priority_age_ns = 30 * std.time.ns_per_s;
    try std.testing.expectEqual(@as(?usize, 1), chooseAt(&h, now));
    h.priority_age_ns = 0;
    try std.testing.expectEqual(@as(?usize, 0), chooseAt(&h, now));
    h.priority_age_ns = 50 * std.time.ns_per_s;
    try std.testing.expectEqual(@as(?usize, 0), chooseAt(&h, now));
    h.priority_age_ns = 30 * std.time.ns_per_s;
    aged.prefix.leader = &first;
    try std.testing.expectEqual(@as(?usize, 0), chooseAt(&h, now));
    aged.prefix.leader = null;
    var running = testJob(&h, &foreground, 0);
    var stream: lanes.Stream = undefined;
    stream.finished = false;
    try core.live.append(a, &stream);
    try h.admitted.append(a, &running);
    h.admissions = 1;
    var unused: u8 = 0;
    h.info_.admit = .{ .ctx = &unused, .fits = struct {
        fn fits(_: *anyopaque, prompt: u32, _: u32) bool {
            return prompt < 64;
        }
    }.fits };
    aged.request = &long;
    try std.testing.expectEqual(@as(?usize, 0), chooseAt(&h, now));
    h.queued.clearRetainingCapacity();
    try h.queued.append(a, &aged);
    try std.testing.expectEqual(@as(?usize, null), chooseAt(&h, now));
}

test "priority aging: a foreground head behind a steady stream of aged backgrounds is admitted within a bound" {
    const a = std.testing.allocator;
    var cfg = try lanes.Config.init(a, .{}, 1, 0);
    defer cfg.deinit(a);
    var core: lanes.Engine = undefined;
    core.cfg = &cfg;
    core.live = .empty;
    defer core.live.deinit(a);
    var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    defer h.queued.deinit(a);
    defer h.admitted.deinit(a);
    h.priority_age_ns = 30 * std.time.ns_per_s;
    const foreground: @import("engine_api.zig").Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 1 };
    const background: @import("engine_api.zig").Request = .{ .prompt = &.{ 4, 5, 6 }, .max_tokens = 1, .background = true };
    // the head arrives at 100 s; two backgrounds were already waiting, and more keep arriving after it
    var head = testJob(&h, &foreground, 100 * std.time.ns_per_s);
    var jobs: [64]Job = undefined;
    for (&jobs, 0..) |*j, i| j.* = testJob(&h, &background, if (i < 2) (90 + @as(i96, @intCast(i))) * std.time.ns_per_s else (100 + @as(i96, @intCast(i))) * std.time.ns_per_s);
    try h.queued.append(a, &head);
    var next: usize = 0;
    while (next < 4) : (next += 1) try h.queued.append(a, &jobs[next]);
    var picks: usize = 0;
    const admitted = while (picks < 32) : (picks += 1) {
        // every queued background is past the threshold by now; a fresh aged one replaces each one admitted
        const now = (200 + @as(i96, @intCast(picks))) * std.time.ns_per_s;
        const at = chooseAt(&h, now).?;
        if (h.queued.items[at] == &head) break picks + 1;
        _ = h.queued.orderedRemove(at);
        try h.queued.append(a, &jobs[next]);
        next += 1;
    } else 0;
    // the two that came before it, then the head itself: never any of those that came after
    try std.testing.expectEqual(@as(usize, 3), admitted);
}

test "V16.1 admit.many delivers all first tokens BEFORE batched draftIn runs and credits load once" {
    const a = std.testing.allocator;
    const api = @import("engine_api.zig");
    const env = @import("sys").env;
    const ends = @import("lane_host_end.zig");

    _ = env.setenv("TF_THOR_V161_PREFILL_MANY", "1", 1);
    defer _ = env.unsetenv("TF_THOR_V161_PREFILL_MANY");

    const SinkRec = struct {
        prefilled_events: usize = 0,
        token_events: usize = 0,
        finished_events: usize = 0,
        prefilled_seen_in_draft: usize = 0,
        tokens_seen_in_draft: usize = 0,
        draft_calls: usize = 0,
        draft_batch_len: usize = 0,
        target: lanes.fake.Fake = .{ .gpa = a },
        table: lanes.backend.Backend.VTable = undefined,

        fn onEvent(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            switch (ev.*) {
                .prefilled => r.prefilled_events += 1,
                .tokens => |toks| r.token_events += toks.len,
                .finished => r.finished_events += 1,
                else => {},
            }
        }
        fn backend(r: *@This()) lanes.backend.Backend {
            r.table = r.target.batched().vtable.*;
            r.table.draft = draft;
            return .{ .ptr = &r.target, .vtable = &r.table, .first_before_draft = true };
        }
        fn draft(ptr: *anyopaque, reqs: []const lanes.backend.DraftRequest) anyerror!void {
            const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            const r: *@This() = @fieldParentPtr("target", t);
            r.draft_calls += 1;
            r.draft_batch_len = @max(r.draft_batch_len, reqs.len);
            r.prefilled_seen_in_draft = r.prefilled_events;
            r.tokens_seen_in_draft = r.token_events;
            try r.target.backend().draft(reqs);
        }
    };

    var rec: SinkRec = .{};
    defer rec.target.deinit();
    var cfg = try lanes.Config.init(a, .{
        .exact_width = 16,
        .hidden_rows = true,
        .mtp = true,
        .speculate = true,
        .drafts = 7,
        .shared_depth_ladder = .{ 7, 5, 3, 3, 3, 3 },
    }, 16, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, rec.backend(), clock.clock());
    defer core.deinit();
    var h = LaneHost.init(a, std.testing.io, &core, .{ .lanes = 8 });
    defer {
        ends.closeAll(&h);
        h.stop();
    }

    const req_cont: api.Request = .{ .prompt = &.{ 3, 1, 4 }, .max_tokens = 8 };
    const req_one: api.Request = .{ .prompt = &.{ 2, 7, 1, 8 }, .max_tokens = 1 };
    const reqs = [_]*const api.Request{ &req_cont, &req_cont, &req_cont, &req_one };
    for (reqs, 0..) |rq, i| {
        const job = try a.create(Job);
        job.* = .{
            .host = &h,
            .id = @intCast(i + 1),
            .request = rq,
            .sink = .{ .ctx = &rec, .event = SinkRec.onEvent },
            .submitted = 1,
        };
        try h.queued.append(a, job);
    }

    try std.testing.expect(many(&h));
    // All 4 first tokens + prefilled events were delivered BEFORE the single batched draftIn(len=3) ran!
    try std.testing.expectEqual(@as(usize, 1), rec.draft_calls);
    try std.testing.expectEqual(@as(usize, 3), rec.draft_batch_len); // 3 continuing + 1 terminal (max_tokens=1)
    try std.testing.expectEqual(@as(usize, 4), rec.prefilled_seen_in_draft);
    try std.testing.expectEqual(@as(usize, 4), rec.tokens_seen_in_draft);
    // No duplicate token or prefilled events after addStreams returned; terminal job finished cleanly!
    try std.testing.expectEqual(@as(usize, 4), rec.prefilled_events);
    try std.testing.expectEqual(@as(usize, 4), rec.token_events);
    try std.testing.expectEqual(@as(usize, 1), rec.finished_events);
    try std.testing.expectEqual(@as(usize, 3), h.admitted.items.len);
    // Credit counted every prompt token exactly once (3 + 3 + 3 + 4 = 13).
    try std.testing.expectEqual(@as(u64, 13), h.load.prefill_compute);
}
