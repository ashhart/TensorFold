//! Which queued request a lane host admits next: the head, or one behind a head that waits for pool room.
const std = @import("std");
const api = @import("engine_api.zig");
const Id = api.Id;
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const lanes = @import("lanes");
const prefix = @import("lane_host_prefix.zig");
const fetch = @import("lane_host_fetch.zig");
const pressure = @import("lane_host_pressure.zig");
const ledger = @import("lane_host_ledger.zig");
const warm = @import("lane_host_warm.zig");
const Wait = @import("wait_reason.zig").Wait;
const spf = @import("agent_loop/shortest_prefill.zig");

/// Resolve reusable-prefix eligibility once on the request copy before admission and stream creation.
pub fn resolvePrefix(admit: ?api.Admit, request: *api.Request) void {
    if (admit) |a| if (a.resolve_prefix) |resolve| {
        request.prefix_policy = if (resolve(a.ctx, request)) .enabled else .disabled;
    };
}

/// Strict input limits cap waiting jobs before the queue's insertion allocation.
pub fn queueFull(count: usize) bool {
    const raw = std.c.getenv("TENSORFOLD_HTTP_STRICT_INPUT_LIMITS") orelse return false;
    return count >= 128 and std.mem.eql(u8, std.mem.span(raw), "1");
}

/// A queued request that can never fit: where it is and the backend's reason.
pub const Refused = struct { at: usize, why: []const u8 };

/// The picked job: one to admit, or one that can never fit and why; null from `pick` holds every queued job.
pub const Pick = union(enum) {
    admit: usize,
    refuse: Refused,
};

/// job to admit, the one that can never fit, or null to hold (each held stores why); the caller holds the lock.
pub fn pick(h: *LaneHost) ?Pick {
    h.core.admitted = h.info_.lanes; // a backend that names no shared-forward count shares among these (streamsAtOnce)
    if (pressure.holds(h)) return hold(h, .memory_pressure); // under memory pressure nothing starts or is read ahead
    if (h.disk.holding()) return null; // a flush waits for the requests in flight: nothing starts or is read ahead
    // a stale device takes no reply: `learn.refuse` ends the queued ones instead
    if (h.stale.load(.acquire)) return hold(h, .engine_unavailable);
    if (refusedAt(h)) |r| return .{ .refuse = r }; // past the window or a table: refused before any read ahead
    if (!h.stale.load(.acquire)) fetch.queue(h); // disk states read ahead for queued requests, a lane free or not
    if (!h.stale.load(.acquire)) @import("lane_remote.zig").queue(h); // remote prefixes beyond the cache's, filled on their own threads
    if (h.queued.items.len == 0 or h.admitted.items.len >= @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes)) return hold(h, .engine_busy);
    prefix.release(h); // requests whose awaited cut is in (or will not come) go on first
    const now: i96 = if (h.priority_age_ns > 0) std.Io.Clock.awake.now(h.io).toNanoseconds() else 0;
    while (true) { // a request that waits for a cut another prompt is filling stays queued, passed over
        const at = chooseAt(h, now) orelse return null;
        if (!@import("lane_host_mem_governor.zig").queued(h, h.queued.items[at])) return hold(h, .memory_pressure);
        if (!prefix.waits(h, h.queued.items[at])) return .{ .admit = at };
        h.queued.items[at].wait_reason = .prefix_cut;
    }
}

/// Why queued `job` can never fit this engine (null: it may when a lane frees): the backend's own words.
pub fn refusal(h: *const LaneHost, job: *const Job) ?[]const u8 {
    const a = h.info_.admit orelse return null;
    if (a.request_refuse) |refuse| return refuse(a.ctx, job.request);
    const refuse = a.refuse orelse return null;
    return refuse(a.ctx, @intCast(job.request.prompt.len), job.request.max_tokens);
}

/// First queued request that can never fit and why (null: none), before any pass or rank collective.
fn refusedAt(h: *const LaneHost) ?Refused {
    for (h.queued.items, 0..) |job, at| if (refusal(h, job)) |why| return .{ .at = at, .why = why };
    return null;
}

/// Every queued job waits for `why`; no job is picked.
fn hold(h: *LaneHost, why: Wait) ?Pick {
    for (h.queued.items) |j| j.wait_reason = why;
    return null;
}

/// A queued request past a whole class, refused with every lane busy too: none read for or cancelled (lock held).
pub fn refused(h: *LaneHost) ?usize {
    const a = h.info_.admit orelse return null;
    if (a.need == null and a.request_need == null) return null; // no owner-class hook: no queue scan or per-job read/cancel checks
    for (h.queued.items, 0..) |j, i| {
        if (passed(h, j) or @import("lane_host_end.zig").cancelPending(h, j.id)) continue;
        if (ledger.pastClass(h, j)) return i;
    }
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
    if (@import("lane_remote.zig").held(job)) return .remote_fill;
    if (warm.held(h, job)) return .engine_busy;
    return null;
}

/// If every queued request waits for a cut or a read: an idle engine sleeps until a read wakes it (lock held).
pub fn holds(h: *LaneHost) bool {
    for (h.queued.items) |j| if (!passed(h, j)) return false;
    return h.queued.items.len > 0;
}

/// SPF is opt-in on the ordinary row-invariant lane path.
pub fn configureSpf(h: *LaneHost, enabled: bool) !void {
    if (!enabled) return;
    if (h.rounds != null or !h.core.backend.chunk_invariant) return error.ShortestPrefillUnsupported;
    if (@import("lane_host_mem_governor.zig").state(h) != null) return error.ShortestPrefillWithMemoryGovernor;
    try h.share.balance.enableSpf(.{});
}

fn spfCancelled(h: *const LaneHost, job: *const Job) bool {
    return @import("lane_host_end.zig").cancelPending(h, job.id);
}

fn isSpfForeground(h: *const LaneHost, job: *const Job, now: i96) bool {
    return !job.request.background or (h.priority_age_ns > 0 and now - job.submitted >= h.priority_age_ns);
}

fn chooseSpfAt(h: *LaneHost, now: i96) ?usize {
    const priced = ledger.priced(h);
    const alone = if (priced) !ledger.outstanding(h) else h.admitted.items.len == 0 and h.core.activeCount() == 0;
    const room: Wait = if (priced) .ledger_bytes else .pool_room;
    const cfg = h.share.balance.spf_cfg;
    var chosen: ?usize = null;
    var best: spf.Rank = undefined;
    var best_foreground = false;
    var oldest_blocked: ?spf.Rank = null;
    for (h.queued.items, 0..) |j, i| {
        if (spfCancelled(h, j)) continue;
        if (passedFor(h, j)) |w| {
            j.wait_reason = w;
            continue;
        }
        const tokens: u32 = @intCast(@min(j.request.prompt.len, std.math.maxInt(u32)));
        const rank = spf.Rank.queued(cfg, tokens, j.spf_wait_ticks, j.id);
        if (!alone and (h.info_.admit != null or priced) and !fits(h, j)) {
            j.wait_reason = room;
            if (rank.starving and (oldest_blocked == null or rank.beats(oldest_blocked.?))) oldest_blocked = rank;
            continue;
        }
        j.wait_reason = .engine_busy;
        const fg = isSpfForeground(h, j, now);
        if (chosen == null or (if (!rank.starving and !best.starving and fg != best_foreground) fg else rank.beats(best))) {
            chosen = i;
            best = rank;
            best_foreground = fg;
        }
    }
    const at = chosen orelse return null;
    // Once the highest-priority aged job needs room, let active jobs end without refilling their lanes.
    if (oldest_blocked) |blocked| if (blocked.beats(best)) return null;
    return at;
}

/// Wait ticks measure granted lanes, so a speculative pick, refused request, or failed promise never advances them.
pub fn admittedSpf(h: *LaneHost, admitted: *Job) void {
    if (!h.share.balance.spf_enabled) return;
    for (h.queued.items) |job| {
        if (job != admitted and !spfCancelled(h, job) and !passed(h, job)) job.spf_wait_ticks +|= 1;
    }
    admitted.spf_wait_ticks = 0;
}

/// The head, or one behind a head that waits for pool room, passing over prefix and read waiters.
fn chooseAt(h: *LaneHost, now: i96) ?usize {
    if (h.share.balance.spf_enabled) return chooseSpfAt(h, now);
    const ordinary = for (h.queued.items, 0..) |j, i| {
        j.wait_reason = passedFor(h, j) orelse break i;
    } else return null;
    const first = promoted(h, now, ordinary);
    if (h.info_.admit == null and !ledger.priced(h)) return first;
    // alone: whole pool is free (kept prefixes give their blocks back); a ledger counts leases, not live streams
    if (if (ledger.priced(h)) !ledger.outstanding(h) else h.core.activeCount() == 0) return first;
    const head = h.queued.items[first];
    if (fits(h, head)) return first;
    const room: Wait = if (ledger.priced(h)) .ledger_bytes else .pool_room;
    head.wait_reason = room;
    if (head.waits_since == null) head.waits_since = h.admissions;
    const rest = if (h.priority_age_ns <= 0) first + 1 else 0;
    // While earlier streams run, later requests that fit go first; then none do.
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
    if (ledger.never(h, job) != null) return true; // past a whole class: it goes on, to its refusal by name
    const fits_request = if (a.request_fits) |check|
        check(a.ctx, job.request)
    else
        a.fits(a.ctx, @intCast(job.request.prompt.len), job.request.max_tokens);
    return fits_request and ledger.fitsClasses(h, job);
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

/// If to admit several at once: prompts batch (beside chunked fills up to many_rows), two wait, two lanes free.
pub fn batches(h: *LaneHost) bool {
    if (@import("lane_host_mem_governor.zig").state(h) != null) return false;
    if (h.packed_prefill.enabled) {
        if (!h.packed_prefill.canBatch(h)) return false;
    } else {
        if (!h.core.batchesPrompts()) return false;
        if (h.core.fills() and h.core.backend.vtable.many_rows == 0) return false;
    }
    h.lock();
    defer h.unlock();
    const lanes_now = @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
    return h.queued.items.len >= 2 and lanes_now -| h.admitted.items.len >= 2;
}

/// Every queued request a lane is free for, prompts in passes the engine sizes (lone and warm ones as before).
pub fn many(h: *LaneHost) bool {
    if (h.packed_prefill.active(h)) return @import("lane_host_packed_prefill.zig").admitMany(h);
    var jobs: std.ArrayList(*Job) = .empty;
    defer jobs.deinit(h.gpa);
    var began: std.ArrayList(i96) = .empty;
    defer began.deinit(h.gpa);
    var took = false;
    const cap = h.core.backend.vtable.many_max;
    while (cap == 0 or jobs.items.len < cap) { // the rest stay queued: their own pass delivers sooner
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
        batched(h, &jobs, &began, job, at) catch {
            _ = h.launch(job, at); // no room to batch it: it starts alone, as a long prompt does
        };
    }
    const n = jobs.items.len;
    if (n == 1) return h.launch(jobs.items[0], began.items[0]);
    if (n == 0) return took;
    passes(h, jobs.items, began.items) catch for (jobs.items, began.items) |job, at| {
        _ = h.launch(job, at);
    };
    return took;
}

fn batched(h: *LaneHost, jobs: *std.ArrayList(*Job), began: *std.ArrayList(i96), job: *Job, at: i96) error{OutOfMemory}!void {
    try jobs.ensureUnusedCapacity(h.gpa, 1);
    try began.ensureUnusedCapacity(h.gpa, 1);
    jobs.appendAssumeCapacity(job);
    began.appendAssumeCapacity(at);
}

/// The jobs' prompts through `addStreams`; an allocation failure returns before any prompt runs.
fn passes(h: *LaneHost, jobs: []const *Job, began: []const i96) error{OutOfMemory}!void {
    const streams = try h.gpa.alloc(*lanes.Stream, jobs.len);
    defer h.gpa.free(streams);
    const errs = try h.gpa.alloc(?anyerror, jobs.len);
    defer h.gpa.free(errs);
    const done = try h.gpa.alloc(bool, jobs.len);
    defer h.gpa.free(done);
    for (jobs, streams) |job, *s| s.* = &job.stream;
    const load = @import("lane_host_load.zig");
    const t0 = load.clock(h);
    h.core.addStreams(streams, errs, done);
    load.creditBatch(h, jobs, done, t0); // one return, one credit: before any job reports alone
    for (jobs, began, errs) |job, at, err| {
        if (err) |e| {
            _ = h.failedPass(job, e);
            continue;
        }
        h.prefilled(job, at);
        _ = h.deliver(job);
    }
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

test "shortest prefill: repeated small backfills leave room for an aged large prompt" {
    const t = std.testing;
    const a = t.allocator;
    const Request = @import("engine_api.zig").Request;
    var cfg = try lanes.Config.init(a, .{}, 1, 0);
    defer cfg.deinit(a);
    var core: lanes.Engine = undefined;
    core.cfg = &cfg;
    core.live = .empty;
    defer core.live.deinit(a);
    var h = LaneHost.init(a, t.io, &core, .{ .lanes = 2 });
    defer h.queued.deinit(a);
    try h.share.balance.enableSpf(.{ .max_wait_ticks = 3, .aging_tokens_per_tick = 0 });

    const Pool = struct {
        free: u32 = 33,

        fn fits(ctx: *anyopaque, prompt: u32, reply: u32) bool {
            const pool: *@This() = @ptrCast(@alignCast(ctx));
            return prompt + reply <= pool.free;
        }
    };
    var pool: Pool = .{};
    h.info_.admit = .{ .ctx = &pool, .fits = Pool.fits };
    var running: lanes.Stream = undefined;
    running.finished = false;
    try core.live.append(a, &running);
    const large_tokens: [64]u32 = @splat(7);
    const small_tokens: [32]u32 = @splat(8);
    const large: Request = .{ .prompt = &large_tokens, .max_tokens = 1 };
    const small: Request = .{ .prompt = &small_tokens, .max_tokens = 1 };
    var large_job = testJob(&h, &large, 0);
    var small_job = testJob(&h, &small, 0);
    var held_job = testJob(&h, &large, 0);
    small_job.id = 2;
    held_job.id = 3;
    held_job.spf_wait_ticks = 10;
    held_job.prefix.leader = &small_job;
    try h.queued.appendSlice(a, &.{ &large_job, &small_job, &held_job });

    // At each opening, admitting another small request keeps the other slot using pool space.
    for (1..4) |age| {
        try t.expectEqual(@as(?usize, 1), chooseAt(&h, 0));
        try t.expectEqual(@as(u64, age - 1), large_job.spf_wait_ticks);
        admittedSpf(&h, &small_job);
        try t.expectEqual(@as(u64, age), large_job.spf_wait_ticks);
    }
    for (0..5) |_| {
        try t.expectEqual(@as(?usize, null), chooseAt(&h, 0));
        try t.expectEqual(@as(u64, 3), large_job.spf_wait_ticks);
        try t.expectEqual(Wait.pool_room, large_job.wait_reason);
        try t.expectEqual(Wait.prefix_cut, held_job.wait_reason);
        try t.expectEqual(@as(u64, 10), held_job.spf_wait_ticks);
    }

    // An even older request that fits still gets its turn before the pool reserve.
    small_job.spf_wait_ticks = 4;
    try t.expectEqual(@as(?usize, 1), chooseAt(&h, 0));
    admittedSpf(&h, &small_job);
    try t.expectEqual(@as(?usize, null), chooseAt(&h, 0));

    running.finished = true;
    pool.free = 66;
    try t.expectEqual(@as(?usize, 0), chooseAt(&h, 0));
    admittedSpf(&h, &large_job);
    try t.expectEqual(@as(u64, 0), large_job.spf_wait_ticks);
}

test "shortest prefill: OOM cancel_overflow and cancel_all_on_oom skip admission and wait aging" {
    const t = std.testing;
    const a = t.allocator;
    const Request = @import("engine_api.zig").Request;
    var cfg = try lanes.Config.init(a, .{}, 1, 0);
    defer cfg.deinit(a);
    var core: lanes.Engine = undefined;
    core.cfg = &cfg;
    core.live = .empty;
    defer core.live.deinit(a);
    var h = LaneHost.init(a, t.io, &core, .{ .lanes = 2 });
    defer h.queued.deinit(a);
    try h.share.balance.enableSpf(.{});

    const long_tokens: [64]u32 = @splat(1);
    const short_tokens: [8]u32 = @splat(2);
    const long_req: Request = .{ .prompt = &long_tokens, .max_tokens = 1 };
    const short_req: Request = .{ .prompt = &short_tokens, .max_tokens = 1 };
    var long_job = testJob(&h, &long_req, 0);
    var short_job = testJob(&h, &short_req, 0);
    long_job.id = 10;
    short_job.id = 11;
    try h.queued.appendSlice(a, &.{ &long_job, &short_job });

    // Without pending cancels, SPF picks the shorter job at index 1.
    try t.expectEqual(@as(?usize, 1), chooseAt(&h, 0));

    // Inline cancel_overflow (h.cancels empty): SPF skips the short job and does not age it.
    h.cancel_overflow[0] = short_job.id;
    h.cancel_overflow_len = 1;
    try t.expectEqual(@as(?usize, 0), chooseAt(&h, 0));
    admittedSpf(&h, &long_job);
    try t.expectEqual(@as(u64, 0), short_job.spf_wait_ticks);

    // Latched cancel_all_on_oom (cancels and overflow empty): SPF admits nothing and ages nothing.
    h.cancel_overflow_len = 0;
    h.cancel_all_on_oom = true;
    try t.expectEqual(@as(?usize, null), chooseAt(&h, 0));
    admittedSpf(&h, &long_job);
    try t.expectEqual(@as(u64, 0), short_job.spf_wait_ticks);
    try t.expectEqual(@as(u64, 0), long_job.spf_wait_ticks);
}
