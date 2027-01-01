//! The prefix wait: a cut another prompt fills waits to keep it; an identical prompt joins the whole fill.
const std = @import("std");
const api = @import("engine_api.zig");
const exports = @import("lane_export.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const modes = @import("cache_modes.zig");
const inflight = @import("agent_loop/inflight_prefix.zig");
const wiring = @import("agent_loop/runtime_wiring.zig");
const ledger = @import("agent_loop/prefix_tree_ledger.zig");

/// A queued request's wait for `leader` to stand at `at` from `since`; `whole`: it covers the leader's whole fill.
pub const Waiting = struct { leader: ?*const Job = null, id: api.Id = 0, at: u32 = 0, since: i96 = 0, waited: bool = false, whole: bool = false, waiter_ticket: ?inflight.WaiterTicket = null };

/// The wait's bound (TENSORFOLD_PREFIX_WAIT_MS, 0: off) and what it did.
pub const Wait = struct {
    ns: i96 = @as(i96, default_ms) * std.time.ns_per_ms,
    discover: bool = false,
    discover_raw_grid: bool = false, // a backend may qualify only the stock, zero-anchored text grid
    waits: u64 = 0, // requests that waited for another fill's cut
    joins: u64 = 0, // of them, whole-fill joins: identical prompts that waited for a leader's whole fill
    timeouts: u64 = 0, // of them, released at the bound with the cut not reached
    inflight: wiring.InflightPrefixTracker = .{},
    /// The shared-prefix ledger over prefix_tree_cow (TENSORFOLD_PREFIX_TREE; bookkeeping only).
    tree: ledger.Ledger = .{},
    tree_enabled: bool = false,

    pub const default_ms: u32 = 60_000;

    /// Releases any lazily allocated in-flight prefix coordinator state on host shutdown.
    pub fn deinit(self: *Wait) void {
        self.inflight.deinit();
        self.tree.deinit();
    }

    pub fn fromEnv() Wait {
        var w: Wait = .{ .ns = @as(i96, @import("sys").environment.read(u32, "TENSORFOLD_PREFIX_WAIT_MS", default_ms) catch default_ms) * std.time.ns_per_ms };
        w.tree_enabled = @import("sys").environment.read(bool, "TENSORFOLD_PREFIX_TREE", false) catch false;
        w.tree.config.total_pages = @import("sys").environment.read(u32, "TENSORFOLD_PREFIX_TREE_PAGES", ledger.default_pages) catch ledger.default_pages;
        return w;
    }

    /// A bound from its text: whole milliseconds, 0 off; anything else is the default.
    pub fn fromText(text: []const u8) Wait {
        const t = std.mem.trim(u8, text, " \t");
        if (t.len == 0 or t[0] < '0' or t[0] > '9') return .{};
        const ms = std.fmt.parseInt(u32, t, 10) catch return .{};
        return .{ .ns = @as(i96, ms) * std.time.ns_per_ms };
    }
};

/// Whether queued `job` waits for another fill's cut (the lock held).
pub fn waiting(job: *const Job) bool {
    return job.prefix.leader != null;
}

/// Whether `job`, picked for a lane, waits instead: a cut its lookup would resume, or its own whole fill (lock held).
pub fn waits(h: *LaneHost, job: *Job) bool {
    if (job.prefix.waited or h.prefix.ns <= 0 or !h.core.fills()) return false; // a request waits once: no cycle
    const store = h.cache orelse return false;
    const r = job.request;
    if (!keyed(r)) return false;
    const spans = h.spans(r);
    const previous_salt = store.salt;
    store.salt = r.cacheSalt();
    defer store.salt = previous_salt;
    const key = exports.resumable(r);
    const have: u32 = if (store.findFor(key, r.chunks, spans, r.drafts)) |e| e.at else 0;
    const least = have +| @max(store.rules.min_gap, 1); // a cut this far past what is kept already
    var best: Waiting = .{};
    for (h.filling.items) |l| { // admitted fills never wait, so the oldest always runs
        if (h.prefix.tree_enabled and l.started and l.prefilled == null and !l.request.background and keyed(l.request)) {
            // the ledger's model digest binds engine identity once, then blocks dedup by content
            if (h.prefix.tree.tree == null) h.prefix.tree.model_digest = wiring.modelRevisionHash(h.info_);
            const lt = ledger.tenantId(l.request.cacheSalt());
            h.prefix.tree.openFill(h.gpa, l.id, &lt, exports.resumable(l.request));
        }
        if (!l.started or l.prefilled != null or l.request.background or !keyed(l.request) or l.request.cacheSalt() != r.cacheSalt()) continue;
        if (l.stream.reuse.pulled) continue; // a fresh pull has no eligible earlier mark
        // Whole fills join only where the waiter can resume the saved representation.
        if (l.marks.len > 0 and store.most != 0 and joinable(h, r, spans, l) and exports.keeps(l, l.cut[0]) and
            (!r.drafts or store.draftableAt(l.cut[0], l.request.drafts)) and room(h, job, l))
        {
            best = .{ .leader = l, .id = l.id, .whole = true };
            break; // filling order: the oldest leader
        }
        for (l.marks) |at| {
            // a pass that began past a mark (slot 0's in-place resume, unseen by the plan) never stands there
            if (at <= l.reached or at <= l.stream.cached or at < least or at <= best.at) continue;
            if (r.drafts and !store.draftableAt(at, l.request.drafts)) continue;
            if (!exports.keeps(l, at)) continue; // a handoff's cut is kept only where its store resumes it
            if (store.wouldServe(key, r.chunks, spans, l.request.cacheKey(), h.spans(l.request), at))
                best = .{ .leader = l, .id = l.id, .at = at };
        }
    }
    if (best.leader == null and (h.prefix.discover or h.prefix.discover_raw_grid))
        best = @import("lane_fork.zig").extend(h, job, least) orelse return false;
    if (best.leader == null) return false;
    best.since = std.Io.Clock.awake.now(h.io).toNanoseconds();
    best.waited = true;
    if (best.whole) {
        const l = best.leader.?;
        const rev = wiring.modelRevisionHash(h.info_);
        const tag = wiring.kvLayoutTag(h.info_, r.cacheSalt());
        best.waiter_ticket = h.prefix.inflight.registerOrJoin(h.gpa, @intFromPtr(l), l.id, job.id, rev, l.request.prompt, tag);
    }
    if (h.prefix.tree_enabled) {
        // the waiting request pins the fill blocks it shares until retireJob releases its sequence
        if (h.prefix.tree.tree == null) h.prefix.tree.model_digest = wiring.modelRevisionHash(h.info_);
        const wt = ledger.tenantId(r.cacheSalt());
        _ = h.prefix.tree.attachWaiter(h.gpa, job.id, &wt, key);
    }
    job.prefix = best;
    h.prefix.waits += 1;
    if (best.whole) h.prefix.joins += 1;
    return true;
}

/// Whether filling `l` is the waiter's own prompt: key tokens, raw tokens and spans, no mark consulted (lock held).
fn joinable(h: *LaneHost, r: *const api.Request, spans: []const [2]u32, l: *const Job) bool {
    if (r.cacheSalt() != l.request.cacheSalt()) return false;
    if (!std.mem.eql(u32, r.cacheKey(), l.request.cacheKey())) return false;
    if (!std.mem.eql(u32, r.prompt, l.request.prompt)) return false;
    return modes.equal(spans, h.spans(l.request), @intCast(l.request.prompt.len));
}

/// Whether `l` holds fewer whole-fill waiters than the admission cap (lock held).
fn room(h: *LaneHost, job: *const Job, l: *const Job) bool {
    const cap = @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
    var held: usize = 0;
    for (h.queued.items) |j| {
        if (j == job) continue;
        if (j.prefix.whole and j.prefix.leader == l and j.prefix.id == l.id) held += 1;
    }
    return held < cap;
}

/// Books a newly admitted fill's shared prompt blocks on the ledger, waiter or not (lock held).
pub fn bookFill(h: *LaneHost, job: *const Job) void {
    const r = job.request;
    if (!h.prefix.tree_enabled or r.background or !keyed(r)) return;
    if (h.prefix.tree.tree == null) h.prefix.tree.model_digest = wiring.modelRevisionHash(h.info_);
    const lt = ledger.tenantId(r.cacheSalt());
    h.prefix.tree.openFill(h.gpa, job.id, &lt, exports.resumable(r));
}

/// A request whose states the cache keys by its tokens alone, as the host's lookup does (no pictures).
fn keyed(r: *const api.Request) bool {
    return r.scope == 0 and !r.promptOnly() and r.prompt_logprobs == null and !r.untaught and r.images.len == 0 and r.audios.len == 0 and r.cacheKey().len > 0;
}

/// Waiting requests go on in queue order: the cut stood, the whole fill is done, the leader left, or the bound passed.
pub fn release(h: *LaneHost) void {
    var now: ?i96 = null;
    for (h.queued.items) |job| {
        const w = job.prefix;
        const leader = w.leader orelse continue;
        const live = for (h.filling.items) |l| {
            if (l == leader and l.id == w.id) break l; // the same job, not a later one at its address
        } else null;
        if (live) |l| {
            const pending = if (w.whole) l.prefilled == null else (l.reached < w.at and l.prefilled == null);
            if (pending) {
                const t = now orelse std.Io.Clock.awake.now(h.io).toNanoseconds();
                now = t;
                if (t - w.since < h.prefix.ns) continue;
                h.prefix.timeouts += 1;
            } else if (w.whole) {
                h.prefix.inflight.finishLeader(@intFromPtr(l));
            }
        } else if (w.whole) {
            h.prefix.inflight.cancelLeader(@intFromPtr(leader));
        }
        if (job.prefix.waiter_ticket) |ticket| {
            h.prefix.inflight.detachWaiter(ticket);
            job.prefix.waiter_ticket = null;
        }
        job.prefix.leader = null;
    }
    sweepLeaders(h);
}

/// Retires a finishing or cancelled job's waiter ticket and leader tracking under the host lock.
pub fn retireJob(h: *LaneHost, job: *Job) void {
    if (job.prefix.waiter_ticket) |ticket| {
        h.prefix.inflight.detachWaiter(ticket);
        job.prefix.waiter_ticket = null;
    }
    job.prefix.leader = null;
    h.prefix.tree.close(job.id);
    const ptr = @intFromPtr(job);
    if (job.prefilled != null) h.prefix.inflight.finishLeader(ptr) else h.prefix.inflight.cancelLeader(ptr);
}

/// Retires tracked leaders that have completed prefill or left h.filling even if all waiters detached.
fn sweepLeaders(h: *LaneHost) void {
    if (h.prefix.inflight.leaderCount() == 0) return;
    var active_buf: [64]usize = undefined;
    var count: usize = 0;
    for (h.filling.items) |l| {
        if (l.prefilled == null and count < active_buf.len) {
            active_buf[count] = @intFromPtr(l);
            count += 1;
        }
    }
    h.prefix.inflight.sweepInactiveLeaders(active_buf[0..count]);
}
