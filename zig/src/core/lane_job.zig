//! One lane job owns its stream metadata and reports restored cache entries once.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const recalls = @import("lane_host_recall.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Id = api.Id;
const Request = api.Request;
const Sink = api.Sink;

pub const Job = struct {
    host: *LaneHost,
    id: Id,
    request: *const Request,
    sink: Sink,
    stream: lanes.Stream = undefined,
    proposer: lanes.SuffixLookup = undefined,
    recall: recalls.Slot = .{}, // its reads of Recall's record (lane_host_recall.zig)
    /// the family's proposer (LaneHost.proposers), in place of `proposer`
    custom: ?lanes.proposer.Proposer = null,
    patterns: ?*lanes.proposer.Pair = null,
    tail_patterns: lanes.tail_pattern.Wrapper = undefined,
    delivered: usize = 0,
    started: bool = false,
    prefill_sent: bool = false, // a lone driver's prefilled event went out
    fill_began: bool = false, // its first prompt chunk ran
    governed: @import("mem_governor_config.zig").Prefill = .{},
    progress_rows: u32 = 0, // the most prompt rows a progress event has shown (return_progress requests)
    submitted: i96 = 0,
    admitted_ns: ?i96 = null, // first admission only, retained if a background pass later yields
    served_ns: ?i96 = null, // its last token delivery while auto-serve samples (under the host mutex)
    fill_wait: usize = 0, // chunk choices it has waited since admission or its last chunk
    fill_lent_ns: f64 = 0, // decode time its prompt has lent replies (TENSORFOLD_PREFILL_ORDER=srpt)
    began: i96 = 0,
    /// The engine thread says the prompt pass is going: status readers may count this job's fill atomics.
    fill_on: std.atomic.Value(bool) = .init(false),
    load: @import("lane_host_load.zig").Pass = .{}, // this attempt's prompt pass in the load ledger
    prefilled: ?i96 = null,
    entry: ?*pc.Entry = null, // the kept state the backend restores, until its prompt pass reports
    materialized_saved: ?pc.Saved = null, // temporary native Saved decoded from CompressedSnapshots for async restore
    lent: ?u64 = null, // a filling job's kept state (its serial), given back until its first call borrows it again
    lent_pinned: bool = false, // representation-aware stores retain the borrower hold while this job is lent
    cache_promise: @import("prompt_cache_reserve.zig").Room = .{}, // net room for this pass, until kept or ended
    scoped: ?*@import("handover_stores.zig").Slot = null, // #2349: its handover scope's store, held while it runs
    handover_refused: bool = false, // #2349: its handed-over state failed to restore; nothing of a fresh prefill goes out
    fork_mark: bool = false,
    fork: pc.forks.Mark = .{}, // admitted learned fork mark and key, applied when this job saves
    marks: []const u32 = &.{}, // where the pass keeps states (gpa-owned)
    frame: u32 = 0, // exact family frame, before its compact cache-word hash
    key: []u32 = &.{}, // the request's cache key with its image frame in the first word (gpa-owned); empty: its own
    kept0: u64 = 0, // the store's kept count when the job looked it up
    request_gen: u64 = 0, // monotonic prompt-cache request generation shared across this job's marks
    seq: u64 = 0, // its admission's number
    waits_since: ?u64 = null, // the admissions count when it first waited at the head for pool room
    reached: u32 = 0, // the furthest mark its prompt pass has stood at, kept or not
    prefix: @import("lane_host_prefix.zig").Waiting = .{}, // its wait for another fill's cut, while queued
    fetch: @import("lane_host_fetch.zig").Ticket = .{}, // its disk state read ahead, while queued
    lease: @import("kv_ledger.zig").Lease = .{}, // its caches' bytes in the host's ledger, from admission to its end
    wait_reason: @import("wait_reason.zig").Wait = .engine_busy, // while queued: the hold its last admission try met
    fell_back: bool = false, // its saved prefix's restore fallback is counted (once a request)
    backlog: @import("lane_host_backlog.zig").Watch = .{}, // a slow reader's hold on its stream (engine thread only)
    memory_snap: ?*anyopaque = null, // Folded Memory Weights v3 transient Snap (freed on job finish)
    memory_prompt: []u32 = &.{}, // [M virtual prefix zeros ++ stripped user prompt] (gpa-owned)
    memory_refused: bool = false, // its memory prefix could not be restored: it runs its own prompt instead
    memory_version: ?u64 = null, // the published memory version its routing saw, which its reply reports
    why: pc.why.Why = .{}, // its lookup's reason; bypass until one runs
    remote: ?@import("lane_remote.zig").Filled = null, // a prefix another machine filled, until it is restored
    ticket: ?*@import("lane_remote.zig").Ticket = null, // its fill under way while it is queued
    remote_looked: bool = false, // queued, it was weighed for a remote fill once
    exported: bool = false, // a handoff request's state went to the exporter (or its failure did)
    cache_ticket: ?@import("rows_chain.zig").Name = null, // reply-end exact point queued for durable publication
    cut: [1]u32 = .{0}, // a handoff request's one chunk start: its prompt's last token
    adaptive_draft: ?@import("agent_loop/runtime_wiring.zig").AdaptiveDraftAdapter = null,
    spf_wait_ticks: u64 = 0,
    packed_pass: bool = false,

    /// Enables the opt-in adaptive speculative draft-length controller on this job's stream.
    pub fn enableAdaptiveDraft(job: *Job, cfg: @import("agent_loop/adaptive_draft.zig").Config, hint: @import("agent_loop/adaptive_draft.zig").ShapeHint) !void {
        job.adaptive_draft = try @import("agent_loop/runtime_wiring.zig").AdaptiveDraftAdapter.init(cfg, hint);
        job.stream.draft_budget = job.adaptive_draft.?.draftBudget();
    }

    pub fn adaptiveStats(job: *const Job) ?api.Stats.Adaptive {
        const cfg = job.host.core.cfg;
        const edit_cache = if (job.promptStore()) |cache| cache.rules.edit_cache orelse cfg.edit_cache else false;
        const depth = cfg.k.adaptive_depth; // #8034: TF_ADAPTIVE_DEPTH alone reports too
        if (!cfg.edit_cache and !cfg.suffix_vote and !edit_cache and !depth) return null;
        const votes = cfg.suffix_vote and job.started and job.custom == null;
        return .{
            .edit_cache = edit_cache,
            .suffix_vote = cfg.suffix_vote,
            .adaptive_depth = depth,
            .voted_tokens = if (votes) job.proposer.voted_tokens else 0,
            .voted_accepted = if (votes) job.proposer.voted_accepted else 0,
            .adjusted_estimates = if (depth and job.started) job.stream.adjustedEstimates() else 0,
        };
    }

    /// Record first admission once (a family planner's too, a yielding background pass's kept) and clear its wait.
    pub fn noteAdmission(job: *Job) void {
        job.wait_reason = .engine_busy;
        if (job.admitted_ns != null) return;
        const at = std.Io.Clock.awake.now(job.host.io).toNanoseconds();
        job.admitted_ns = at;
        if (job.host.auto_serve.mode != .off) job.host.auto_serve.lat.admitted(job, at); // under the host mutex
    }

    /// The words the cache names this request's states by.
    pub fn cacheKey(job: *const Job) []const u32 {
        return if (job.key.len > 0) job.key else job.request.cacheKey();
    }

    /// The store this job looks up and keeps in: its handover scope's own, or the shared cache (#2349).
    pub fn promptStore(job: *const Job) ?*pc.Store {
        if (job.request.scope == 0) return job.host.cache;
        return if (job.scoped) |x| x.store else null;
    }

    /// #2349: a scoped job whose handed-over state failed to restore. It fails; a fresh prefill never stands in.
    pub fn refusesHandover(job: *Job) bool {
        if (job.request.scope == 0 or !job.stream.reuse_failed) return false;
        job.handover_refused = true;
        if (job.scoped) |x| x.lost = true; // later requests in this scope fail too, none prefills in its place
        return true;
    }

    pub const refused_reason = "handover_not_loaded: the handed-over state failed to restore, so no fresh prefill stands in for it";

    /// The backend's prompt pass stands at a mark: the cache keeps the stream's state there.
    pub fn kept(ptr: *anyopaque, s: *lanes.Stream, at: u32) void {
        keepAt(ptr, s, at, false);
    }

    /// An interrupted pass reports its completed prefix; warm passes may hand it to a queued follow-up.
    pub fn interrupted(ptr: *anyopaque, s: *lanes.Stream, at: u32) void {
        keepAt(ptr, s, at, true);
    }

    fn keepAt(ptr: *anyopaque, s: *lanes.Stream, at: u32, cancelled: bool) void {
        if (s.external_splice.active()) return;
        const job: *Job = @ptrCast(@alignCast(ptr));
        job.reached = @max(job.reached, at); // a request waiting for this cut goes on, whether the store keeps it or not
        job.reported(); // before a keep can evict the entry the pass restored
        if (job.request.scope != 0 and s.reuse_failed) { // #2349: a refused handover's fallback prefill keeps nothing
            if (job.scoped) |x| x.lost = true;
            return;
        }
        if (job.request.scope != 0) { // #2349: its scope's own store, never the shared queue's
            const store = job.promptStore() orelse return;
            const previous_spliced = store.keep_spliced; // a spliced prefix's keeps stay spliced: never exported
            store.keep_spliced = s.reuse.spliced;
            defer store.keep_spliced = previous_spliced;
            const previous_draft_query = store.draft_query;
            store.draft_query = job.request.drafts;
            defer store.draft_query = previous_draft_query;
            _ = store.keepBornFrame(job.cacheKey(), job.request.bornLen(), at, s, job.request.chunks, job.host.spans(job.request), job.request.images, job.frame);
            return;
        }
        const store = job.host.cache orelse return;
        if (s.reuse.remote and !s.reuse_failed and !job.host.handoff.keep_remote) return; // TF_PREFILL_KEEP=0: nothing on a pulled prefix
        const previous_remote = store.keep_remote;
        store.keep_remote = s.reuse.remote and !s.reuse_failed;
        defer store.keep_remote = previous_remote;
        const previous_spliced = store.keep_spliced;
        store.keep_spliced = s.reuse.spliced and !s.reuse_failed;
        defer store.keep_spliced = previous_spliced;
        const cache = @import("lane_cache_queue.zig");
        if (cancelled) cache.interrupted(job.host, job, s, at) else cache.keep(job.host, job, s, at);
    }

    /// The warm pass's keep of `s`'s state at `at`, kept as remote when it stands on a remote prefix.
    pub fn keep(job: *Job, s: *lanes.Stream, at: u32) void {
        if (s.external_splice.active()) return;
        const store = job.host.cache orelse return;
        if (s.reuse.remote and !s.reuse_failed and !job.host.handoff.keep_remote) return; // TF_PREFILL_KEEP=0
        store.keep_remote = s.reuse.remote and !s.reuse_failed; // on another machine's prefix (a refused copy prefilled here)
        defer store.keep_remote = false;
        const previous_spliced = store.keep_spliced;
        store.keep_spliced = s.reuse.spliced and !s.reuse_failed;
        defer store.keep_spliced = previous_spliced;
        const previous_draft_query = store.draft_query;
        store.draft_query = job.request.drafts;
        defer store.draft_query = previous_draft_query;
        _ = store.keepBornFrame(job.cacheKey(), job.request.bornLen(), at, s, job.request.chunks, job.host.spans(job.request), job.request.images, job.frame);
    }

    /// Releases any native snapshot temporarily materialized from lossless compressed RAM for this job.
    pub fn dropMaterialized(job: *Job) void {
        const mat = job.materialized_saved orelse return;
        job.materialized_saved = null;
        if (job.started and job.stream.reuse.saved == mat) job.stream.reuse.saved = null;
        if (job.promptStore()) |store| if (store.ram_compress) |rc| rc.dropMaterialized(mat);
    }

    /// Report a restored prefix or its failed copy; an untouched prefix remains kept.
    pub fn reported(job: *Job) void {
        job.dropMaterialized();
        @import("lane_remote.zig").drop(job);
        @import("lane_export.zig").unexported(job);
        const e = job.entry orelse return;
        job.entry = null;
        const store = job.promptStore() orelse return;
        if (!job.started) return store.release(e);
        job.stream.reuse.saved = null; // the backend restores before its first chunk; a later keep may free it
        const ok = !job.stream.reuse_failed and job.stream.cached == e.at;
        if (job.stream.reuse_failed or ok) store.resumedWithReason(e, job.cacheKey(), if (ok) null else job.stream.reuse_error orelse error.RestoreRejected) else store.release(e);
    }

    /// Into the fill queue: representation-aware stores keep its borrower hold until reborrow or abandonment.
    pub fn lending(job: *Job) *Job {
        if (job.request.scope != 0) return job; // #2349: a scoped job keeps its borrow, so no lookup again finds a shorter state
        job.dropMaterialized();
        const e = job.entry orelse return job;
        const store = job.host.cache orelse return job;
        if (e.serial == 0) return job; // not the index's (it numbers every entry it adds): the borrow stays
        job.lent = e.serial;
        job.entry = null;
        job.lent_pinned = store.representationAware();
        if (!job.lent_pinned) store.release(e);
        return job;
    }

    /// First call: borrow the kept state again; if evicted while waiting, fill from the start (exact).
    pub fn reborrow(job: *Job) void {
        const serial = job.lent orelse return;
        job.lent = null;
        const pinned = job.lent_pinned;
        job.lent_pinned = false;
        const store = job.host.cache orelse return;
        const found = if (pinned) store.reborrowLent(serial) else store.reborrow(serial);
        if (found) |e| {
            if (store.ram_compress) |rc| {
                const mat = rc.materialize(e.saved) catch |err| {
                    store.resumedWithReason(e, job.cacheKey(), err);
                    @import("lane_stream.zig").lookAgain(job.host, job);
                    return;
                };
                job.materialized_saved = mat;
                if (job.started) job.stream.reuse.saved = mat;
            }
            job.entry = e;
            return;
        }
        @import("lane_stream.zig").lookAgain(job.host, job); // gone since: marks, promise and fill as a fresh admission's
    }
};

/// Whether a stream's kept state is restored or refused (or none was offered): its lookup can be reported.
pub fn restoreSettled(s: *const lanes.Stream) bool {
    return s.reuse.saved == null or s.reuse_failed or s.cached > 0;
}
