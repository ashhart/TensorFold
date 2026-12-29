//! The lane core served to the HTTP threads: one thread owns ``core`` and steps rounds while any stream lives.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const status = @import("lane_host_status.zig");
const learn = @import("lane_host_learn.zig");
const lone = @import("lane_host_lone.zig");
const fill = @import("lane_host_fill.zig");
const admit = @import("lane_host_admit.zig");
const recalls = @import("lane_host_recall.zig");
const ends = @import("lane_host_end.zig");
const rows_host = @import("lane_host_rows.zig");
const pressure = @import("lane_host_pressure.zig");
const load = @import("lane_host_load.zig");
const ledger = @import("lane_host_ledger.zig");
const Allocator = std.mem.Allocator;
const Id = api.Id;
const Request = api.Request;
const Sink = api.Sink;
const Event = api.Event;
const Engine = api.Engine;
const Info = api.Info;
const Reason = api.Reason;
const Stats = api.Stats;
pub const Rounds = rounds.Rounds;
pub const Proposers = rounds.Proposers;
const rounds = @import("lane_rounds.zig");
const scoring = @import("lane_host_score.zig");
const memory_host = @import("lane_host_memory.zig");
const lane_stream = @import("lane_stream.zig");
const lane_halt = @import("lane_halt.zig");
const lane_trace = @import("lane_trace.zig");
const reply_keep = @import("lane_host_reply_keep.zig");
const remote = @import("lane_remote.zig");

pub const LaneHost = struct {
    pub const Elastic = @import("cache_elastic.zig").Pool;
    pub const IdleReclaim = @import("lane_idle_reclaim.zig");
    elastic: ?*Elastic = null,
    gpa: Allocator,
    io: std.Io,
    core: *lanes.Engine,
    info_: Info,
    min_match: i64 = 4,
    proposers: ?Proposers = null, // a family's own copy proposer (null: lanes.SuffixLookup at `min_match`)
    mutex: std.Io.Mutex = .init,
    wake: std.Io.Condition = .init,
    queued: std.ArrayList(*Job) = .empty,
    admitted: std.ArrayList(*Job) = .empty,
    filling: std.ArrayList(*Job) = .empty, // admitted jobs whose prompt is still going in, a chunk a round, oldest first
    cancels: std.ArrayList(Id) = .empty,
    cancel_overflow: [16]Id = undefined,
    cancel_overflow_len: u8 = 0,
    cancel_all_on_oom: bool = false,
    oom_cancel_fallbacks: std.atomic.Value(u64) = .init(0),
    closing: std.atomic.Value(bool) = .init(false),
    stale: std.atomic.Value(bool) = .init(false), // the learner's last step: a put-back has not reached the device, so replies are refused
    st: @import("lane_host_status.zig").State = .{},
    /// `halt`'s reason: what is left finishes failed with it (null: a stop cancels what is left)
    halt_reason: ?[]const u8 = null,
    thread: ?std.Thread = null,
    decoded: std.ArrayList(status.Mark) = .empty, // tokens a round landed, for the 2 s decode rate
    /// A Metal engine's keepalive target, set by the family that owns the queue; null keeps the ticker off.
    keepalive_target: ?api.keepalive.Target = null,
    lone: ?api.Lone = null, // the backend's driver for a lone greedy stream; null: every stream in the lane core
    lone_job: ?*Job = null, // the job that driver holds now
    cache_at: i64 = 0, // wall-clock ms of the last full cache and disk copy (republished at 1 Hz at most)
    page_disk: ?*@import("prompt_page_disk.zig").Tier = null,
    share_store: ?ShareStore = null, // TF_KV_SHARE: a family's store keeps prompts as pool pages (no `cache` then)
    cache: ?*pc.Store = null, // kept prompt states (engine thread only); the backend restores and saves them
    scoped: @import("handover_stores.zig").Stores = .{}, // #2349: each handover scope's own store (engine thread only)
    handoff: remote.Bind = .{}, // remote prefix, export, keep
    recall: ?*lanes.recall_store.Store = null, // Recall's record: drafts from earlier requests (lane_host_recall.zig)
    decoded_rows: bool = false, // the backend prefills Request.decode_spans with decoded rows' arithmetic, cache or not
    health: ?api.HealthSource = null,
    fsr: ?@import("engine_status.zig").FsrSource = null, // the backend's SSD-expert cache counts; null: Status.fsr stays null
    frame_key: ?*const fn (images: []const api.Image) u32 = null, // a family's image frame (0: text's), in the cache key
    memory: ?api.MemorySource = null, // the backend's memory counts; null: Engine.memory reports none
    explain: ?api.Explain = null, // the backend's words for a request it refuses; null: the error's name
    learner: ?api.Learner = null, // the family's Sliding Weights learner; null: learn requests are refused
    folded_memory: ?api.MemoryController = null, // Folded Memory Weights v3 controller (engine thread only)
    mem_ops: memory_host.Queue = .{}, // synchronous teach/save/forget ops waiting for an idle engine
    lessons: std.ArrayList(Lesson) = .empty, // learn requests waiting for an idle engine
    lesson_open: bool = false, // the learner holds a begun job (engine thread only)
    admissions: u64 = 0, // jobs admitted so far: each job's `seq`
    memory_lanes: ?usize = null, // lanes the backend had memory for at its last LaneMemory, until a job ends
    warm_quiet: u64 = 0, // ns a warm pass waits for other work before its first chunk (0: none), set by its family
    disk: rows_host.Disk = .{}, // the Mac app's questions about kept states, and the disk writer's quiet
    unread_limits: @import("lane_host_backlog.zig").Limits = .{}, // how far a streamed reply's reader may fall behind
    scores: scoring.Queue = .{}, // decisions' label scores waiting for the engine thread (lane_host_score.zig)
    on_thread: ?ThreadInit = null, // runs first on the engine thread: binds a per-thread backend such as CUDA
    rounds: ?Rounds = null, // opt-in family round planner: prompt pieces, decode rows in one pass; null: whole prompts
    pieces: std.ArrayList(Rounds.Piece) = .empty,
    share: fill.Share = .{}, // prompt work's share of wall time beside decoding streams (lane_host_fill.zig)
    srpt: @import("lane_host_srpt.zig").Srpt = .{}, // TENSORFOLD_PREFILL_ORDER=srpt: less work left goes first
    decode_cap: bool = false, // --decode-share given by flag (the env never opts in): a chunk-invariant family may cap
    between_rows: u32 = 0, // TENSORFOLD_PREFILL_BETWEEN: a long prompt's rows a visit beside decoders (0: one chunk)
    prefix: @import("lane_host_prefix.zig").Wait = .{}, // a request's wait for a cut another prompt is filling
    priority_age_ns: i96 = 0, // a background request older than this may precede foreground work (0: FIFO)
    finals: std.ArrayList(usize) = .empty,
    pressure: ?@import("memory_pressure.zig").Governor = null, // OS memory pressure (lane_host_pressure.zig); null: off
    stall: @import("lane_stall.zig").Watch = .{}, // --stall-seconds' sentinel over the work scopes below; off: no thread
    activity: ?@import("lane_activity.zig").Activity = null, // owned work scopes for a backend's watchdog; null: off
    weight_release: ?@import("lane_activity.zig").WeightRelease = null, // restore before admission, release at idle
    idle_reclaim: ?IdleReclaim.Owner = null,
    failure: ?@import("lane_activity.zig").Failure = null, // hears a round's or request's error; null: off
    load: load.State = .{}, // this host's part of the server's load ledger (lane_host_load.zig)
    capacity: ?load.Source = null, // how the engine holds KV, set before start; null: no capacity group
    kv: ?@import("kv_ledger.zig").Ledger = null, // Info.ledger's budget or the paged pool's (lane_host_ledger.zig)
    trace: ?*lane_trace.Trace = null, // TF_LANE_TRACE=<file>, read once at start (unless set before); null: no trace
    myelin: ?api.MyelinHook = null, // --myelin: live self-evolving Metal 4 runtime and /myelin API; null: off
    auto_serve: @import("lane_host_auto_serve.zig").State = .{}, // --auto-serve-tuner: opt-in shadow/canary
    keep_reply: bool = false, // opt-in exact reply-end snapshot before slot release (lane_host_reply_keep.zig)
    reply_hook: reply_keep.Hook = .{},
    packed_prefill: @import("lane_host_packed_prefill.zig").State = .{},
    pub const ThreadInit = struct { ctx: *anyopaque, run: *const fn (ctx: *anyopaque) anyerror!void };
    const Lesson = struct { request: *const api.LearnRequest, sink: api.LearnSink };
    pub const Job = @import("lane_job.zig").Job;
    pub const Load = load;

    pub const Remote = remote; // #1594 step 2b: lane_remote.zig, and the producer side in lane_export.zig
    pub const Export = @import("lane_export.zig");

    pub fn init(gpa: Allocator, io: std.Io, core: *lanes.Engine, info_: Info) LaneHost {
        var shown = info_.ofLanes();
        shown.draft_kv = shown.draft_kv orelse core.cfg.draft_kv;
        shown.draft_sources = shown.draft_sources.ofLanes(core.cfg, shown.lanes);
        return .{ .gpa = gpa, .io = io, .core = core, .info_ = shown, .share = fill.decodeShare.resolved(info_.decode_share, info_.default_decode_share), .decode_cap = fill.decodeShare.capped(info_.decode_share, info_.default_decode_share), .prefix = .fromEnv(), .priority_age_ns = @import("lane_host_admit.zig").ageFromEnv(), .pressure = .fromEnv(), .srpt = .fromEnv(), .between_rows = @import("lane_host_between.zig").fromEnv(), .kv = ledger.of(info_) };
    }
    /// A paged family's pool counts in this host's ledger, the only test its promises pass (#1943); before `start`.
    pub fn countPool(h: *LaneHost, pool: anytype) error{ PoolHasHost, NoClassHook }!void {
        return ledger.count(h, pool);
    }
    /// The pool counts on its own pages again (a host that never started).
    pub fn uncountPool(h: *LaneHost) void {
        ledger.uncount(h);
    }

    pub fn start(h: *LaneHost) !void {
        try admit.configureSpf(h, try @import("sys").environment.read(bool, "TENSORFOLD_ADMISSION_SPF", false));
        h.core.cfg.checkSharedPrices() catch {
            std.log.err("shared rounds would draft unpriced: no shared-round cost table (time the target's windows, or set shared_heads = false)", .{});
            return error.UnpricedSharedDrafts;
        };
        if (h.cache) |cache| cache.rules.edit_cache = cache.rules.edit_cache orelse h.core.cfg.edit_cache;
        if (h.rounds != null and ledger.priced(h)) return error.LedgerWithRounds; // a planner admits past takeJob
        // opened here, not at init: an owner failing before start leaks no file; a failed start closes it below
        lane_trace.openInto(&h.trace, h.gpa, h.io);
        errdefer lane_trace.drop(&h.trace);
        if (h.rounds != null and !h.core.backend.pieces()) return error.PiecesUnsupported; // a drafter wrapper runs whole prompts
        try @import("lane_host_packed_prefill.zig").configureFromEnv(h);
        reply_keep.attach(h);
        errdefer reply_keep.detach(h);
        h.thread = try std.Thread.spawn(.{ .stack_size = 16 << 20 }, run, .{h});
    }

    /// Stops admitting, cancels what is left and joins the engine thread (after `halt`: the thread is gone already).
    pub fn stop(h: *LaneHost) void {
        rows_host.drainThread(h);
        reply_keep.detach(h);
        h.stall.stop();
        ledger.checkIdle(h); // the engine thread has ended every job
        ledger.uncount(h); // a paged pool outlives the host: its own pages admit it again
        rows_host.close(h);
        @import("lane_host_fetch.zig").stop(h);
        scoring.close(h);
        memory_host.close(h);
        const closed: api.LearnEvent = .{ .done = .{ .message = "the engine closed" } };
        for (h.lessons.items) |l| l.sink.event(l.sink.ctx, &closed);
        h.lessons.deinit(h.gpa);
        h.queued.deinit(h.gpa);
        h.admitted.deinit(h.gpa);
        h.filling.deinit(h.gpa);
        h.cancels.deinit(h.gpa);
        h.decoded.deinit(h.gpa);
        @import("lane_host_status.zig").freeSlots(h);
        h.pieces.deinit(h.gpa);
        h.finals.deinit(h.gpa);
        lane_trace.drop(&h.trace);
    }

    /// A drain's deadline: the round in flight completes on every rank, so the ranks stop at the same boundary.
    pub const halt = lane_halt.halt;
    pub const wakeForMyelin = @import("lane_host_myelin.zig").wake;

    pub fn engine(h: *LaneHost) Engine {
        // decisions' label scores only when the backend gives them, so the route refuses as before otherwise
        const vt = h.core.backend.vtable;
        return .{ .ctx = h, .vtable = if (vt.score != null and vt.decide != null) &decided_vtable else if (vt.score != null) &scored_vtable else &plain_vtable };
    }

    /// Advertise cache availability and warm policy, preserving the family's rewind policy for later attachment.
    pub fn advertiseCache(h: *LaneHost, store: ?*pc.Store) void {
        h.info_.prompt_cache = store != null;
        h.info_.warm_turns = store != null and store.?.rules.warm != .off;
    }

    const plain_vtable: Engine.VTable = .{
        .info = infoFn,
        .submit = submitFn,
        .cancel = cancelFn,
        .status = status.read,
        .memory = memoryFn,
        .keepalive = keepaliveFn,
        .learn = learn.submit,
        .recall = recalls.attach,
        .imprint = rows_host.ask,
        .withdraw_imprint = rows_host.withdraw,
        .drain = rows_host.drain,
        .load = load.attach,
        .memory_op = memory_host.call,
        .myelin = @import("lane_host_myelin.zig").apiFn,
        .configure_stall = @import("lane_host_stall.zig").configure,
        .configure_auto_serve = @import("lane_host_auto_serve.zig").configure,
    };

    const scored_vtable = @import("lane_host_vtable.zig").scoring(plain_vtable, scoring.score, null);
    const decided_vtable = @import("lane_host_vtable.zig").scoring(plain_vtable, scoring.score, scoring.decide);

    /// The family's queue as a keepalive target, when it set one.
    fn keepaliveFn(ctx: *anyopaque) ?api.keepalive.Target {
        return self(ctx).keepalive_target;
    }

    fn self(ctx: *anyopaque) *LaneHost {
        return @ptrCast(@alignCast(ctx));
    }

    /// A family's share store: it keeps prompts as the cache does, and keys them by salt when `salted`.
    pub const ShareStore = struct { salted: bool };

    fn infoFn(ctx: *anyopaque) Info {
        const h = self(ctx);
        var i = h.info_;
        i.prompt_cache = i.prompt_cache or h.share_store != null;
        // Its store uses the cache key; Recall skips salted requests.
        i.cache_salt = h.cache != null or (if (h.share_store) |x| x.salted else false);
        return i;
    }

    fn submitFn(ctx: *anyopaque, id: Id, request: *const Request, sink: Sink) api.SubmitError!void {
        const h = self(ctx);
        if (h.stall.unhealthy.load(.acquire)) return error.Closed;
        if (@import("lane_prompt_only.zig").refuses(h, request) or !@import("lane_export.zig").exportable(h, request)) return error.InvalidRequest;
        if (h.closing.load(.acquire)) return error.Closed; // a stopped host has freed the queues status publication walks
        const job = h.gpa.create(Job) catch return error.Busy;
        job.* = .{ .host = h, .id = id, .request = request, .sink = sink, .submitted = std.Io.Clock.awake.now(h.io).toNanoseconds() };
        // written before the lock: a trace line never holds the host's mutex (a refused request's line stays alone)
        if (h.trace) |t| t.line(.{ .t0_ns = job.submitted, .t1_ns = job.submitted, .kind = .submit, .id = id, .rows_to = request.prompt.len });
        h.mutex.lockUncancelable(h.io);
        defer @import("lane_host_status.zig").publish(h); // a reader sees the queue at once, after the unlock below
        defer h.unlock();
        const unavailable = h.closing.load(.acquire) or h.stall.unhealthy.load(.acquire) or (if (h.health) |source| !source.read(source.ctx) else false);
        if (admit.queueFull(h.queued.items.len) or unavailable or h.stale.load(.acquire) or pressure.refuses(h)) {
            h.gpa.destroy(job);
            return if (admit.queueFull(h.queued.items.len)) error.Busy else if (unavailable) error.Closed else if (h.stale.load(.acquire)) error.Stale else error.MemoryPressure;
        }
        try @import("lane_activity.zig").restore(h, job);
        var at = h.queued.items.len; // foreground before background, each in arrival order (the Python job queue's priority)
        while (!request.background and at > 0 and h.queued.items[at - 1].request.background) at -= 1;
        h.queued.insert(h.gpa, at, job) catch {
            h.gpa.destroy(job);
            return error.Busy;
        };
        @import("lane_host_warm.zig").supersede(h, job);
        h.load.started += 1;
        h.wake.signal(h.io);
    }

    fn cancelFn(ctx: *anyopaque, id: Id) void {
        ends.queueCancel(self(ctx), id);
    }

    fn memoryFn(ctx: *anyopaque, reset_peak: bool) ?api.Memory {
        const source = self(ctx).memory orelse return null;
        return source.read(source.ctx, reset_peak);
    }

    pub fn emit(job: *Job, event: Event) void {
        job.sink.event(job.sink.ctx, job.id, &event);
    }

    /// A job's cancel hook for its prompt pass: its id is in `cancels`, or the host is closing (read under the lock).
    pub fn cancelled(ctx: *anyopaque) bool {
        const job: *Job = @ptrCast(@alignCast(ctx));
        job.host.lock();
        defer job.host.unlock();
        return job.host.closing.load(.acquire) or ends.cancelPending(job.host, job.id);
    }

    /// A background pass's yield hook: a foreground request waits, a prompt fills or a stream decodes (under the lock).
    pub fn yieldsTo(ctx: *anyopaque) bool {
        const job: *Job = @ptrCast(@alignCast(ctx));
        job.host.lock();
        defer job.host.unlock();
        return @import("lane_host_warm.zig").otherWork(job.host, job);
    }

    /// A foreground request is queued (they queue ahead of every background one); the caller holds the lock.
    pub fn foregroundWaiting(h: *const LaneHost) bool {
        return h.queued.items.len > 0 and !h.queued.items[0].request.background;
    }

    /// Waits `warm_quiet` for other work (a request, a decoding stream, a cancel): true if none came.
    fn quiet(h: *LaneHost, job: *const Job) bool {
        const until: std.Io.Timeout = .{ .deadline = .fromNow(h.io, .{ .raw = .fromNanoseconds(h.warm_quiet), .clock = .awake }) };
        h.lock();
        defer h.unlock();
        while (!h.closing.load(.acquire) and !@import("lane_host_warm.zig").otherWork(h, job) and !ends.cancelPending(h, job.id)) {
            h.wake.waitTimeout(h.io, &h.mutex, until) catch |e| return e == error.Timeout;
        }
        h.load.yields += @intFromBool(!h.closing.load(.acquire) and !ends.cancelPending(h, job.id)); // foreground work came
        return false;
    }

    /// Hands a stream the tokens its rounds committed since the last delivery (their logprob rows first).
    pub fn send(h: *LaneHost, job: *Job) void {
        ends.send(h, job);
    }

    /// Sends a stream's new tokens; true once it has finished and left the lists a status read walks.
    pub fn deliver(h: *LaneHost, job: *Job) bool {
        return ends.deliver(h, job);
    }

    pub fn finish(h: *LaneHost, job: *Job, reason: Reason, message: []const u8) void {
        if (reason == .cancelled) load.progress(h, job);
        h.lock();
        h.memory_lanes = null; // a lane may have freed: the next admission asks the backend for memory again
        ledger.release(h, job); // its stream's caches are already freed (reaped, discarded or released)
        load.ended(job);
        h.unlock();
        if (h.rounds) |rd| rd.vtable.left(rd.ctx, @intFromPtr(job));
        job.reported();
        job.cache_promise = .{};
        const adaptive = if (job.started) job.adaptiveStats() else null;
        if (job.scoped) |x| h.scoped.release(h.gpa, h.cache.?, x);
        h.gpa.free(job.marks);
        h.gpa.free(job.key);
        const s = &job.stream;
        const stats: Stats = if (job.started) .{ .rounds = s.rounds, .grammar = if (s.grammar_time.windows > 0) s.grammar_time else null, .drafted = s.drafted, .accepted = s.accepted, .min_rows = s.min_rows, .prefill_widths = s.prefill_widths.items, .loop_period = s.loop_period, .gpu_seconds = s.gpu_seconds, .memory_version = job.memory_version, .prefill_seconds = if (job.prefilled) |done| @as(f64, @floatFromInt(@as(i64, @intCast(@max(0, done - job.began))))) / 1e9 else null, .remote_prefix = if (s.reuse.remote) s.cached else 0, .pulled_prefix = if (s.reuse.pulled) s.cached else 0, .prompt_cache = if (h.cache != null) job.why.ended(job.stream.cached) else if (job.stream.cache_why) |w| w.ended(job.stream.cached) else null } else .{};
        var told = if (job.started) recalls.finished(h, job, reason, stats) else stats;
        told.adaptive = adaptive;
        if (job.started and job.custom == null and job.request.draft_token_ids.len > 0) {
            const replay = job.proposer.replay;
            told.replay = .{ .checked = replay.checked, .kept = replay.kept };
        }
        told.queued_seconds = if (job.admitted_ns) |at| @as(f64, @floatFromInt(@max(0, at - job.submitted))) / 1e9 else 0;
        if (job.started and job.delivered > 0 and job.request.max_tokens > 0 and
            !job.request.background and !job.request.untaught and (reason == .stop or reason == .length))
            if (job.request.usage) |u| u.done(u.ctx, job.stream.pocket_usage);
        emit(job, .{ .finished = .{ .reason = reason, .stats = told, .message = message, .failure_code = if (reason == .failed and job.handover_refused) .handover_not_loaded else null, .cache_ticket = job.cache_ticket } });
        if (job.started) {
            if (s.grammar) |g| g.deinit(h.gpa);
            s.deinit(h.gpa);
            lane_stream.freeProposer(h, job);
            recalls.release(job);
        }
        if (job.memory_snap) |snap| {
            if (h.folded_memory) |fm| fm.dropSnap(fm.ctx, snap);
            job.memory_snap = null;
        }
        if (job.memory_prompt.len > 0) {
            h.gpa.free(job.memory_prompt);
            job.memory_prompt = &.{};
        }
        h.gpa.destroy(job);
    }

    pub fn lock(h: *LaneHost) void {
        if (@import("lane_host_status.zig").takeEngineLock(h)) return;
        h.mutex.lockUncancelable(h.io);
    }

    /// Every list change ends here: the ledger hears what it changed before the lock is released.
    pub fn unlock(h: *LaneHost) void {
        load.publish(h);
        h.mutex.unlock(h.io);
    }

    /// The next queued request into a free lane (or several, when the backend batches prompts); false when none can go.
    pub fn admitOne(h: *LaneHost) bool {
        if (admit.batches(h)) return admit.many(h);
        const job = switch (h.takeJob()) {
            .none => return false,
            .failed => return true,
            .job => |j| j,
        };
        const began = h.setup(job) orelse return true;
        return h.launch(job, began);
    }

    pub const Taken = union(enum) { none, failed, job: *Job };

    /// The next queued request a lane is free for, moved to the admitted list (`failed`: it was finished instead).
    pub fn takeJob(h: *LaneHost) Taken {
        h.lock();
        // a request past a whole class is refused first; else pick refuses over-window/table or chooses a runnable job
        const at = if (admit.refused(h)) |r| r else switch (admit.pick(h) orelse {
            h.unlock();
            return .none;
        }) {
            .admit => |a| a,
            .refuse => |r| { // it can never fit: finished here, before any pass or rank step; its reason was computed once
                const job = h.queued.orderedRemove(r.at);
                h.load.failures[@backingInt(load.Failure.prompt_too_large)] += 1;
                h.unlock();
                h.finish(job, .failed, r.why);
                return .failed;
            },
        };
        if (ledger.never(h, h.queued.items[at])) |why| { // past the budget alone or a class: no release makes it fit
            const job = h.queued.orderedRemove(at);
            h.load.failures[@backingInt(load.Failure.prompt_too_large)] += 1;
            h.unlock();
            h.finish(job, .failed, why);
            return .failed;
        }
        if (!ledger.promise(h, h.queued.items[at])) { // bytes before any stream: the job stays queued, nothing taken
            h.queued.items[at].wait_reason = .ledger_bytes;
            h.unlock();
            return .none;
        }
        const job = h.queued.orderedRemove(at);
        job.noteAdmission();
        job.seq = h.admissions;
        h.admissions += 1;
        h.admitted.append(h.gpa, job) catch {
            h.unlock();
            h.finish(job, .failed, "out of memory");
            return .failed;
        };
        admit.admittedSpf(h, job);
        h.unlock();
        return .{ .job = job };
    }

    /// A taken job's stream, set up to start; null when the job ended instead (dropped or cancelled).
    pub fn setup(h: *LaneHost, job: *Job) ?i96 {
        const r = job.request;
        if (r.background and r.max_tokens == 0 and h.warm_quiet > 0 and !h.quiet(job)) return h.ended(h.cancel(job)); // other work came first
        if (!lane_stream.open(h, job)) return null; // the job was finished instead
        return job.began;
    }

    fn ended(_: *LaneHost, _: bool) ?i96 {
        return null;
    }

    /// Whether a set-up job starts outside a shared prompt pass: a warm pass, or the lone driver's.
    pub fn startsAlone(h: *LaneHost, job: *Job) bool {
        if (job.request.promptOnly()) return false;
        return (job.request.max_tokens == 0 and h.info_.warm_turns) or lone.fits(h, job);
    }

    /// A set-up job into the engine: a warm pass, the lone driver, the fill queue, or its own prompt pass.
    pub fn launch(h: *LaneHost, job: *Job, began: i96) bool {
        const r = job.request;
        if (!r.promptOnly() and r.max_tokens == 0 and h.info_.warm_turns) return @import("lane_host_warm.zig").pass(h, job, began);
        if (!r.promptOnly() and lone.fits(h, job)) return lone.run(h, job, began, false);
        if (h.core.fills()) {
            h.filling.append(h.gpa, job.lending()) catch return h.drop(job, "out of memory"); // its kept state lent until its first call
            @import("lane_host_prefix.zig").bookFill(h, job); // the ledger books each admitted fill, waiter or not
            return true;
        }
        load.calling(h, job);
        h.core.addStreamCommitted(&job.stream, .{ .ptr = job, .call = firstCommitted }) catch |e| return h.failedPass(job, e);
        if (job.refusesHandover()) return h.drop(job, Job.refused_reason);
        h.prefilled(job, began);
        if (r.promptOnly()) return @import("lane_prompt_only.zig").complete(h, job, null);
        _ = h.deliver(job);
        return true;
    }

    /// A prompt pass that failed: cancelled, no lane memory yet (back to the queue), or the backend's words.
    pub fn failedPass(h: *LaneHost, job: *Job, e: anyerror) bool {
        return switch (e) {
            error.Cancelled => h.cancel(job),
            error.LaneMemory => ends.requeue(h, job),
            else => ends.dropFailed(h, job, e),
        };
    }

    /// A reply's grammar from the server's compiler (Info.structures engines get requests that carry one).
    pub fn constraint(h: *LaneHost, st: api.Structure) !*lanes.grammar.Constraint {
        const c = st.compiler orelse return error.NoGrammarCompiler;
        // the server's compile, without the lock
        const k = if (st.compiled) |g| try c.constrained(h.gpa, g, st.after) else try c.constraint(h.gpa, h.io, @fromBackingInt(@intCast(@backingInt(st.kind))), st.text, st.after);
        errdefer k.deinit(h.gpa);
        if (st.budget) try k.arm();
        return k;
    }

    pub fn firstCommitted(ptr: *anyopaque) void {
        const job: *Job = @ptrCast(@alignCast(ptr));
        if (job.refusesHandover()) return; // #2349: the pass's caller fails it; no token of a fresh prefill is sent
        job.host.prefilled(job, job.began);
        job.host.send(job);
    }

    pub fn prefilled(h: *LaneHost, job: *Job, began: i96) void {
        job.cache_promise = .{};
        if (job.prefilled != null) return;
        const done = std.Io.Clock.awake.now(h.io).toNanoseconds();
        job.fill_on.store(false, .release); // the pass reported: status readers stop counting this fill
        const effective_len = job.stream.prompt().len;
        const filled_new = effective_len -| job.stream.cached;
        h.lock();
        if (done > began) h.st.prefill_rate = @as(f64, @floatFromInt(filled_new)) / (@as(f64, @floatFromInt(done - began)) / 1e9);
        h.st.prefill_at = done;
        job.prefilled = done;
        const prompt_ns = load.credit(h, job);
        h.unlock();
        @import("lane_host_status.zig").publish(h); // the fill ends here
        rows_host.prefilled(h, filled_new, done - began);
        h.packed_prefill.notePrefilled(job, filled_new, prompt_ns);
        job.reported();
        if (job.memory_snap == null and job.request.scope == 0) if (h.cache) |store| {
            store.report(job.request.prompt.len, remote.cachedOwn(job), store.counts.kept - job.kept0, done);
            if (job.request.promptOnly()) {
                // never kept, so a repeat of it is not worth noting
            } else if (job.request.images.len == 0 and (job.request.cache_key.len == 0 or job.request.salted)) {
                store.repeat_log.note(store.gpa, store.rules.repeat_min, job.cacheKey()); // a text prompt, by its salt
            } else if (store.rules.repeat_keyed and job.request.cache_key.len > 0) {
                store.repeat_log.note(store.gpa, store.rules.repeat_min, job.cacheKey());
            }
        };
        @import("lane_host_progress.zig").filled(job); // a progress stream's last count, before its prefilled event
        emit(job, .{ .prefilled = if (job.memory_snap != null) 0 else remote.cachedOwn(job) });
        if (job.stream.prompt_logprobs != null) emit(job, .{ .prompt_logprobs = job.stream.prompt_rows.items });
        recalls.prompted(h, job);
    }

    /// A request's decoded prompt rows, for a backend that keeps their bits (`decoded_rows`); otherwise none.
    pub fn spans(h: *const LaneHost, r: *const Request) []const [2]u32 {
        return if (h.decoded_rows) r.decode_spans else &.{};
    }

    pub fn words(h: *const LaneHost, e: anyerror) []const u8 {
        const x = h.explain orelse return @errorName(e);
        return x.text(x.ctx, e) orelse @errorName(e);
    }

    /// A missing or lost handed-over state fails with its typed cause, never a fresh-prefill fallback.
    pub fn dropHandover(h: *LaneHost, job: *Job, message: []const u8) bool {
        job.handover_refused = true;
        return h.drop(job, message);
    }

    pub fn drop(h: *LaneHost, job: *Job, message: []const u8) bool {
        h.remove(job);
        if (job.started and !job.stream.finished) h.core.discard(&job.stream);
        @import("lane_host_status.zig").noteLive(h); // the job left the list before the event, its tokens with it
        h.finish(job, .failed, message);
        return true;
    }

    /// A job cancelled in its prompt pass, its lane already released (by a `halt`: failed with its reason).
    pub fn cancel(h: *LaneHost, job: *Job) bool {
        h.remove(job);
        h.lock();
        const why = h.halt_reason;
        h.unlock();
        @import("lane_host_status.zig").noteLive(h); // the job left the list before the event, its tokens with it
        h.finish(job, if (why == null) .cancelled else .failed, why orelse "");
        return true;
    }

    pub fn remove(h: *LaneHost, job: *Job) void {
        fill.unfill(h, job);
        h.lock();
        defer h.unlock();
        for (h.admitted.items, 0..) |j, i| if (j == job) {
            _ = h.admitted.orderedRemove(i);
            return;
        };
    }

    fn run(h: *LaneHost) void {
        @import("lane_host_run.zig").run(h);
    }
};

test {
    _ = @import("lane_trace.zig");
    _ = @import("lane_host_decode_share_test.zig");
    _ = @import("lane_host_between_test.zig");
    _ = @import("lane_host_srpt.zig");
    _ = @import("lane_host_env.zig");
    _ = @import("lane_host_frame_test.zig");
    _ = @import("lane_host_tests.zig");
    _ = @import("lane_host_fetch.zig");
    _ = @import("lane_host_cache_queue_test.zig");
    _ = @import("lane_host_reply_keep.zig");
    _ = @import("lane_host_auto_serve_test.zig");
    _ = @import("lane_host_packed_prefill_test.zig");
    _ = @import("lane_host_unified_test.zig");
}
