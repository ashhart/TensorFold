//! Flash Next behind the native server: one reply at a time, sampled on the GPU on request (speed-up mode greedy only).
const std = @import("std");
pub const draft_sources: api.DraftSources = .{ .mtp = true, .copies = true };
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const snap = api.prompt_cache.status;
const FsrRun = @FieldType(@typeInfo(@FieldType(fx.Engine, "r")).pointer.child, "fsr");
const tf = @import("tensorfold");
const fx = tf.flashnext_engine;
const dflash = @import("flashnext_dflash.zig");
const pc = api.prompt_cache;
const cache_fit = @import("cache_fit.zig");
const cache_setup = @import("flashnext_cache_setup.zig");
const disk = @import("flashnext_disk.zig");
const Snaps = @import("flashnext_snaps.zig").Snaps;
const Resident = @import("resident.zig").Resident;
const images = @import("flashnext_images.zig");
const precog = @import("flashnext_precog.zig");
const holdResident = @import("flashnext_residency.zig").hold;
const dropResident = @import("flashnext_residency.zig").drop;
const Allocator = std.mem.Allocator;
pub const Job = struct {
    id: api.Id,
    request: *const api.Request,
    sink: api.Sink,
    emitted: std.ArrayList(u32) = .empty,
    queued: i96 = 0, // submitted: the wait before `began` is the engine finishing what it was doing
    began: i96 = 0,
    prefill_sent: bool = false,
    prefilled: ?i96 = null,
    cached: u32 = 0, // prompt tokens restored from the prompt cache
    restore_ns: i96 = 0, // the cache's lookup and restore before the prompt pass
    keep_ns: i96 = 0, // the cache's saves at the pass's marks
    key: []const u32 = &.{}, // the cache's words for its states: the prompt, or with images its image-keyed words
};
/// The engine's thread owns the GPU; requests wait their turn, foreground first, each in arrival order.
pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    eng: *fx.Engine,
    external: ?*dflash.Adapter = null,
    shared_gdn_pipe: @FieldType(tf.flashnext_replay.Run, "gdn_pipe") = null,
    warm: mtl.keepalive.Target = undefined, // the engine's queue, for the server's idle ticker
    resident: ?Resident = null, // the engine's buffers, kept wired between requests
    info_: api.Info,
    load_limit: u64 = 0,
    mutex: std.Io.Mutex = .init,
    wake: std.Io.Condition = .init,
    queued: std.ArrayList(*Job) = .empty,
    cancels: std.ArrayList(api.Id) = .empty,
    health_source: ?api.HealthSource = null,
    follower: ?std.Thread = null, // speed-up mode's rank 1: the thread running rank 0's requests
    running: ?*Job = null,
    closing: bool = false,
    thread: ?std.Thread = null,
    decoded: std.ArrayList(Mark) = .empty, // tokens each round landed, for the 2 s decode rate
    prefill_rate: f64 = 0,
    prefill_at: i96 = 0,
    live_prompt: u64 = 0, // the running reply's prompt tokens, for status (which never reads the job: finish frees it)
    live_generated: u64 = 0,
    prefilling: bool = false, // the engine thread's prompt pass is running (status reads it under this lock)
    cache: ?pc.Store = null, // kept prompt states (engine thread only); null: no reuse (rank 1, a zero budget)
    constrained: ?*@import("flashnext_constraint_run.zig").Cache = null, // strict replies' own states, made on first use
    cache_status: ?api.Status.PromptCache = null, // published under the lock; status never reads the store
    disk_status: ?api.Status.DiskCache = null, // published beside it, after the store stops mutating
    fsr: FsrRun = null, // the engine's FSR counters, set at open: status never reads the engine itself
    prompt: []const u32 = &.{}, // the request in the engine (speed-up mode names kept states by its tokens)
    saved: std.ArrayList(u32) = .empty, // this request's marks the cache kept (speed-up: rank 1 drops the others)
    learned: ?api.prompt_imprint.Imprint = null, // --learn: shared states on disk, read back by later servers
    disk: api.ImprintDisk = .{}, // the Mac app's questions about kept states, and the disk writer's quiet
    served: u64 = 0, // requests taken from the queue: a new one restarts the writer's quiet
    vis: ?*images.Vision = null, // --vision: the image tower and its prompt rows
    const Mark = struct { at: i96, tokens: u64 };
    const window_ns: i96 = 2 * std.time.ns_per_s;
    pub fn start(h: *Host) !void {
        h.thread = try std.Thread.spawn(.{ .stack_size = 16 << 20 }, run, .{h});
    }
    /// Stops admitting, cancels what waits, lets the running reply end at its next round and joins the thread.
    pub fn stop(h: *Host) void {
        drainFn(h);
        h.disk.close(h.gpa);
        h.queued.deinit(h.gpa);
        h.cancels.deinit(h.gpa);
        h.decoded.deinit(h.gpa);
    }
    /// A container constant: a literal with a call in a field lives on the stack, so engine() handed it out dangling.
    const vtable: api.Engine.VTable = .{ .info = infoFn, .submit = submitFn, .cancel = cancelFn, .status = statusFn, .memory = memoryFn, .keepalive = keepaliveFn, .imprint = disk.ask(Host), .drain = drainFn };

    pub fn engine(h: *Host) api.Engine {
        return .{ .ctx = h, .vtable = &vtable };
    }

    /// Engine.drain, and stop's first half: closing, what waits cancelled, writes finished, the thread joined.
    fn drainFn(ctx: *anyopaque) void {
        const h = self(ctx);
        h.lock();
        h.closing = true;
        h.wake.broadcast(h.io);
        h.unlock();
        if (h.thread) |t| t.join();
        h.thread = null;
    }

    /// The engine's queue as a keepalive target: the ticker commits a tiny buffer on it while idle.
    fn keepaliveFn(ctx: *anyopaque) ?api.keepalive.Target {
        const h: *Host = @ptrCast(@alignCast(ctx));
        return .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    }

    fn self(ctx: *anyopaque) *Host {
        return @ptrCast(@alignCast(ctx));
    }
    pub fn lock(h: *Host) void {
        h.mutex.lockUncancelable(h.io);
    }
    pub fn unlock(h: *Host) void {
        h.mutex.unlock(h.io);
    }
    pub fn now(h: *Host) i96 {
        return std.Io.Clock.awake.now(h.io).toNanoseconds();
    }
    fn infoFn(ctx: *anyopaque) api.Info {
        return self(ctx).info_;
    }

    fn submitFn(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const h = self(ctx);
        if (request.handoff != null) return error.InvalidRequest; // it exports no states (--mcdma-produce)
        const job = h.gpa.create(Job) catch return error.Busy;
        job.* = .{ .id = id, .request = request, .sink = sink, .queued = h.now() };
        h.lock();
        defer h.unlock();
        if (h.closing or (if (h.health_source) |source| !source.read(source.ctx) else false)) {
            h.gpa.destroy(job);
            return error.Closed;
        }
        var at = h.queued.items.len; // foreground before background, each in arrival order
        while (!request.background and at > 0 and h.queued.items[at - 1].request.background) at -= 1;
        h.queued.insert(h.gpa, at, job) catch {
            h.gpa.destroy(job);
            return error.Busy;
        };
        h.wake.signal(h.io);
    }

    fn cancelFn(ctx: *anyopaque, id: api.Id) void {
        const h = self(ctx);
        h.lock();
        defer h.unlock();
        for (h.queued.items, 0..) |job, i| if (job.id == id) {
            _ = h.queued.orderedRemove(i);
            h.unlock();
            h.finish(job, .cancelled, .{}, "");
            h.lock();
            return;
        };
        h.cancels.append(h.gpa, id) catch {};
    }

    fn statusFn(ctx: *anyopaque, out: *api.Status, stream_tokens: []u32) void {
        const h = self(ctx);
        h.lock();
        defer h.unlock();
        const t = h.now();
        var tokens: u64 = 0;
        for (h.decoded.items) |m| {
            if (m.at >= t - window_ns) tokens += m.tokens;
        }
        var n: usize = 0;
        var generation_tokens: u64 = 0;
        if (h.running != null and stream_tokens.len > 0) {
            stream_tokens[0] = @intCast(h.live_prompt + h.live_generated);
            generation_tokens = h.live_generated;
            n = 1;
        }
        out.* = .{
            .healthy = !h.closing and (if (h.health_source) |source| source.read(source.ctx) else true),
            .failure = if (h.health_source) |source| (if (source.reason) |read| read(source.ctx) else null) else null,
            .stop = if (h.health_source) |source| (if (source.stop) |read| read(source.ctx) else null) else null,
            .running = @intFromBool(h.running != null),
            .waiting = @intCast(h.queued.items.len),
            .decode_tokens_per_second = @as(f64, @floatFromInt(tokens)) / 2.0,
            .prefill_tokens_per_second = if (t - h.prefill_at <= window_ns) h.prefill_rate else 0,
            .streams = n,
            .generation_tokens = generation_tokens,
            .prompt_cache = h.cache_status,
            .disk = h.disk_status,
            .fsr = if (h.fsr) |rt| if (rt.snapshot()) |c| .from(c) else null else null,
            .fill_unknown = h.prefilling, // this backend reports no fill counters: the page says so, not idle
        };
    }

    fn memoryFn(ctx: *anyopaque, reset_peak: bool) ?api.Memory {
        return cache_fit.hostMemory(self(ctx).load_limit, reset_peak);
    }
    pub fn emit(job: *Job, event: api.Event) void {
        job.sink.event(job.sink.ctx, job.id, &event);
    }

    pub fn finish(h: *Host, job: *Job, reason: api.Reason, stats: api.Stats, message: []const u8) void {
        h.lock();
        if (h.running == job) h.running = null; // before finished is out: status must not see a job about to be freed
        h.unlock();
        emit(job, .{ .finished = .{ .reason = reason, .stats = stats, .message = message } });
        job.emitted.deinit(h.gpa);
        h.gpa.destroy(job);
    }
    pub fn noteDecoded(h: *Host, n: usize) void {
        const t = h.now();
        h.lock();
        defer h.unlock();
        var keep: usize = 0;
        for (h.decoded.items) |m| {
            if (m.at < t - window_ns) continue;
            h.decoded.items[keep] = m;
            keep += 1;
        }
        h.decoded.shrinkRetainingCapacity(keep);
        h.decoded.append(h.gpa, .{ .at = t, .tokens = n }) catch {};
    }

    fn run(h: *Host) void {
        while (true) {
            h.lock();
            if ((h.queued.items.len == 0 or h.disk.holding()) and !h.closing) { // a flush goes before the next request
                const ms_: i64 = if (disk.idleWork(h)) 10 else 100; // writes waiting for the quiet look again soon
                if (ms_ == 100 or !h.disk.quiet(h.served, h.now())) h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .fromMilliseconds(ms_), .clock = .awake } }) catch {};
                h.unlock();
                _ = disk.idleStep(h);
                continue;
            }
            if (h.closing) {
                var left = h.queued; // taken whole, as the lane host's close does: no copy to fail and drop them
                h.queued = .empty;
                h.unlock();
                for (left.items) |job| h.finish(job, .cancelled, .{}, "");
                left.deinit(h.gpa);
                // --learn's half-made cut settled, then what waits for disk written under the stop's deadline
                if (h.cache) |*store| if (store.imprint) |im| api.prompt_learn.settle(store, im);
                if (h.cache) |*store| if (store.disk) |r| {
                    _ = api.prompt_cache.rows.write.drain(r, api.prompt_cache.rows.write.nowNs() + 20 * std.time.ns_per_s);
                };
                return;
            }
            if (h.queued.items.len == 0) {
                h.unlock();
                continue;
            }
            const job = h.queued.orderedRemove(0);
            h.served += 1;
            h.running = job;
            h.live_prompt = job.request.prompt.len;
            h.live_generated = 0;
            h.prefilling = true; // its prompt pass starts: status shows an unknown-progress fill until it reports
            h.cancels.clearRetainingCapacity(); // a cancel for an id no longer queued or running
            h.unlock();
            h.serve(job);
            if (h.fsr) |rt| rt.publish(); // the reply's last counts, not those of its last 1 Hz copy
            h.lock();
            h.cache_status = if (h.cache) |*s| snap.PromptCache(s) else null;
            h.disk_status = if (h.cache) |*s| snap.Disk(s) else null;
            h.running = null;
            h.prefilling = false;
            h.live_generated = 0;
            const idle = h.queued.items.len == 0;
            h.unlock();
            if (idle and h.cache != null) { // the next turn's save finds its pages touched, unless a request comes first
                const t0 = h.now();
                const got = h.eng.snap_pool.ready(h.eng.r.device, fx.NEXT_TURN, .{ .ctx = h, .check = waiting }, h.cache.?.room());
                if (got.cap > 0) std.log.info("prompt cache: readied {d} of {d} MiB for the next save in {d:.1} ms", .{ got.touched >> 20, got.cap >> 20, ms(h.now() - t0) });
            }
        }
    }
    fn waiting(ctx: *anyopaque) bool {
        const h = self(ctx);
        h.lock();
        defer h.unlock();
        return h.queued.items.len > 0 or h.closing;
    }

    /// The reply's callbacks from the engine's rounds.
    pub const Ctx = struct {
        h: *Host,
        job: *Job,
        precog_cap: precog.Capture = .{},

        fn prefilled(ctx: *anyopaque) void {
            const c: *Ctx = @ptrCast(@alignCast(ctx));
            const h = c.h;
            const done = h.now();
            h.lock();
            if (done > c.job.began) h.prefill_rate = @as(f64, @floatFromInt(c.job.request.prompt.len - c.job.cached)) / (@as(f64, @floatFromInt(done - c.job.began)) / 1e9);
            h.prefill_at = done;
            h.prefilling = false; // the pass reported: status stops showing an unknown-progress fill
            c.job.prefilled = done;
            h.unlock();
            if (h.cache) |*store| if (store.disk) |r| r.prefilled(c.job.request.prompt.len - c.job.cached, done - c.job.began);
            c.job.prefill_sent = true;
            emit(c.job, .{ .prefilled = c.job.cached });
        }

        fn marked(ctx: *anyopaque, at: usize) void {
            const c: *Ctx = @ptrCast(@alignCast(ctx));
            if (precog.onMark(&c.precog_cap, c.h, c.job.request, at)) return;
            const t0 = c.h.now();
            if (c.h.cache) |*store| {
                const r = c.job.request;
                const frame = tf.flashnext_replay.vis_prompt.frameKey(r.images);
                const prev_salt = store.salt;
                store.salt = r.cacheSalt();
                defer store.salt = prev_salt;
                if (store.keepBornFrame(c.job.key, r.bornLen(), @intCast(at), null, r.chunks, &.{}, r.images, frame))
                    c.h.saved.append(c.h.gpa, @intCast(at)) catch {}; // held here: rank 1 keeps its copy
            }
            c.job.keep_ns += c.h.now() - t0;
        }

        fn tokens(ctx: *anyopaque, toks: []const u32) bool {
            const c: *Ctx = @ptrCast(@alignCast(ctx));
            const job = c.job;
            var matched = false;
            var n: usize = 0;
            for (toks) |t| { // stop strings are checked after each token, as the lane core does
                job.emitted.append(c.h.gpa, t) catch return true;
                n += 1;
                if (job.request.stop) |s| if (s.check(s.ctx, job.emitted.items)) {
                    matched = true;
                    break;
                };
            }
            emit(job, .{ .tokens = toks[0..n] });
            c.h.lock();
            c.h.live_generated = @intCast(job.emitted.items.len);
            c.h.unlock();
            c.h.noteDecoded(n);
            return matched;
        }

        pub fn cancelled(ctx: *anyopaque) bool {
            const c: *Ctx = @ptrCast(@alignCast(ctx));
            if (c.precog_cap.err != null) return true;
            const h = c.h;
            h.lock();
            defer h.unlock();
            if (h.closing) return true;
            // a reply's background pass yields to a waiting request
            if (c.job.request.background and h.queued.items.len > 0 and !h.queued.items[0].request.background) return true;
            return std.mem.indexOfScalar(api.Id, h.cancels.items, c.job.id) != null;
        }
    };

    /// What a reply finishes with: h.finish frees the job and lets the server free its request, so serve calls it last.
    const Fin = struct { reason: api.Reason = .failed, stats: api.Stats = .{}, message: []const u8 = "" };

    fn serve(h: *Host, job: *Job) void {
        if (job.request.structure != null) return @import("flashnext_constraint.zig").serve(h, job);
        var fin: Fin = .{};
        defer h.finish(job, fin.reason, fin.stats, fin.message); // after every defer below: they read the job and its request
        const r = job.request;
        job.began = h.now();
        if (h.eng.followsPeer()) {
            emit(job, .{ .prefilled = 0 });
            fin.message = "speed-up mode: this Mac runs rank 0's requests; send requests to rank 0";
            return;
        }
        var c: Ctx = .{ .h = h, .job = job };
        const sampled: ?api.Sampling = if (r.sampling) |s| (if (s.temperature > 0) s else null) else null;
        const out: fx.Out = .{
            .ctx = &c,
            .prefilled = Ctx.prefilled,
            .tokens = Ctx.tokens,
            .cancelled = Ctx.cancelled,
            .marked = Ctx.marked,
            .sampling = sampled,
            .retain_prompt_mtp = h.cache != null,
            .external_draft = if (r.drafts) if (h.external) |d| d.draft() else null else null,
        };
        const depth: ?usize = if (r.drafts) null else 0;
        const budget: fx.Think = if (r.think_budget > 0) .{ .budget = r.think_budget, .close = r.think_close, .end = r.think_end } else .{};
        var arena: std.heap.ArenaAllocator = .init(h.gpa);
        defer arena.deinit();
        var plan: pc.Plan = .{};
        const kept0 = if (h.cache) |*store| store.counts.kept else 0;
        const t_begin = h.now();
        h.prompt = r.prompt; // a learned state read back in `begin` is named by these tokens
        job.key = if (r.images.len > 0) images.key(arena.allocator(), r) catch r.prompt else r.prompt; // a state fits its frame alone
        const frame = tf.flashnext_replay.vis_prompt.frameKey(r.images);
        const precog_mode = precog.modeOf(r);
        var cap_marks_buf: [1]u32 = .{0};
        if (precog_mode != .none) {
            precog.prepare(h, job, arena.allocator(), frame, &cap_marks_buf, &plan) catch |e| {
                emit(job, .{ .prefilled = 0 });
                fin.message = @errorName(e);
                return;
            };
        } else if (h.cache) |*store| if (r.prompt.len + r.max_tokens + fx.MARGIN <= h.eng.r.window.capacity) {
            const prev_salt, const prev_q, const prev_f = .{ store.salt, store.image_query, store.image_frame };
            store.salt, store.image_query, store.image_frame = .{ r.cacheSalt(), r.images, frame };
            defer {
                store.salt, store.image_query, store.image_frame = .{ prev_salt, prev_q, prev_f };
            }
            plan = store.beginUser(arena.allocator(), job.key, r.history_len, r.rewind_len, r.user_end, r.shared_prefixes, &.{}, null, &.{}) catch .{};
            if (r.isWarmContinuation()) store.request_gen |= pc.Store.continuation_bit;
        };
        var vis: ?*tf.flashnext_replay.vis_prompt.VisPrompt = null;
        defer images.release(h.eng, vis);
        if (r.images.len > 0) { // the tower's rows over the image tokens past the resume point
            const v = h.vis orelse {
                emit(job, .{ .prefilled = 0 });
                fin.message = "this server reads no images (start it with --vision)";
                return;
            };
            vis = images.build(v, h.eng, arena.allocator(), r.images, r.prompt.len, plan.from, false) catch |e| {
                emit(job, .{ .prefilled = 0 });
                fin.message = @errorName(e);
                return;
            };
            h.eng.m.vis = vis;
        }
        job.restore_ns = h.now() - t_begin;
        job.cached = plan.from;
        defer if (job.prefilled) |done| std.log.info("prompt pass: {d} -> {d} tokens in {d:.1} ms (waited {d:.1} ms; lookup and restore {d:.1} ms, peer handoff {d:.1} ms, keeps {d:.1} ms)", .{ job.cached, r.prompt.len, ms(done - job.began), ms(job.began - job.queued), ms(job.restore_ns), ms(h.eng.handoff_ns), ms(job.keep_ns) });
        h.saved.clearRetainingCapacity();
        defer if (h.cache) |*store| store.report(r.prompt.len, job.cached, store.counts.kept - kept0, h.now());
        defer if (h.eng.r.tp != null) for (plan.marks) |mk| if (std.mem.indexOfScalar(u32, h.saved.items, mk) == null) {
            h.eng.peer_drops.append(h.gpa, fx.keyOf(r.prompt[0 .. mk + 1])) catch {}; // rank 1 kept it, this Mac didn't
        };
        const res = h.eng.generateFrom(r.prompt, plan.from, plan.marks, r.max_tokens, r.eos, depth, budget, out) catch |e| retry: {
            if (e == error.PeerNotResumed) { // rank 1 lacks this state: both Macs read the prompt from the start
                std.log.warn("speed-up mode: rank 1 could not resume at {d}; reading the prompt from the start", .{plan.from});
                if (h.cache) |*store| {
                    const prev_salt, const prev_q, const prev_f = .{ store.salt, store.image_query, store.image_frame };
                    store.salt, store.image_query, store.image_frame = .{ r.cacheSalt(), r.images, frame };
                    defer {
                        store.salt, store.image_query, store.image_frame = .{ prev_salt, prev_q, prev_f };
                    }
                    store.forget(job.key, plan.from, &.{}); // so later prompts do not ask rank 1 for it again
                }
                job.cached = 0;
                break :retry h.eng.generateFrom(r.prompt, 0, plan.marks, r.max_tokens, r.eos, depth, budget, out) catch |e2| {
                    if (!job.prefill_sent) emit(job, .{ .prefilled = 0 });
                    fin.message = @errorName(h.eng.pairError(e2));
                    return;
                };
            }
            if (!job.prefill_sent) emit(job, .{ .prefilled = 0 });
            fin.message = @errorName(h.eng.pairError(e));
            return;
        };
        if (precog.finishErr(c.precog_cap, precog_mode, res.reason == .cancelled)) |err| {
            if (!job.prefill_sent) emit(job, .{ .prefilled = 0 });
            fin.message = @errorName(err);
            return;
        }
        if (precog_mode == .none and res.reason == .cancelled and h.eng.r.tp == null) @import("flashnext_cancel.zig").keep(h.gpa, job.prefilled == null, @intCast(h.eng.m.pos), job.cached, r.prompt.len, &c, Ctx.marked);
        if (precog_mode == .none and (res.reason == .stop or res.reason == .length) and h.eng.r.tp == null) @import("flashnext_reply_keep.zig").keep(h, r, job.key, job.emitted.items, res);
        if (!job.prefill_sent) emit(job, .{ .prefilled = 0 });
        fin.reason = switch (res.reason) {
            .stop => .stop,
            .length => .length,
            .cancelled => .cancelled,
        };
        fin.stats = .{ .rounds = res.rounds, .drafted = res.drafted, .accepted = res.accepted, .min_rows = res.min_rows, .prefill_seconds = if (job.prefilled) |done| @as(f64, @floatFromInt(@as(i64, @intCast(@max(0, done - job.began))))) / 1e9 else null, .queued_seconds = @as(f64, @floatFromInt(@max(0, job.began - job.queued))) / 1e9, .prompt_cache = if (h.cache != null) plan.why.ended(job.cached) else null };
    }
};

fn ms(ns: i96) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

/// --learn's settings: the root, cap, free-disk floor and daily writes, and whether conversations go to disk too.
pub const Learn = struct { root: []const u8, cap: u64, floor: u64 = 4 << 30, daily: u64 = 32 << 30, reclaim_others: bool = false, conversations: bool = false, spill: api.prompt_cache.rows.Spill = .off, slots: ?usize = null, max_age_s: u64 = 0 };

const rows_image: api.prompt_cache.rows.Image = disk.image(Host);

/// Flash Next engine over `dump`'s kernels/packs. `cache_gib`: null = 70% of RAM, cap 16 GiB; `why`: over-cap reason.
pub fn open(gpa: Allocator, io: std.Io, dir: []const u8, dump: ?[]const u8, window: i64, speed_up: ?[]const u8, cache_gib: ?f64, over_cap: bool, learn: ?Learn, vision: ?api.VisionOpen, a: Allocator, why: *[]const u8) !*Host {
    return openConfigured(gpa, io, dir, dump, window, speed_up, cache_gib, over_cap, learn, vision, a, why, null, try tf.flashnext_replay.window_config.request(window, tf.flashnext_replay.TRAINED, fx.MARGIN, speed_up != null or platform.c.getenv("TF_FLASHNEXT_TP") != null, why));
}

pub fn openConfigured(gpa: Allocator, io: std.Io, dir: []const u8, dump: ?[]const u8, window: i64, speed_up: ?[]const u8, cache_gib: ?f64, over_cap: bool, learn: ?Learn, vision: ?api.VisionOpen, a: Allocator, why: *[]const u8, external: ?dflash.Options, settings: tf.flashnext_replay.WindowSettings) !*Host {
    var budget_settings = try images.budgetSettings(io, dir, vision, speed_up != null or std.c.getenv("TF_FLASHNEXT_TP") != null, a, why, try @import("flashnext_memory").withCache(settings, cache_gib));
    if (external != null) budget_settings.startup_extra += dflash.startup_bytes;
    const eng = try fx.Engine.loadConfigured(gpa, io, dir, dump, speed_up, budget_settings);
    errdefer eng.deinit();
    if (learn != null and eng.r.tp != null) {
        why.* = "--learn is not kept across a Flash Next pair yet: leave it out, or serve on one Mac";
        return error.LearnOnPair;
    }
    const shared_gdn_pipe = eng.r.gdn_pipe;
    try eng.keepStates(); // the unconstrained driver keeps its existing state layout
    eng.warm() catch |err| {
        std.log.err("flash next: warm-up failed: {s}", .{@errorName(err)});
        return err;
    };
    const vis: ?*images.Vision = if (vision) |o| try images.open(gpa, io, eng, dir, o, a, why) else null;
    errdefer if (vis) |v| v.deinit();
    const adapter = if (external) |o| try dflash.Adapter.load(gpa, io, eng, o) else null;
    errdefer if (adapter) |d| d.deinit();
    const h = try openWarmedWithDraft(gpa, io, dir, eng, window, cache_gib, over_cap, learn, eng.r.load_limit, vis, a, why, adapter);
    h.shared_gdn_pipe = shared_gdn_pipe;
    return h;
}

/// Takes a warmed engine and its image tower, if any, without loading or warming; the caller keeps both on error.
pub fn openWarmed(gpa: Allocator, io: std.Io, dir: []const u8, eng: *fx.Engine, window: i64, cache_gib: ?f64, over_cap: bool, learn: ?Learn, limit: ?u64, vis: ?*images.Vision, a: Allocator, why: *[]const u8) !*Host {
    return openWarmedWithDraft(gpa, io, dir, eng, window, cache_gib, over_cap, learn, limit, vis, a, why, null);
}
fn openWarmedWithDraft(gpa: Allocator, io: std.Io, dir: []const u8, eng: *fx.Engine, window: i64, cache_gib: ?f64, over_cap: bool, learn: ?Learn, limit: ?u64, vis: ?*images.Vision, a: Allocator, why: *[]const u8, external: ?*dflash.Adapter) !*Host {
    const cache_plan = try cache_setup.cacheBudget(eng, cache_gib, over_cap, limit, a, why);
    const budget = cache_plan.budget_bytes;
    eng.peer_budget = budget; // rank 1: its kept states and free buffers stay inside the same budget
    eng.snap_pool.max = budget;
    const follower: ?std.Thread = if (eng.followsPeer()) try std.Thread.spawn(.{}, follow, .{eng}) else null; // rank 1
    errdefer if (follower) |th| {
        eng.stopFollowing();
        th.join();
    };
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    const context_limit: i64 = @as(i64, @intCast(eng.r.window.capacity)) - fx.MARGIN;
    h.* = .{ .gpa = gpa, .io = io, .eng = eng, .follower = follower, .health_source = if (eng.r.tp) |t| t.healthSource(api.HealthSource) else null, .load_limit = limit orelse 0, .vis = vis, .info_ = .{ .benchmark_ranks = if (eng.r.tp != null) 2 else 1, .benchmark_group = if (eng.r.tp) |t| t.benchmark_group else null, .name = "flashnext-zig", .draft_kv = if (eng.m.has_mtp) .{ .bytes = eng.m.mtp.keys.b.length() + eng.m.mtp.vals.b.length(), .dtype = .bf16, .scope = .rank } else null, .draft_sources = if (eng.m.has_mtp) draft_sources else .{}, .prompt_cache_plan = cache_plan, .lanes = 1, .greedy_only = eng.r.tp != null, .external_splice = if (eng.r.tp == null and external == null) .supported else .unsupported, .context_window = @intCast(if (window > 0) @min(window, context_limit) else context_limit) } };
    h.shared_gdn_pipe = eng.r.gdn_pipe;
    h.fsr = eng.r.fsr;
    h.warm = .{ .queue = eng.r.queue };
    h.external = external;
    if (external) |d| {
        h.info_.draft_sources = .{ .drafter = .{ .kind = "DFlash2", .name = d.name } };
        h.info_.draft_kv = null;
    }
    h.info_.structures = eng.r.tp == null and external == null;
    if (vis) |v| h.info_.vision = images.offer(v, h, images.Prepare(Host).image, images.Prepare(Host).video);
    // macOS unwires idle GPU memory within seconds: the engine's buffers join one set the idle keepalive's ticks use
    if (std.c.getenv("FLASHNEXT_NO_RESIDENCY") == null) holdResident(h) catch |err| std.log.warn("flash next: no residency set ({s}): the first request after an idle second waits for the model's memory", .{@errorName(err)});
    errdefer dropResident(h);
    // chunk 1: a prompt call keeps at marks inside it (engine.mark_taps), so a short prompt's history mark adds no call
    if (!eng.followsPeer() and budget > 0) h.cache = pc.Store.init(gpa, .{ .ptr = h, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop, .charged = Snaps.charged, .spare = Snaps.spare, .trim = Snaps.trim, .pressure_error = error.FlashNextMemoryShortfall, .reuses = Snaps.reuses, .write = Snaps.write, .read = Snaps.read, .forget = Snaps.forget, .rows = &rows_image } }, .{ .lookahead = 1, .chunk = 1, .warm = .on }, budget);
    h.info_.prompt_cache = h.cache != null;
    // a reply's background pass keeps its end: a client that drops the reasoning resumes past the reply
    h.info_.warm_turns = h.cache != null;
    if (learn) |l| if (l.conversations) {
        if (h.cache) |*store| _ = try disk.attach(gpa, store, try disk.identity(gpa, io, dir, eng), l, h.info_.context_window);
    } else {
        h.learned = try cache_setup.learnedStates(gpa, io, dir, eng, l.root, l.cap, l.reclaim_others);
        if (h.cache) |*store| cache_setup.attachLearned(store, &h.learned);
    };
    errdefer if (h.learned) |*m| m.deinit();
    errdefer if (h.cache) |*store| if (store.disk) |r| r.deinit();
    if (eng.r.fsr) |stream| stream.trace_enabled = true;
    try h.start();
    if (eng.r.tp) |t| t.live.start(t) catch |err| std.log.warn("speed-up mode: no idle beat ({s})", .{@errorName(err)});
    return h;
}

fn follow(eng: *fx.Engine) void {
    defer if (eng.r.tp) |t| t.follower_done.store(true, .release);
    eng.follow() catch |err| {
        if (eng.r.tp) |t| t.quarantine(err);
        std.log.err("speed-up mode: following rank 0 ended: {s}", .{@errorName(err)});
    };
}

pub fn close(ctx: *anyopaque) void {
    const h: *Host = @ptrCast(@alignCast(ctx));
    h.stop();
    if (h.follower) |th| { // rank 1: its wait for rank 0's next request ends, then the thread
        h.eng.stopFollowing();
        th.join();
    }
    const rows = if (h.cache) |*store| store.disk else null;
    if (h.constrained) |c| c.deinit(); // its states go back to the engine's pool before the ordinary store's
    if (h.cache) |*store| store.deinit();
    if (rows) |r| r.deinit(); // after the store: its entries leave the write queue as they go
    if (h.learned) |*m| m.deinit();
    dropResident(h);
    if (h.external) |d| d.deinit();
    if (h.vis) |v| v.deinit(); // out of the residency set first
    h.saved.deinit(h.gpa);
    h.eng.deinit();
    if (fx.Engine.retainedBacking()) api.retained_backing.store(true, .release); // the server exits without freeing
    h.gpa.destroy(h);
}

test {
    _ = images;
    _ = @import("flashnext_host_close_test.zig");
    _ = @import("flashnext_reply_keep.zig");
    _ = @import("flashnext_host_handoff_test.zig");
    _ = @import("flashnext_host_status_test.zig");
}
