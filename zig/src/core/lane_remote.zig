//! #1594 step 2b: a prompt prefix another machine filled, handed to its stream in place of a kept state.
const std = @import("std");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const lanes = @import("lanes");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = @import("lane_job.zig").Job;
const Request = api.Request;

/// A family's remote prefill (fabric/prefill_source.zig behind it): opt-in, and outside the exactness contract.
pub const Source = struct {
    ptr: *anyopaque,
    /// Whether a prompt of `len` tokens, `cached` of them in the engine's own cache, gets a remote prefix.
    wants: *const fn (ptr: *anyopaque, len: u64, cached: u64) bool,
    /// Fill a prefix of `prompt` beyond `cached` into new storage, blocking; null leaves the prompt to this engine.
    fill: *const fn (ptr: *anyopaque, prompt: []const u32, cached: u64) anyerror!?Filled,
    /// Free the storage `fill` returned.
    drop: *const fn (ptr: *anyopaque, saved: pc.Saved) void,
    /// Fills under way, the last thing each one's thread touches: the family waits for 0 before it goes.
    running: *std.atomic.Value(u32),
};

/// Where the backend resumes a prompt without any copy (slot 0's standing state): its own prefix, as good as cached.
pub const ResumePeek = struct { ctx: *anyopaque, at: *const fn (ctx: *anyopaque, prompt: []const u32, spans: []const [2]u32) u32 };

/// Fields LaneHost holds for a remote fill, an exporter, and the keep/resume rules.
pub const Bind = struct {
    remote: ?Source = null, // prompt prefixes another machine fills (opt-in)
    exporter: ?@import("lane_export.zig").Exporter = null, // a handoff request's prompt state, for another machine
    resume_peek: ?ResumePeek = null, // the backend's own resume point, which a remote prefix must beat
    keep_remote: bool = false, // TF_PREFILL_KEEP: states built on a remote prefix are kept, marked remote
    shadow: ?*shadow_worker.Runtime = null,
    shadow_peer: ?*shadow_owner.PeerWatcher = null,
    peer_engine_idle: bool = false,
    peer_shadow_active: bool = false,
    peer_engine_stopped: bool = false,
    peer_shadow_detached: bool = false,
    peer_drop_waiting: usize = 0,
    peer_drop_granted: bool = false,
    peer_restore_waiting: usize = 0,
    peer_engine_park_cond: std.Io.Condition = .init,
};

/// The family's state after `at` prompt tokens, computed by another machine: never kept, never the engine's own.
pub const Filled = struct { saved: pc.Saved, at: u32, portable: bool = false };

/// serve --prefill-from URL (the GB10 server) and --mcdma-link NAME (mcdma-rpcd's connect link): both, or neither.
pub const Flags = struct {
    url: ?[]const u8 = null,
    link: ?[]const u8 = null,
    produce: ?[]const u8 = null, // --mcdma-produce NAME on a GB10: handoff requests' states exported on that link

    pub fn on(f: Flags) bool {
        return f.url != null or f.link != null;
    }
};

/// A queued job's fill on its own thread: running, landed, or left by a job that ended first (the thread drops it).
pub const Ticket = struct {
    state: std.atomic.Value(u8) = .init(running),
    filled: ?Filled = null,
    prompt: []u32, // the thread's own copy: the request may go before the fill does
    cached: u64,
    host: *LaneHost,
    source: Source,

    const running: u8 = 0;
    const landed: u8 = 1;
    const left: u8 = 2;
};

/// Whether a request may take a remote prefix: decoded text, no rows of the engine's own needed, and not a handoff.
fn eligible(h: *const LaneHost, r: *const Request) bool {
    if (h.handoff.shadow != null) {
        if (r.salted or r.cache_key.len > 0 or r.keep_s > 0 or r.audios.len > 0) return false;
        if (h.cache) |store| if (store.confidential_keep) return false;
    }
    return r.scope == 0 and !r.promptOnly() and !r.background and r.images.len == 0 and r.prompt_logprobs == null and !r.untaught and
        r.embedding == null and r.handoff == null;
}

/// Fills start for queued requests whose remote prefix beats the cache's, at most TF_PREFILL_AHEAD (engine thread).
pub fn queue(h: *LaneHost) void {
    const source = h.handoff.remote orelse return;
    var holding: usize = 0;
    for (h.queued.items) |job| holding += @intFromBool(if (job.ticket) |t| t.state.load(.acquire) == Ticket.running or t.filled != null else false);
    for (h.queued.items) |job| {
        if (holding >= ahead()) return; // the rest are weighed once one of these is admitted
        if (job.ticket != null or job.remote_looked) continue;
        job.remote_looked = true;
        const r = job.request;
        if (!eligible(h, r)) continue;
        const kept: u64 = keptAt(h, job);
        const cached = @max(kept, if (h.handoff.resume_peek) |p| p.at(p.ctx, r.prompt, h.spans(r)) else 0);
        if (!source.wants(source.ptr, r.prompt.len, cached)) continue;
        const t = h.gpa.create(Ticket) catch continue;
        t.* = .{ .prompt = h.gpa.dupe(u32, r.prompt) catch {
            h.gpa.destroy(t);
            continue;
        }, .cached = cached, .host = h, .source = source };
        _ = source.running.fetchAdd(1, .acq_rel);
        const thread = std.Thread.spawn(.{}, fill, .{t}) catch {
            _ = source.running.fetchSub(1, .acq_rel);
            free(t);
            continue;
        };
        thread.detach();
        job.ticket = t;
        holding += 1;
    }
}

fn ahead() usize {
    return @import("sys").environment.read(usize, "TF_PREFILL_AHEAD", 4) catch 4;
}

fn fill(t: *Ticket) void {
    const source = t.source;
    const h = t.host;
    const left = t.state.load(.acquire) == Ticket.left; // its job ended before this thread began: nothing to ask
    const got = if (left) null else source.fill(source.ptr, t.prompt, t.cached) catch |err| blk: {
        std.log.warn("remote prefill failed ({s}); the prompt is prefilled here", .{@errorName(err)});
        break :blk null;
    };
    t.filled = if (got) |f| if (f.at > t.cached and f.at < t.prompt.len) f else drop: { // a row stays: the first token
        source.drop(source.ptr, f.saved);
        break :drop null;
    } else null;
    if (t.state.cmpxchgStrong(Ticket.running, Ticket.landed, .acq_rel, .acquire) != null) free(t); // its job ended
    h.mutex.lockUncancelable(h.io); // the engine reads held() under this lock before it waits: no lost wake-up
    h.wake.signal(h.io);
    h.mutex.unlock(h.io);
    _ = source.running.fetchSub(1, .acq_rel);
}

fn free(t: *Ticket) void {
    if (t.filled) |f| t.source.drop(t.source.ptr, f.saved);
    t.host.gpa.free(t.prompt);
    t.host.gpa.destroy(t);
}

/// Whether queued `job` waits for its fill (admission passes it over meanwhile).
pub fn held(job: *const Job) bool {
    const t = job.ticket orelse return false;
    return t.state.load(.acquire) == Ticket.running;
}

/// Whether a landed remote prefix beats the cache's own (a peek): then the lookup, which reserves room, is skipped.
pub fn wins(h: *LaneHost, job: *const Job) bool {
    const t = job.ticket orelse return false;
    if (t.state.load(.acquire) != Ticket.landed) return false;
    const f = t.filled orelse return false;
    if (h.cache == null) return true;
    return f.at > keptAt(h, job);
}

/// Where the engine's own cache resumes `job` (0: nowhere), found under the request's salt as its lookup is.
fn keptAt(h: *LaneHost, job: *const Job) u32 {
    const store = h.cache orelse return 0;
    const previous_salt = store.salt;
    store.salt = job.request.cacheSalt();
    defer store.salt = previous_salt;
    return if (store.find(job.cacheKey(), job.request.chunks, h.spans(job.request))) |e| e.at else 0;
}

/// The stream restores a landed remote prefix unless the cache holds at least as much; an entry it beats is released.
pub fn use(h: *LaneHost, job: *Job, reuse: *lanes.stream.Reuse) void {
    defer if (reuse.remote and !reuse.pulled) ownFirst(h, job, reuse); // a kept remote state stands, pull or none
    const t = job.ticket orelse return;
    if (t.state.load(.acquire) != Ticket.landed) return;
    job.ticket = null;
    job.remote = t.filled;
    t.filled = null;
    free(t);
    var f = job.remote orelse return;
    if (reuse.saved != null and reuse.at >= f.at) return drop(job);
    if (f.portable) {
        const payload: *const shadow_portable.PortableImage = @ptrCast(@alignCast(f.saved));
        const imported: ?pc.Saved = if (h.cache) |store|
            shadow_portable.importImage(h.gpa, store.family, payload) catch null
        else
            null;
        if (job.host.handoff.remote) |source| source.drop(source.ptr, f.saved);
        const own_saved = imported orelse {
            job.remote = null;
            return;
        };
        f = .{ .saved = own_saved, .at = f.at, .portable = false };
        job.remote = f;
        job.remote_local_drop = true;
    }
    if (job.entry) |e| if (h.cache) |store| store.release(e);
    job.entry = null;
    // TF_PREFILL_KEEP: the cache's marks past the prefix keep remote states; else no marks and no hook, nothing kept
    const marks = if (h.handoff.keep_remote) past(reuse.marks, f.at) else &.{};
    giveBack(h, job, reuse.marks[0 .. reuse.marks.len - marks.len], marks.len);
    reuse.* = .{ .saved = f.saved, .at = f.at, .remote = true, .pulled = true, .marks = marks, .hook = if (h.handoff.keep_remote) .{ .ptr = job, .at = Job.kept } else null };
}

/// The promise the lookup made for marks the pass no longer keeps goes back, so another admitted pass can use it.
fn giveBack(h: *LaneHost, job: *Job, dropped: []const u32, left: usize) void {
    if (dropped.len == 0) return;
    if (left == 0) { // nothing left to keep, as when the pass's last mark is kept
        job.cache_promise = .{};
        return;
    }
    const store = h.cache orelse return;
    const room = @import("prompt_cache_reserve.zig").roomFor(store, job.cacheKey(), dropped, h.spans(job.request));
    job.cache_promise.bytes -|= room.bytes;
    job.cache_promise.slots -|= room.slots;
}

/// A kept remote state slot 0's state reaches is let go; if a stream takes slot 0 first, the pass starts at 0.
fn ownFirst(h: *LaneHost, job: *Job, reuse: *lanes.stream.Reuse) void {
    const p = h.handoff.resume_peek orelse return;
    if (p.at(p.ctx, job.request.prompt, h.spans(job.request)) < reuse.at) return;
    if (job.entry) |e| if (h.cache) |store| store.release(e);
    job.entry = null;
    reuse.saved = null;
    reuse.at = 0;
    reuse.remote = false; // marks and hook stay; a pass resuming slot 0 takes its rows' origin (qwen27_resume.inherit)
}

/// The marks after `at`, ascending as the store plans them.
fn past(marks: []const u32, at: u32) []const u32 {
    var i: usize = 0;
    while (i < marks.len and marks[i] <= at) i += 1;
    return marks[i..];
}

/// The prefix is restored (or never will be): its storage goes, and a fill still running is left to its thread.
pub fn drop(job: *Job) void {
    job.remote_looked = false; // a requeued job is weighed again
    if (job.ticket) |t| {
        job.ticket = null;
        if (t.state.cmpxchgStrong(Ticket.running, Ticket.left, .acq_rel, .acquire) != null) free(t); // it had landed
    }
    const f = job.remote orelse return;
    job.remote = null;
    const local_drop = job.remote_local_drop;
    job.remote_local_drop = false;
    if (job.started and job.stream.reuse.saved == f.saved) job.stream.reuse.saved = null;
    if (local_drop) {
        if (job.host.cache) |store| store.family.vtable.drop(store.family.ptr, f.saved);
    } else if (job.host.handoff.remote) |source| {
        source.drop(source.ptr, f.saved);
    }
}

/// Prompt tokens the engine's own cache supplied: a prefix pulled just now is not one, a kept remote state is.
pub fn cachedOwn(job: *const Job) u32 {
    return if (job.stream.reuse.pulled) 0 else job.stream.cached;
}

pub const shadow = @import("peer_shadow_prefill.zig");
pub const shadow_portable = @import("peer_shadow_portable.zig");
pub const shadow_worker = @import("peer_shadow_worker.zig");
pub const shadow_transport = @import("peer_shadow_transport.zig");
pub const shadow_owner = @import("peer_shadow_owner.zig");

/// Bridges a Peer Shadow-Prefill Registry onto LaneHost's remote Source contract for Turn-2 resume.
pub fn shadowSource(reg: *shadow.Registry) Source {
    const Callbacks = struct {
        fn wants(ptr: *anyopaque, len: u64, cached: u64) bool {
            const r: *shadow.Registry = @ptrCast(@alignCast(ptr));
            return r.hasReadyPrefix(len, cached);
        }
        fn fill(ptr: *anyopaque, prompt: []const u32, cached: u64) anyerror!?Filled {
            const r: *shadow.Registry = @ptrCast(@alignCast(ptr));
            const claimed = r.claim(prompt, cached) orelse return null;
            return .{ .saved = claimed.saved, .at = claimed.at, .portable = claimed.portable };
        }
        fn drop(ptr: *anyopaque, saved: pc.Saved) void {
            const r: *shadow.Registry = @ptrCast(@alignCast(ptr));
            r.dropSaved(saved);
        }
    };
    return .{
        .ptr = reg,
        .wants = Callbacks.wants,
        .fill = Callbacks.fill,
        .drop = Callbacks.drop,
        .running = &reg.running,
    };
}

/// Extracts a stream's closing think-tag rule for the live peer shadow-prefill runtime.
pub fn shadowRule(s: *const lanes.Stream) shadow.ThinkRule {
    const has_delim = s.think_end >= 0 or s.think_close.len > 0;
    return .{ .think_end = s.think_end, .think_close = s.think_close, .think_open = s.think_open or has_delim };
}

/// Returns the stream's pre-think prompt history slice bounded by history_len.
pub fn shadowHistory(s: *const lanes.Stream) []const u32 {
    const p = s.prompt();
    return p[0..@min(p.len, s.history_len)];
}

/// Bridges a live Runtime onto LaneHost's remote Source, synchronizing pending EOS publish on ticket threads.
pub fn runtimeSource(rt: *shadow_worker.Runtime) Source {
    const Callbacks = struct {
        fn wants(ptr: *anyopaque, len: u64, cached: u64) bool {
            const r: *shadow_worker.Runtime = @ptrCast(@alignCast(ptr));
            if (r.peer_closed.load(.acquire)) return false;
            return r.registry.hasReadyPrefix(len, cached) or r.hasPendingEos();
        }
        fn fill(ptr: *anyopaque, prompt: []const u32, cached: u64) anyerror!?Filled {
            const r: *shadow_worker.Runtime = @ptrCast(@alignCast(ptr));
            if (r.registry.claim(prompt, cached)) |claimed| return .{ .saved = claimed.saved, .at = claimed.at, .portable = claimed.portable };
            r.waitPendingEos();
            const claimed = r.registry.claim(prompt, cached) orelse return null;
            return .{ .saved = claimed.saved, .at = claimed.at, .portable = claimed.portable };
        }
        fn drop(ptr: *anyopaque, saved: pc.Saved) void {
            const r: *shadow_worker.Runtime = @ptrCast(@alignCast(ptr));
            r.registry.dropSaved(saved);
        }
    };
    return .{
        .ptr = rt,
        .wants = Callbacks.wants,
        .fill = Callbacks.fill,
        .drop = Callbacks.drop,
        .running = &rt.registry.running,
    };
}

/// Attaches a live shadow-prefill Runtime and its Turn-2 remote Source onto LaneHost.handoff.
pub fn attachShadow(bind: *Bind, rt: *shadow_worker.Runtime) void {
    bind.shadow = rt;
    bind.remote = runtimeSource(rt);
}

/// Detaches a shadow-prefill Runtime from LaneHost.handoff.
pub fn detachShadow(bind: *Bind) void {
    bind.shadow = null;
    bind.remote = null;
}

/// Starts async shadow tracking for an admitted foreground stream; null when no peer runtime is attached.
pub fn beginShadow(h: *LaneHost, s: *const lanes.Stream) ?*shadow_worker.Turn {
    const rt = h.handoff.shadow orelse return null;
    return rt.beginTurn(shadowHistory(s), shadowRule(s));
}

/// Marks a paired peer engine thread safely parked at idle after all idle GPU maintenance has finished.
pub fn markPeerIdleLocked(h: *LaneHost) void {
    if (h.handoff.shadow_peer == null or h.handoff.peer_shadow_detached) return;
    if (h.closing.load(.acquire) or h.cancels.items.len != 0 or h.queued.items.len != 0 or
        h.admitted.items.len != 0 or h.filling.items.len != 0 or h.core.activeCount() != 0) return;
    if (h.scores.asks.items.len != 0 or h.mem_ops.asks.items.len != 0 or
        h.lesson_open or h.lessons.items.len != 0 or h.handoff.peer_restore_waiting != 0) return;
    if (h.cache) |store| if (store.confidential_keep) return;
    h.handoff.peer_engine_idle = true;
    h.handoff.peer_engine_park_cond.broadcast(h.io);
}

/// Reclaims exclusive GPU ownership from any active peer shadow op before WeightRelease.restore runs.
pub fn beginPeerRestoreLocked(h: *LaneHost) bool {
    const pw = h.handoff.shadow_peer orelse return true;
    h.handoff.peer_restore_waiting += 1;
    const avail = !h.closing.load(.acquire) and !h.stale.load(.acquire);
    pw.syncFromHost(avail, @intCast(h.admitted.items.len), @intCast(h.queued.items.len + h.handoff.peer_restore_waiting));
    h.handoff.peer_engine_idle = false;
    h.handoff.peer_engine_park_cond.broadcast(h.io);
    while (h.handoff.peer_shadow_active) {
        h.handoff.peer_engine_park_cond.waitUncancelable(h.io, &h.mutex);
    }
    h.handoff.peer_engine_idle = false;
    const unhealthy = h.stall.unhealthy.load(.acquire) or (if (h.health) |src| !src.read(src.ctx) else false);
    if (h.closing.load(.acquire) or h.stale.load(.acquire) or unhealthy) {
        endPeerRestoreLocked(h);
        return false;
    }
    return true;
}

/// Releases the restore exclusion barrier held across WeightRelease.restore while holding h.mutex.
pub fn endPeerRestoreLocked(h: *LaneHost) void {
    h.handoff.peer_restore_waiting -= 1;
    if (h.handoff.peer_restore_waiting == 0) {
        h.handoff.peer_engine_park_cond.broadcast(h.io);
    }
}

/// Notifies peer stop and drains background shadow turns and remote ticket threads during LaneHost.stop().
pub fn drainShadow(h: *LaneHost) void {
    h.mutex.lockUncancelable(h.io);
    const pw = h.handoff.shadow_peer;
    h.handoff.peer_engine_idle = false;
    h.handoff.peer_engine_stopped = true;
    h.handoff.peer_engine_park_cond.broadcast(h.io);
    h.mutex.unlock(h.io);
    if (pw) |w| w.syncFromHost(false, 0, 0);
    if (h.handoff.shadow) |rt| rt.drain();
}
