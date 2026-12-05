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
};

/// The family's state after `at` prompt tokens, computed by another machine: never kept, never the engine's own.
pub const Filled = struct { saved: pc.Saved, at: u32 };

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
fn eligible(r: *const Request) bool {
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
        if (!eligible(r)) continue;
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
    const f = job.remote orelse return;
    if (reuse.saved != null and reuse.at >= f.at) return drop(job);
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
    if (job.started and job.stream.reuse.saved == f.saved) job.stream.reuse.saved = null;
    if (job.host.handoff.remote) |source| source.drop(source.ptr, f.saved);
}

/// Prompt tokens the engine's own cache supplied: a prefix pulled just now is not one, a kept remote state is.
pub fn cachedOwn(job: *const Job) u32 {
    return if (job.stream.reuse.pulled) 0 else job.stream.cached;
}

/// The checkpoint's name both ends give a hand-off: its config and weight index, hashed; equal files, equal names.
pub fn checkpointId(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![]const u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for ([_][]const u8{ "config.json", "model.safetensors.index.json" }) |name| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch |err| {
            if (err == error.FileNotFound and name[0] == 'm') continue; // a checkpoint in one file has no index
            return err;
        };
        h.update(name);
        h.update(text);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.allocPrint(a, "checkpoint-{x}", .{d[0..8]});
}
