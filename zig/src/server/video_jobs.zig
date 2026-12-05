//! The bounded async video job store: ownership, queue, TTL, retained bytes and cancellation.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const versions = @import("ids.zig");
const Mailbox = @import("mailbox.zig").Mailbox;
const Server = @import("server.zig").Server;
const Config = @import("server_config.zig").Config;

/// What one server keeps: artifact bytes, finished-job TTL, retained jobs and queued work.
pub const Limits = struct {
    bytes: usize = 512 << 20,
    ttl_ns: i96 = 60 * 60 * std.time.ns_per_s,
    max_retained: usize = 32,
    queue_depth: usize = 4,
    /// Video work is long and GPU bound: one submitted clip at a time, the rest wait as queued.
    concurrent: usize = 1,
};

/// The store's clock: the real one unless a host test injects a controllable one.
pub const Clock = struct {
    ctx: ?*anyopaque = null,
    now_fn: ?*const fn (?*anyopaque, std.Io) i96 = null,

    pub fn now(c: Clock, io: std.Io) i96 {
        if (c.now_fn) |f| return f(c.ctx, io);
        return std.Io.Clock.real.now(io).toNanoseconds();
    }
};

pub const Status = enum { queued, in_progress, completed, failed, cancelled };

/// One checked request, copied into the job before the HTTP thread returns.
pub const Spec = struct {
    prompt: []const u32,
    negative: []const u32 = &.{},
    width: u16,
    height: u16,
    frames: u32,
    fps: f32,
    seed: u64,
    model: []const u8,
    first_frame: ?[]const u8 = null,
    loras: []const api.LoraPick = &.{},
};

/// A started job's snapshot, or why it could not start.
pub const Start = union(enum) { queued: json.Value, full: []const u8, closed, unavailable: []const u8 };
/// A delete's verdict: the job existed and is gone from every later read.
pub const Deleted = enum { deleted, not_found };
/// What the store holds now: retained artifact bytes, finished jobs and queued work.
pub const Stats = struct { bytes: usize, retained: usize, active: usize, running: usize };
/// What GET /content found: the artifact, a job that has none yet, or no visible job.
pub const Content = union(enum) { ok: struct { bytes: []u8, mime: []const u8 }, not_ready: Status, not_found };

/// The content type of an encoded clip, read from its container signature, never from a choice.
pub fn contentType(bytes: []const u8) []const u8 {
    if (std.mem.startsWith(u8, bytes, "YUV4MPEG2")) return "video/x-yuv4mpeg";
    if (std.mem.startsWith(u8, bytes, "OggS")) return "video/ogg";
    if (bytes.len >= 4 and std.mem.eql(u8, bytes[0..4], "\x1a\x45\xdf\xa3")) return "video/webm";
    if (bytes.len >= 12 and std.mem.eql(u8, bytes[4..8], "ftyp")) return "video/mp4";
    if (bytes.len >= 12 and std.mem.eql(u8, bytes[0..4], "RIFF") and std.mem.eql(u8, bytes[8..12], "AVI ")) return "video/x-msvideo";
    return "application/octet-stream";
}

/// One job: the caller's key digest, its copied request and the engine's artifact.
pub const Job = struct {
    srv: *Server,
    arena: std.heap.ArenaAllocator,
    owner: ?[32]u8,
    id: []const u8,
    model: []const u8,
    prompt: []const u32,
    negative: []const u32,
    first_frame: ?[]const u8,
    loras: []api.LoraPick,
    width: u16,
    height: u16,
    frames: u32,
    fps: f32,
    seed: u64,
    engine_id: api.Id,
    created_ns: i96,
    started_ns: ?i96 = null,
    completed_ns: ?i96 = null,
    expires_ns: ?i96 = null,
    status: Status = .queued,
    progress_frames: u32 = 0,
    result: api.VideoResult = .{},
    clip: std.ArrayList(u8) = .empty,
    stop: std.atomic.Value(bool) = .init(false),
    submitted: bool = false,
    ended: bool = false,
    deleted: bool = false,
    counted: bool = false,
    artifact_bytes: usize = 0,
    seq: u64 = 0,
    message: []const u8 = "",
    code: []const u8 = "",

    fn make(srv: *Server, spec: Spec, owner: ?[32]u8, now: i96) !*Job {
        const gpa = srv.gpa;
        const j = try gpa.create(Job);
        j.* = .{ .srv = srv, .arena = .init(gpa), .owner = owner, .id = "", .model = "", .prompt = &.{}, .negative = &.{}, .first_frame = null, .loras = &.{}, .width = spec.width, .height = spec.height, .frames = spec.frames, .fps = spec.fps, .seed = spec.seed, .engine_id = srv.next_id.fetchAdd(1, .monotonic), .created_ns = now };
        errdefer j.deinit();
        const a = j.arena.allocator();
        j.id = try versions.make(a, "video_", 32);
        j.model = try a.dupe(u8, spec.model);
        j.prompt = try a.dupe(u32, spec.prompt);
        j.negative = try a.dupe(u32, spec.negative);
        if (spec.first_frame) |bytes| j.first_frame = try a.dupe(u8, bytes);
        j.loras = try a.alloc(api.LoraPick, spec.loras.len);
        for (spec.loras, 0..) |pick, i| j.loras[i] = .{ .name = try a.dupe(u8, pick.name), .scale = pick.scale };
        return j;
    }

    pub fn deinit(j: *Job) void {
        const gpa = j.srv.gpa;
        j.clip.deinit(gpa);
        j.arena.deinit();
        gpa.destroy(j);
    }

    fn percent(j: *const Job) i64 {
        if (j.status == .completed) return 100;
        if (j.frames == 0) return 0;
        const done: u64 = @min(j.progress_frames, j.frames);
        return @min(99, @as(i64, @intCast(done * 100 / j.frames)));
    }

    /// The job object every read returns: status, progress, timestamps, frames and error.
    pub fn snapshot(j: *const Job, a: std.mem.Allocator) !json.Value {
        const o = try json.newObject(a);
        try o.put(a, "id", .{ .string = j.id });
        try o.put(a, "object", .{ .string = "video" });
        try o.put(a, "model", .{ .string = j.model });
        try o.put(a, "status", .{ .string = @tagName(j.status) });
        try o.put(a, "progress", try json.intValue(a, j.percent()));
        try o.put(a, "created_at", try json.intValue(a, @divFloor(j.created_ns, std.time.ns_per_s)));
        try o.put(a, "started_at", if (j.started_ns) |t| try json.intValue(a, @divFloor(t, std.time.ns_per_s)) else .null);
        try o.put(a, "completed_at", if (j.completed_ns) |t| try json.intValue(a, @divFloor(t, std.time.ns_per_s)) else .null);
        try o.put(a, "expires_at", if (j.expires_ns) |t| try json.intValue(a, @divFloor(t, std.time.ns_per_s)) else .null);
        try o.put(a, "width", try json.intValue(a, j.width));
        try o.put(a, "height", try json.intValue(a, j.height));
        try o.put(a, "frames", try json.intValue(a, j.frames));
        try o.put(a, "progress_frames", try json.intValue(a, j.progress_frames));
        try o.put(a, "fps", .{ .float = j.fps });
        try o.put(a, "seed", try json.intValue(a, j.seed));
        if (j.message.len > 0) {
            const e = try json.newObject(a);
            try e.put(a, "message", .{ .string = j.message });
            if (j.code.len > 0) try e.put(a, "code", .{ .string = j.code });
            try o.put(a, "error", .{ .object = e });
        } else try o.put(a, "error", .null);
        return .{ .object = o };
    }

    fn observer(j: *Job) api.VideoObserver {
        return .{ .ctx = j, .publish = published };
    }

    fn published(ctx: *anyopaque, progress: api.VideoProgress) bool {
        const j: *Job = @ptrCast(@alignCast(ctx));
        if (j.stop.load(.acquire)) return false;
        const m = &j.srv.video_jobs;
        m.mutex.lockUncancelable(j.srv.io);
        defer m.mutex.unlock(j.srv.io);
        if (j.stop.load(.acquire) or j.ended or j.status != .in_progress) return false;
        if (progress.total != j.frames or progress.frames > progress.total or progress.frames < j.progress_frames) return false;
        j.progress_frames = progress.frames;
        return true;
    }

    fn run(j: *Job) void {
        const m = &j.srv.video_jobs;
        const io = j.srv.io;
        var box: Mailbox = .{ .io = io, .gpa = j.srv.gpa };
        defer box.deinit();
        m.mutex.lockUncancelable(io);
        while (!j.stop.load(.acquire) and !j.deleted and !m.closed and m.running >= m.limits.concurrent)
            m.changed.waitUncancelable(io, &m.mutex);
        if (j.stop.load(.acquire) or j.deleted or m.closed) {
            j.stop.store(true, .release);
            if (j.status == .queued) j.status = .cancelled;
            m.mutex.unlock(io);
            return m.finish(j, .cancelled, "", "");
        }
        j.submitted = true;
        m.running += 1;
        j.status = .in_progress;
        j.started_ns = m.clock.now(io);
        const cap = j.srv.info.video orelse {
            m.running -= 1;
            m.changed.broadcast(io);
            m.mutex.unlock(io);
            return m.finish(j, .failed, "this engine does not serve video", "video_not_supported");
        };
        var request: api.VideoRequest = .{
            .prompt = j.prompt,
            .negative = j.negative,
            .width = j.width,
            .height = j.height,
            .frames = j.frames,
            .fps = j.fps,
            .seed = j.seed,
            .result = &j.result,
            .clip = &j.clip,
            .alloc = j.srv.gpa,
            .observer = if (cap.progress) j.observer() else null,
            .first_frame = j.first_frame,
            .loras = j.loras,
        };
        m.mutex.unlock(io);
        j.srv.engine.submitVideo(j.engine_id, &request, .{ .ctx = &box, .event = Mailbox.onEvent }) catch |e| {
            m.mutex.lockUncancelable(io);
            m.running -= 1;
            m.changed.broadcast(io);
            m.mutex.unlock(io);
            const why = submitProblem(e);
            return m.finish(j, .failed, why.message, why.code);
        };
        box.mutex.lockUncancelable(io);
        while (!box.finished) box.cond.waitUncancelable(io, &box.mutex);
        const reason = box.reason;
        const said = box.message;
        box.mutex.unlock(io);
        m.mutex.lockUncancelable(io);
        m.running -= 1;
        m.changed.broadcast(io);
        m.mutex.unlock(io);
        if (j.stop.load(.acquire) or reason == .cancelled) return m.finish(j, .cancelled, "", "");
        if (reason == .failed) return m.finish(j, .failed, if (said.len > 0) said else "the video generation failed", "video_generation_failed");
        return m.finish(j, .completed, "", "");
    }

    fn submitProblem(e: api.VideoSubmitError) struct { message: []const u8, code: []const u8 } {
        return switch (e) {
            error.Closed => .{ .message = "the scheduler is closed", .code = "scheduler_closed" },
            error.Busy => .{ .message = "the engine is busy; retry shortly", .code = "engine_busy" },
            error.InvalidRequest => .{ .message = "the engine refused this video request", .code = "video_invalid_request" },
            error.Unsupported => .{ .message = "this model does not serve video", .code = "video_not_supported" },
        };
    }
};

/// The jobs not yet deleted or expired, and the accounting every route reads under its mutex.
pub const Manager = struct {
    mutex: std.Io.Mutex = .init,
    changed: std.Io.Condition = .init,
    drained: std.Io.Condition = .init,
    jobs: std.ArrayList(*Job) = .empty,
    bytes: usize = 0,
    retained: usize = 0,
    active: usize = 0,
    running: usize = 0,
    seq: u64 = 0,
    closed: bool = false,
    limits: Limits = .{},
    clock: Clock = .{},

    pub fn setLimits(m: *Manager, config: Config) void {
        m.limits = .{
            .bytes = @intCast(config.video_store_mib * (1 << 20)),
            .ttl_ns = @as(i96, @intCast(config.video_ttl_seconds)) * std.time.ns_per_s,
            .max_retained = config.video_max_jobs,
            .queue_depth = config.video_queue_depth,
        };
    }

    fn find(m: *Manager, id: []const u8, owner: ?[32]u8) ?*Job {
        for (m.jobs.items) |j| if (!j.deleted and std.mem.eql(u8, j.id, id) and std.meta.eql(j.owner, owner)) return j;
        return null;
    }

    fn release(m: *Manager, j: *Job) void {
        if (j.counted) {
            j.counted = false;
            if (m.retained > 0) m.retained -= 1;
        }
        if (j.artifact_bytes > 0) {
            if (m.bytes >= j.artifact_bytes) m.bytes -= j.artifact_bytes else m.bytes = 0;
            j.artifact_bytes = 0;
        }
        j.clip.clearAndFree(j.srv.gpa);
    }

    /// Expired finished jobs are freed on every access; running work is never expired.
    fn sweep(m: *Manager, now: i96) void {
        var i: usize = 0;
        while (i < m.jobs.items.len) {
            const j = m.jobs.items[i];
            if (j.ended and !j.deleted and j.expires_ns != null and now >= j.expires_ns.?) {
                _ = m.jobs.orderedRemove(i);
                m.release(j);
                j.deinit();
                continue;
            }
            i += 1;
        }
    }

    /// Oldest finished jobs leave first; the job that just ended is kept until its own turn.
    fn evict(m: *Manager, keep: ?*Job) void {
        while (m.bytes > m.limits.bytes or m.retained > m.limits.max_retained) {
            var victim: ?*Job = null;
            var at: usize = 0;
            for (m.jobs.items, 0..) |j, i| {
                if (!j.ended or j.deleted or j == keep) continue;
                if (victim == null or j.seq < victim.?.seq) {
                    victim = j;
                    at = i;
                }
            }
            const j = victim orelse break;
            _ = m.jobs.orderedRemove(at);
            m.release(j);
            j.deinit();
        }
    }

    pub fn start(m: *Manager, srv: *Server, spec: Spec, owner: ?[32]u8, a: std.mem.Allocator) Start {
        m.mutex.lockUncancelable(srv.io);
        defer m.mutex.unlock(srv.io);
        m.sweep(m.clock.now(srv.io));
        if (m.closed) return .closed;
        if (m.active >= m.limits.queue_depth) return .{ .full = "too many video jobs are queued or running on this server; retry shortly" };
        const j = Job.make(srv, spec, owner, m.clock.now(srv.io)) catch return .{ .unavailable = "out of memory" };
        m.jobs.append(srv.gpa, j) catch {
            j.deinit();
            return .{ .unavailable = "out of memory" };
        };
        m.active += 1;
        const queued = j.snapshot(a) catch {
            _ = m.jobs.pop();
            m.active -= 1;
            j.deinit();
            return .{ .unavailable = "out of memory" };
        };
        const thread = std.Thread.spawn(.{ .stack_size = 8 << 20 }, Job.run, .{j}) catch {
            _ = m.jobs.pop();
            m.active -= 1;
            j.deinit();
            return .{ .unavailable = "the server could not start a thread for it" };
        };
        thread.detach();
        return .{ .queued = queued };
    }

    pub fn poll(m: *Manager, io: std.Io, a: std.mem.Allocator, id: []const u8, owner: ?[32]u8) ?json.Value {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.sweep(m.clock.now(io));
        return (m.find(id, owner) orelse return null).snapshot(a) catch null;
    }

    pub fn stats(m: *Manager, io: std.Io) Stats {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        return .{ .bytes = m.bytes, .retained = m.retained, .active = m.active, .running = m.running };
    }

    pub fn content(m: *Manager, io: std.Io, a: std.mem.Allocator, id: []const u8, owner: ?[32]u8) Content {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.sweep(m.clock.now(io));
        const j = m.find(id, owner) orelse return .not_found;
        if (j.status != .completed or j.artifact_bytes == 0) return .{ .not_ready = j.status };
        const bytes = a.dupe(u8, j.clip.items[0..@min(j.artifact_bytes, j.clip.items.len)]) catch return .{ .not_ready = j.status };
        return .{ .ok = .{ .bytes = bytes, .mime = contentType(bytes) } };
    }

    /// Cancels a queued job at once and a running one cooperatively, waiting briefly for its end.
    pub fn cancel(m: *Manager, srv: *Server, a: std.mem.Allocator, id: []const u8, owner: ?[32]u8) ?json.Value {
        const io = srv.io;
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.sweep(m.clock.now(io));
        const j = m.find(id, owner) orelse return null;
        if (!j.ended) {
            j.stop.store(true, .release);
            if (j.status == .queued) j.status = .cancelled;
            if (j.submitted) srv.engine.cancel(j.engine_id);
            var left: usize = 40; // at most 2 s of 50 ms waits
            while (left > 0) : (left -= 1) {
                const seen = m.find(id, owner) orelse break;
                if (seen.ended) break;
                m.changed.waitTimeout(io, &m.mutex, .{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }) catch {};
            }
            m.changed.broadcast(io);
        }
        const kept = m.find(id, owner) orelse return null;
        return kept.snapshot(a) catch null;
    }

    /// Removes a job from every later read; a running one stops and its thread frees it at its end.
    pub fn remove(m: *Manager, io: std.Io, id: []const u8, owner: ?[32]u8) Deleted {
        m.mutex.lockUncancelable(io);
        m.sweep(m.clock.now(io));
        const j = m.find(id, owner) orelse {
            m.mutex.unlock(io);
            return .not_found;
        };
        j.deleted = true;
        j.stop.store(true, .release);
        var free = false;
        if (j.ended) {
            for (m.jobs.items, 0..) |x, i| if (x == j) {
                _ = m.jobs.orderedRemove(i);
                break;
            };
            m.release(j);
            free = true;
        }
        m.mutex.unlock(io);
        if (free) j.deinit();
        return .deleted;
    }

    fn finish(m: *Manager, j: *Job, asked: Status, message: []const u8, code: []const u8) void {
        const io = j.srv.io;
        m.mutex.lockUncancelable(io);
        if (j.ended) {
            m.mutex.unlock(io);
            return;
        }
        const final: Status = if (j.status == .cancelled or j.stop.load(.acquire)) .cancelled else asked;
        j.status = final;
        j.completed_ns = m.clock.now(io);
        j.expires_ns = j.completed_ns.? + m.limits.ttl_ns;
        if (final == .completed) {
            const bytes = @min(j.result.bytes, j.clip.items.len);
            j.progress_frames = j.frames;
            if (bytes == 0 or j.frames == 0) {
                j.status = .failed;
                j.message = "the video engine reported an empty clip";
                j.code = "video_empty";
            } else if (bytes > m.limits.bytes) {
                j.status = .failed;
                j.message = j.arena.allocator().dupe(u8, "the clip is larger than the video store budget") catch "the clip is larger than the video store budget";
                j.code = "video_too_large";
                j.clip.clearAndFree(j.srv.gpa);
            } else {
                j.artifact_bytes = bytes;
                m.bytes += bytes;
            }
        } else {
            j.clip.clearAndFree(j.srv.gpa);
            if (final == .failed and message.len > 0) {
                j.message = j.arena.allocator().dupe(u8, message) catch message;
                j.code = j.arena.allocator().dupe(u8, code) catch code;
            }
        }
        j.ended = true;
        if (m.active > 0) m.active -= 1;
        m.changed.broadcast(io);
        m.drained.broadcast(io);
        var free = false;
        if (j.deleted) {
            for (m.jobs.items, 0..) |x, i| if (x == j) {
                _ = m.jobs.orderedRemove(i);
                break;
            };
            m.release(j);
            free = true;
        } else {
            j.counted = true;
            m.retained += 1;
            j.seq = m.seq;
            m.seq += 1;
            m.evict(j);
        }
        m.mutex.unlock(io);
        if (free) j.deinit();
    }

    pub fn shutdown(m: *Manager, srv: *Server) void {
        const io = srv.io;
        m.mutex.lockUncancelable(io);
        m.closed = true;
        for (m.jobs.items) |j| {
            j.stop.store(true, .release);
            if (j.submitted) srv.engine.cancel(j.engine_id);
        }
        m.changed.broadcast(io);
        while (m.active > 0) m.drained.waitUncancelable(io, &m.mutex);
        var jobs = m.jobs;
        m.jobs = .empty;
        m.bytes = 0;
        m.retained = 0;
        m.running = 0;
        m.mutex.unlock(io);
        for (jobs.items) |j| j.deinit();
        jobs.deinit(srv.gpa);
    }
};
