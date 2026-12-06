//! One video job: copied inputs, engine request, artifact and the worker-side lifecycle.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const ids = @import("ids.zig");
const Mailbox = @import("mailbox.zig").Mailbox;
const gate = @import("request_gate.zig");
const budget_mod = @import("video_budget.zig");
const types = @import("video_jobs_types.zig");
const Server = @import("server.zig").Server;

pub const Job = struct {
    srv: *Server,
    meta: std.heap.ArenaAllocator,
    inputs: ?std.heap.ArenaAllocator,
    held: ?gate.Held = null,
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
    created_wall: i96,
    started_wall: ?i96 = null,
    completed_wall: ?i96 = null,
    expires_mono: ?i96 = null,
    status: types.Status = .queued,
    progress_frames: u32 = 0,
    result: api.VideoResult = .{},
    clip: std.ArrayList(u8) = .empty,
    artifact: ?*types.Artifact = null,
    artifact_bytes: usize = 0,
    stop: std.atomic.Value(bool) = .init(false),
    submitted: bool = false,
    registered: bool = false,
    worker_active: bool = false,
    no_more_cancel: bool = false,
    cancel_in_flight: usize = 0,
    listed: bool = false,
    ended: bool = false,
    deleted: bool = false,
    counted: bool = false,
    recency: u64 = 0,
    message: []const u8 = "",
    code: []const u8 = "",

    pub fn make(srv: *Server, spec: types.Spec, owner: ?[32]u8, now: i96) !*Job {
        const gpa = srv.gpa;
        const j = try gpa.create(Job);
        j.* = .{ .srv = srv, .meta = .init(gpa), .inputs = .init(gpa), .owner = owner, .id = "", .model = "", .prompt = &.{}, .negative = &.{}, .first_frame = null, .loras = &.{}, .width = spec.width, .height = spec.height, .frames = spec.frames, .fps = spec.fps, .seed = spec.seed, .engine_id = srv.next_id.fetchAdd(1, .monotonic), .created_wall = now };
        errdefer j.deinit();
        const meta = j.meta.allocator();
        const in = j.inputs.?.allocator();
        j.id = try ids.make(meta, types.id_prefix, 32);
        j.model = try meta.dupe(u8, spec.model);
        j.prompt = try in.dupe(u32, spec.prompt);
        j.negative = try in.dupe(u32, spec.negative);
        if (spec.first_frame) |bytes| j.first_frame = try in.dupe(u8, bytes);
        j.loras = try in.alloc(api.LoraPick, spec.loras.len);
        for (spec.loras, 0..) |pick, i| j.loras[i] = .{ .name = try in.dupe(u8, pick.name), .scale = pick.scale };
        return j;
    }

    pub fn deinit(j: *Job) void {
        const gpa = j.srv.gpa;
        if (j.artifact) |a| _ = a.unpin();
        j.clip.deinit(gpa);
        if (j.inputs) |*a| a.deinit();
        j.meta.deinit();
        gpa.destroy(j);
    }

    pub fn freeInputs(j: *Job) void {
        if (j.inputs) |*a| a.deinit();
        j.inputs = null;
        j.prompt = &.{};
        j.negative = &.{};
        j.first_frame = null;
        j.loras = &.{};
    }

    pub fn releaseHeld(j: *Job) void {
        if (j.held) |*held| held.release();
        j.held = null;
    }

    fn percent(j: *const Job) i64 {
        if (j.status == .completed) return 100;
        if (j.frames == 0) return 0;
        const done: u64 = @min(j.progress_frames, j.frames);
        return @min(99, @as(i64, @intCast(done * 100 / j.frames)));
    }

    /// The job object every read returns: all strings are copied into the caller's arena.
    pub fn snapshot(j: *const Job, a: std.mem.Allocator) !json.Value {
        const o = try json.newObject(a);
        try o.put(a, "id", .{ .string = try a.dupe(u8, j.id) });
        try o.put(a, "object", .{ .string = "video" });
        try o.put(a, "model", .{ .string = try a.dupe(u8, j.model) });
        try o.put(a, "status", .{ .string = @tagName(j.status) });
        try o.put(a, "progress", try json.intValue(a, j.percent()));
        try o.put(a, "created_at", try json.intValue(a, @divFloor(j.created_wall, std.time.ns_per_s)));
        try o.put(a, "started_at", if (j.started_wall) |t| try json.intValue(a, @divFloor(t, std.time.ns_per_s)) else .null);
        try o.put(a, "completed_at", if (j.completed_wall) |t| try json.intValue(a, @divFloor(t, std.time.ns_per_s)) else .null);
        try o.put(a, "expires_at", if (j.completed_wall) |t| try json.intValue(a, @divFloor(t + j.srv.video_jobs.limits.ttl_ns, std.time.ns_per_s)) else .null);
        try o.put(a, "width", try json.intValue(a, j.width));
        try o.put(a, "height", try json.intValue(a, j.height));
        try o.put(a, "frames", try json.intValue(a, j.frames));
        try o.put(a, "progress_frames", try json.intValue(a, j.progress_frames));
        try o.put(a, "fps", .{ .float = j.fps });
        try o.put(a, "seed", try json.intValue(a, j.seed));
        if (j.message.len > 0) {
            const e = try json.newObject(a);
            try e.put(a, "message", .{ .string = try a.dupe(u8, j.message) });
            if (j.code.len > 0) try e.put(a, "code", .{ .string = try a.dupe(u8, j.code) });
            try o.put(a, "error", .{ .object = e });
        } else try o.put(a, "error", .null);
        return .{ .object = o };
    }

    fn observer(j: *Job) api.VideoObserver {
        return .{ .ctx = j, .publish = published };
    }

    fn cancelObserver(j: *Job) api.VideoObserver {
        return .{ .ctx = j, .publish = cancelOnly, .cancel_only = true };
    }

    fn cancelOnly(ctx: *anyopaque, _: api.VideoProgress) bool {
        const j: *Job = @ptrCast(@alignCast(ctx));
        if (j.stop.load(.acquire)) return false;
        const m = &j.srv.video_jobs;
        m.mutex.lockUncancelable(j.srv.io);
        defer m.mutex.unlock(j.srv.io);
        return !j.ended and !j.stop.load(.acquire);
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

    pub fn run(j: *Job) void {
        const m = &j.srv.video_jobs;
        const io = j.srv.io;
        var box: Mailbox = .{ .io = io, .gpa = j.srv.gpa };
        defer box.deinit();
        var budget: budget_mod.Budget = .{ .child = j.srv.gpa, .limit = m.limits.bytes };
        m.mutex.lockUncancelable(io);
        if (j.ended or j.deleted or j.stop.load(.acquire) or m.closed) {
            j.stop.store(true, .release);
            if (j.status == .queued) j.status = .cancelled;
            m.running = false;
            m.mutex.unlock(io);
            j.srv.video_jobs.settleCancel(j);
            j.releaseHeld();
            return m.finish(j, .cancelled, "", "", true);
        }
        const cap = j.srv.info.video orelse {
            m.running = false;
            m.mutex.unlock(io);
            j.srv.video_jobs.settleCancel(j);
            j.releaseHeld();
            return m.finish(j, .failed, "this engine does not serve video", "video_not_supported", true);
        };
        j.submitted = true;
        j.status = .in_progress;
        j.started_wall = m.clock.wall(io);
        m.running = true;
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
            .alloc = budget.allocator(),
            .observer = if (cap.progress) j.observer() else j.cancelObserver(),
            .first_frame = j.first_frame,
            .loras = j.loras,
        };
        m.mutex.unlock(io);
        j.srv.engine.submitVideo(j.engine_id, &request, .{ .ctx = &box, .event = Mailbox.onEvent }) catch |e| {
            m.mutex.lockUncancelable(io);
            m.running = false;
            m.mutex.unlock(io);
            const why = submitProblem(e);
            j.srv.video_jobs.settleCancel(j);
            j.releaseHeld();
            return m.finish(j, .failed, why.message, why.code, true);
        };
        m.mutex.lockUncancelable(io);
        j.registered = true;
        const stopping = j.stop.load(.acquire) and !j.no_more_cancel;
        m.mutex.unlock(io);
        if (stopping and !finished(&box, io)) j.srv.engine.cancel(j.engine_id); // submit registered after the first cancel
        box.mutex.lockUncancelable(io);
        while (!box.finished) box.cond.waitUncancelable(io, &box.mutex);
        const reason = box.reason;
        const said = box.message;
        box.mutex.unlock(io);
        m.mutex.lockUncancelable(io);
        m.running = false;
        m.mutex.unlock(io);
        j.srv.video_jobs.settleCancel(j);
        j.releaseHeld();
        if (j.stop.load(.acquire) or reason == .cancelled) return m.finish(j, .cancelled, "", "", true);
        if (reason == .failed) return m.finish(j, .failed, if (said.len > 0) said else "the video generation failed", "video_generation_failed", !budget.exceeded);
        return m.finish(j, .completed, "", "", !budget.exceeded);
    }

    fn finished(box: *Mailbox, io: std.Io) bool {
        box.mutex.lockUncancelable(io);
        defer box.mutex.unlock(io);
        return box.finished;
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
