//! The bounded async video job store: one worker, caller ownership, TTL, LRU and cancellation.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const gate = @import("request_gate.zig");
const types = @import("video_jobs_types.zig");
const Server = @import("server.zig").Server;
const Config = @import("server_config.zig").Config;

pub const Limits = types.Limits;
pub const Clock = types.Clock;
pub const Status = types.Status;
pub const Spec = types.Spec;
pub const Start = types.Start;
pub const Deleted = types.Deleted;
pub const Stats = types.Stats;
pub const Content = types.Content;
pub const validId = types.validId;
pub const contentType = types.contentType;

/// Validate the CLI's store settings before `Server.init` consumes a key or allocates the server.
pub fn validateLimits(config: Config) error{InvalidLimits}!void {
    _ = try limitsFor(config);
}

fn limitsFor(config: Config) error{InvalidLimits}!Limits {
    if (config.video_store_mib == 0 or config.video_ttl_seconds == 0 or config.video_max_jobs == 0 or config.video_queue_depth == 0)
        return error.InvalidLimits;
    const bytes = std.math.mul(u64, config.video_store_mib, 1 << 20) catch return error.InvalidLimits;
    const exact = std.math.cast(usize, bytes) orelse return error.InvalidLimits;
    return .{
        .bytes = exact,
        .ttl_ns = @as(i96, @intCast(config.video_ttl_seconds)) * std.time.ns_per_s,
        .max_retained = config.video_max_jobs,
        .queue_depth = config.video_queue_depth,
    };
}

const job_mod = @import("video_job.zig");

pub const Job = job_mod.Job;

const CancelPin = struct { engine: api.Engine, id: api.Id, job: *Job };

/// The jobs not yet deleted, the one worker, and the accounting every route reads under its mutex.
pub const Manager = struct {
    mutex: std.Io.Mutex = .init,
    changed: std.Io.Condition = .init,
    jobs: std.ArrayList(*Job) = .empty,
    bytes: usize = 0,
    retained: usize = 0,
    active: usize = 0,
    running: bool = false,
    tick: u64 = 0,
    closed: bool = false,
    limits: Limits = .{},
    clock: Clock = .{},
    worker: ?std.Thread = null,

    pub fn setLimits(m: *Manager, config: Config) error{InvalidLimits}!void {
        m.limits = try limitsFor(config);
    }

    fn ownerEql(a: ?[32]u8, b: ?[32]u8) bool {
        if (a) |x| return if (b) |y| std.crypto.timing_safe.eql([32]u8, x, y) else false;
        return b == null;
    }

    fn find(m: *Manager, id: []const u8, owner: ?[32]u8) ?*Job {
        if (!types.validId(id)) return null;
        var found: ?*Job = null;
        for (m.jobs.items) |j| {
            const same_id = std.mem.eql(u8, j.id, id);
            const same_owner = ownerEql(j.owner, owner);
            if (!j.deleted and same_id and same_owner) found = j;
        }
        return found;
    }

    /// An artifact's bytes stay charged until its final pin drops, even after its job is gone.
    fn uncharge(m: *Manager, a: *types.Artifact) void {
        const freed = a.unpin();
        std.debug.assert(m.bytes >= freed);
        m.bytes -= freed;
    }

    fn release(m: *Manager, j: *Job) void {
        if (j.artifact) |a| {
            m.uncharge(a);
            j.artifact = null;
        }
        if (j.counted) {
            std.debug.assert(m.retained > 0);
            m.retained -= 1;
            j.counted = false;
        }
        j.artifact_bytes = 0;
        j.clip.clearAndFree(j.srv.gpa);
    }

    /// The last unpin of a download frees its bytes; the job may already be gone from the list.
    pub fn unpin(m: *Manager, srv: *Server, a: *types.Artifact) void {
        m.mutex.lockUncancelable(srv.io);
        m.uncharge(a);
        m.mutex.unlock(srv.io);
    }

    /// The worker waits out external engine.cancel calls before it drops the engine lease.
    pub fn settleCancel(m: *Manager, j: *Job) void {
        const io = j.srv.io;
        m.mutex.lockUncancelable(io);
        j.no_more_cancel = true;
        while (j.cancel_in_flight > 0) m.changed.waitUncancelable(io, &m.mutex);
        m.mutex.unlock(io);
    }

    fn pinCancel(m: *Manager, j: *Job) ?CancelPin {
        _ = m;
        if (j.ended or j.no_more_cancel or !j.submitted) return null;
        j.cancel_in_flight += 1;
        return .{ .engine = j.srv.engine, .id = j.engine_id, .job = j };
    }

    fn unpinCancel(m: *Manager, pin: CancelPin) void {
        const io = pin.job.srv.io;
        m.mutex.lockUncancelable(io);
        std.debug.assert(pin.job.cancel_in_flight > 0);
        pin.job.cancel_in_flight -= 1;
        m.changed.broadcast(io);
        m.mutex.unlock(io);
    }

    fn sweepAt(m: *Manager, now: i96) void {
        var i: usize = 0;
        while (i < m.jobs.items.len) {
            const j = m.jobs.items[i];
            if (j.ended and !j.deleted and !j.worker_active and j.expires_mono != null and now >= j.expires_mono.?) {
                _ = m.jobs.orderedRemove(i);
                m.release(j);
                j.deinit();
                continue;
            }
            i += 1;
        }
    }

    fn evict(m: *Manager, keep: ?*Job) void {
        while (m.bytes > m.limits.bytes or m.retained > m.limits.max_retained) {
            var victim: ?*Job = null;
            var at: usize = 0;
            for (m.jobs.items, 0..) |j, i| {
                if (!j.ended or j.deleted or j.worker_active or j == keep) continue;
                if (victim == null or j.recency < victim.?.recency) {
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

    /// Room for `want` more bytes: evict unpinned retained clips, least recent first; false if pins leave too little.
    fn reserve(m: *Manager, want: usize) bool {
        while (m.bytes + want > m.limits.bytes) {
            var victim: ?*Job = null;
            var at: usize = 0;
            for (m.jobs.items, 0..) |j, i| {
                if (!j.ended or j.deleted or j.worker_active) continue;
                const a = j.artifact orelse continue;
                if (a.pins != 1) continue;
                if (victim == null or j.recency < victim.?.recency) {
                    victim = j;
                    at = i;
                }
            }
            const j = victim orelse return false;
            _ = m.jobs.orderedRemove(at);
            m.release(j);
            j.deinit();
        }
        return true;
    }

    fn queued(m: *Manager) ?*Job {
        for (m.jobs.items) |j| if (!j.ended and !j.deleted and !j.worker_active and !j.submitted) return j;
        return null;
    }

    fn workerMain(srv: *Server) void {
        const m = &srv.video_jobs;
        const io = srv.io;
        while (true) {
            m.mutex.lockUncancelable(io);
            m.sweepAt(m.clock.mono(io));
            if (m.closed) {
                m.mutex.unlock(io);
                return;
            }
            if (m.queued()) |j| {
                j.worker_active = true;
                j.status = .in_progress;
                m.mutex.unlock(io);
                j.run();
                m.mutex.lockUncancelable(io);
                j.worker_active = false;
                if (j.deleted) m.detach(j) else m.evict(j);
                const free = j.deleted;
                m.mutex.unlock(io);
                if (free) j.deinit();
                continue;
            }
            const timeout = m.idleTimeout(io);
            m.changed.waitTimeout(io, &m.mutex, timeout) catch {};
            m.mutex.unlock(io);
        }
    }

    fn idleTimeout(m: *Manager, io: std.Io) std.Io.Timeout {
        const now = m.clock.mono(io);
        var left: i96 = 50 * std.time.ns_per_ms;
        for (m.jobs.items) |j| {
            if (!j.ended or j.deleted or j.expires_mono == null) continue;
            const d = j.expires_mono.? - now;
            if (d < left) left = d;
        }
        if (left < 0) left = 0;
        return .{ .duration = .{ .raw = .fromNanoseconds(left), .clock = .awake } };
    }

    pub fn start(m: *Manager, srv: *Server, spec: Spec, owner: ?[32]u8, held: ?*gate.Held, a: std.mem.Allocator) Start {
        const io = srv.io;
        m.mutex.lockUncancelable(io);
        m.sweepAt(m.clock.mono(io));
        if (m.closed) {
            m.mutex.unlock(io);
            return .closed;
        }
        if (m.active >= m.limits.queue_depth) {
            m.mutex.unlock(io);
            return .{ .full = "too many video jobs are queued or running on this server; retry shortly" };
        }
        const j = Job.make(srv, spec, owner, m.clock.wall(io)) catch {
            m.mutex.unlock(io);
            return .{ .unavailable = "out of memory" };
        };
        if (held) |h| j.held = h.take();
        m.jobs.append(srv.gpa, j) catch {
            j.releaseHeld();
            j.deinit();
            m.mutex.unlock(io);
            return .{ .unavailable = "out of memory" };
        };
        m.active += 1;
        j.listed = true;
        const snap = j.snapshot(a) catch {
            _ = m.jobs.pop();
            m.active -= 1;
            j.releaseHeld();
            j.deinit();
            m.mutex.unlock(io);
            return .{ .unavailable = "out of memory" };
        };
        if (m.worker == null) m.worker = std.Thread.spawn(.{ .stack_size = 8 << 20 }, workerMain, .{srv}) catch {
            _ = m.jobs.pop();
            m.active -= 1;
            j.releaseHeld();
            j.deinit();
            m.mutex.unlock(io);
            return .{ .unavailable = "the server could not start the video worker" };
        };
        m.changed.broadcast(io);
        m.mutex.unlock(io);
        return .{ .queued = snap };
    }

    pub fn poll(m: *Manager, io: std.Io, a: std.mem.Allocator, id: []const u8, owner: ?[32]u8) ?json.Value {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.sweepAt(m.clock.mono(io));
        const j = m.find(id, owner) orelse return null;
        j.recency = m.nextTick();
        return j.snapshot(a) catch null;
    }

    pub fn stats(m: *Manager, io: std.Io) Stats {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        return .{ .bytes = m.bytes, .retained = m.retained, .active = m.active, .running = @intFromBool(m.running) };
    }

    pub fn content(m: *Manager, io: std.Io, a: std.mem.Allocator, id: []const u8, owner: ?[32]u8) Content {
        _ = a;
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.sweepAt(m.clock.mono(io));
        const j = m.find(id, owner) orelse return .not_found;
        j.recency = m.nextTick();
        const artifact = j.artifact orelse return .{ .not_ready = j.status };
        if (j.status != .completed or artifact.bytes.len == 0) return .{ .not_ready = j.status };
        artifact.pin();
        return .{ .ok = .{ .artifact = artifact, .mime = types.contentType(artifact.bytes) } };
    }

    /// Cancels a queued job at once and a running one cooperatively, with one absolute deadline.
    pub fn cancel(m: *Manager, srv: *Server, a: std.mem.Allocator, id: []const u8, owner: ?[32]u8) ?json.Value {
        const io = srv.io;
        const deadline = std.Io.Clock.awake.now(io).toNanoseconds() + 2 * std.time.ns_per_s;
        m.mutex.lockUncancelable(io);
        m.sweepAt(m.clock.mono(io));
        var j = m.find(id, owner) orelse {
            m.mutex.unlock(io);
            return null;
        };
        if (!j.ended and !j.worker_active and !j.submitted) {
            m.finalizeQueued(j, .cancelled);
            m.changed.broadcast(io);
            const snap = j.snapshot(a) catch null;
            const held = j.held;
            j.held = null;
            m.mutex.unlock(io);
            if (held) |h| {
                var taken = h;
                taken.release();
            }
            return snap;
        }
        var pin: ?CancelPin = null;
        if (!j.ended) {
            j.stop.store(true, .release);
            pin = m.pinCancel(j);
        }
        m.changed.broadcast(io);
        m.mutex.unlock(io);
        if (pin) |p| {
            p.engine.cancel(p.id);
            m.unpinCancel(p);
        }
        m.mutex.lockUncancelable(io);
        while (true) {
            j = m.find(id, owner) orelse break;
            if (j.ended) break;
            const now = std.Io.Clock.awake.now(io).toNanoseconds();
            if (now >= deadline) break;
            m.changed.waitTimeout(io, &m.mutex, .{ .duration = .{ .raw = .fromNanoseconds(deadline - now), .clock = .awake } }) catch {};
        }
        const snap = if (m.find(id, owner)) |kept| kept.snapshot(a) catch null else null;
        m.mutex.unlock(io);
        return snap;
    }

    /// Removes a job from every later read; a running one stops and its worker frees it at its end.
    pub fn remove(m: *Manager, srv: *Server, id: []const u8, owner: ?[32]u8) Deleted {
        const io = srv.io;
        m.mutex.lockUncancelable(io);
        m.sweepAt(m.clock.mono(io));
        const j = m.find(id, owner) orelse {
            m.mutex.unlock(io);
            return .not_found;
        };
        j.deleted = true;
        j.stop.store(true, .release);
        var pin: ?CancelPin = null;
        var held: ?gate.Held = null;
        var free = false;
        if (!j.ended and !j.worker_active and !j.submitted) {
            m.finalizeQueued(j, .cancelled);
            held = j.held;
            j.held = null;
            m.detach(j);
            free = true;
        } else if (j.ended) {
            m.detach(j); // its bytes are uncharged before the 204; a worker still returning from run frees it
            free = !j.worker_active;
        } else {
            pin = m.pinCancel(j);
        }
        m.changed.broadcast(io);
        m.mutex.unlock(io);
        if (pin) |p| {
            p.engine.cancel(p.id);
            m.unpinCancel(p);
        }
        if (held) |h| {
            var taken = h;
            taken.release();
        }
        if (free) j.deinit();
        return .deleted;
    }

    /// Closes admission and joins the worker; jobs stay readable until `shutdown` frees them.
    pub fn stop(m: *Manager, srv: *Server) void {
        const io = srv.io;
        m.mutex.lockUncancelable(io);
        m.closed = true;
        var pin: ?CancelPin = null;
        while (true) {
            var held: ?gate.Held = null;
            var found = false;
            for (m.jobs.items) |j| {
                if (j.ended or j.worker_active or j.submitted) continue;
                j.stop.store(true, .release);
                j.status = .cancelled;
                j.ended = true;
                j.completed_wall = m.clock.wall(io);
                j.expires_mono = m.clock.mono(io) + m.limits.ttl_ns;
                j.freeInputs();
                j.clip.clearAndFree(srv.gpa);
                if (m.active > 0) m.active -= 1;
                held = j.held;
                j.held = null;
                found = true;
                break;
            }
            if (!found) break;
            m.changed.broadcast(io);
            m.mutex.unlock(io);
            if (held) |h| {
                var taken = h;
                taken.release();
            }
            m.mutex.lockUncancelable(io);
        }
        for (m.jobs.items) |j| {
            if (j.ended or !j.worker_active) continue;
            j.stop.store(true, .release);
            pin = m.pinCancel(j);
            break;
        }
        m.changed.broadcast(io);
        m.mutex.unlock(io);
        if (pin) |p| {
            p.engine.cancel(p.id);
            m.unpinCancel(p);
        }
        if (m.worker) |thread| thread.join();
        m.worker = null;
        m.mutex.lockUncancelable(io);
        m.active = 0;
        m.running = false;
        m.mutex.unlock(io);
    }

    /// Server.deinit: stop, then free every retained job now that no route can read one.
    pub fn shutdown(m: *Manager, srv: *Server) void {
        stop(m, srv);
        const io = srv.io;
        m.mutex.lockUncancelable(io);
        for (m.jobs.items) |j| m.release(j);
        var jobs = m.jobs;
        m.jobs = .empty;
        m.retained = 0;
        m.mutex.unlock(io);
        for (jobs.items) |j| {
            j.releaseHeld();
            j.deinit();
        }
        jobs.deinit(srv.gpa);
    }

    fn nextTick(m: *Manager) u64 {
        m.tick += 1;
        return m.tick;
    }

    /// A queued job never reached the engine: its cancel/delete completes here, without a cancel call.
    fn finalizeQueued(m: *Manager, j: *Job, status: Status) void {
        if (j.ended) return;
        j.status = status;
        j.ended = true;
        j.completed_wall = m.clock.wall(j.srv.io);
        j.expires_mono = m.clock.mono(j.srv.io) + m.limits.ttl_ns;
        j.freeInputs();
        j.clip.clearAndFree(j.srv.gpa);
        if (m.active > 0) m.active -= 1;
        j.counted = true;
        m.retained += 1;
        j.recency = m.nextTick();
        m.evict(j);
    }

    fn detach(m: *Manager, j: *Job) void {
        if (!j.listed) return;
        for (m.jobs.items, 0..) |x, i| if (x == j) {
            _ = m.jobs.orderedRemove(i);
            break;
        };
        j.listed = false;
        m.release(j);
    }

    pub fn finish(m: *Manager, j: *Job, asked: Status, message: []const u8, code: []const u8, budget_ok: bool) void {
        const io = j.srv.io;
        m.mutex.lockUncancelable(io);
        if (j.ended) {
            m.mutex.unlock(io);
            return;
        }
        const final: Status = if (j.status == .cancelled or j.stop.load(.acquire)) .cancelled else asked;
        j.status = final;
        j.completed_wall = m.clock.wall(io);
        j.expires_mono = m.clock.mono(io) + m.limits.ttl_ns;
        j.freeInputs();
        if (final == .completed) {
            const owned = j.clip.toOwnedSlice(j.srv.gpa) catch {
                j.status = .failed;
                j.message = "out of memory finalizing the clip";
                j.code = "out_of_memory";
                j.clip.clearAndFree(j.srv.gpa);
                m.finishLocked(j);
                m.mutex.unlock(io);
                return;
            };
            const want: usize = j.result.bytes;
            const problem: ?[]const u8 = if (!budget_ok or want > m.limits.bytes)
                "video_too_large"
            else if (owned.len == 0 or j.frames == 0)
                "video_empty"
            else if (owned.len != want)
                "video_mismatch"
            else if (!m.reserve(owned.len))
                "video_store_full"
            else
                null;
            if (problem) |code_name| {
                j.srv.gpa.free(owned);
                j.status = .failed;
                j.message = problemMessage(code_name);
                j.code = code_name;
                j.clip.clearAndFree(j.srv.gpa);
                m.finishLocked(j);
                m.mutex.unlock(io);
                return;
            }
            j.artifact = types.Artifact.init(j.srv.gpa, owned) catch {
                j.srv.gpa.free(owned);
                j.status = .failed;
                j.message = "out of memory finalizing the clip";
                j.code = "out_of_memory";
                j.clip.clearAndFree(j.srv.gpa);
                m.finishLocked(j);
                m.mutex.unlock(io);
                return;
            };
            j.artifact_bytes = owned.len;
            m.bytes += owned.len;
        } else {
            j.clip.clearAndFree(j.srv.gpa);
            if (final == .failed and message.len > 0) {
                j.message = j.meta.allocator().dupe(u8, message) catch "the video generation failed";
                j.code = j.meta.allocator().dupe(u8, code) catch "video_generation_failed";
            }
        }
        m.finishLocked(j);
        m.mutex.unlock(io);
    }

    fn problemMessage(code_name: []const u8) []const u8 {
        if (std.mem.eql(u8, code_name, "video_too_large")) return "the clip exceeded the video store budget";
        if (std.mem.eql(u8, code_name, "video_empty")) return "the video engine reported an empty clip";
        if (std.mem.eql(u8, code_name, "video_store_full")) return "the video store is full of clips still being downloaded; the clip was not kept";
        return "the video engine reported an inconsistent clip";
    }

    fn finishLocked(m: *Manager, j: *Job) void {
        j.ended = true;
        if (m.active > 0) m.active -= 1;
        m.changed.broadcast(j.srv.io);
        if (j.deleted) {
            m.detach(j);
            return;
        }
        j.counted = true;
        m.retained += 1;
        j.recency = m.nextTick();
        m.evict(j);
    }
};
