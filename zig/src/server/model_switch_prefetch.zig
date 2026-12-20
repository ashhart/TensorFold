//! Predictive `.sioq` page-cache prefetch (`POST /v1/switch/prefetch`) and timing helpers.
const std = @import("std");
const json = @import("json");
const log = @import("log.zig");
const routes = @import("routes.zig");
const auth_scope = @import("auth_scope.zig");
const auth_scope_reply = @import("auth_scope_reply.zig");
const cancel_ids = @import("cancel_ids.zig");
const model_switch = @import("model_switch.zig");
const stage_mod = @import("model_switch_stage.zig");
const types = @import("sioq_switch_types.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const path = types.prefetch_path;
pub const Timing = types.Timing;
pub const SwitchReq = types.SwitchReq;
pub const Parsed = types.ParsedReq;

/// Returns true when `dir_path` is an absolute path holding `.sioq` shards or `sioq_manifest.json`.
pub fn isSioqDir(io: std.Io, dir_path: []const u8) bool {
    if (dir_path.len == 0 or !std.fs.path.isAbsolute(dir_path)) return false;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (std.mem.endsWith(u8, entry.name, ".sioq") or std.mem.eql(u8, entry.name, "sioq_manifest.json")) return true;
    }
    return false;
}

/// Parses `{"model": "NAME"}` for prefetch requests.
pub fn parseSwitchBody(a: Allocator, raw: []const u8) Parsed {
    if (raw.len == 0) return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const parsed = json.parse(a, raw) catch return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const v = switch (parsed) {
        .ok => |x| x,
        .err => |message| return .{ .bad = message },
    };
    if (v != .object) return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const m = v.get("model") orelse return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    if (m != .string) return .{ .bad = "model must be a string" };
    if (m.string.len == 0) return .{ .bad = "model must name a SiOQ checkpoint folder" };
    if (m.string.len > model_switch.max_model_bytes) return .{ .bad = "model must be at most 4096 bytes" };
    return .{ .ok = .{ .model = m.string } };
}

pub fn nsToMs(delta_ns: i128) u64 {
    if (delta_ns <= 0) return 0;
    return @intCast(@divTrunc(delta_ns, std.time.ns_per_ms));
}

pub fn appendTiming(a: Allocator, o: anytype, t: Timing) !void {
    if (t.total_ms == 0) return;
    try o.put(a, "stage_ms", try json.intValue(a, t.stage_ms));
    try o.put(a, "drain_ms", try json.intValue(a, t.drain_ms));
    try o.put(a, "unload_ms", try json.intValue(a, t.unload_ms));
    try o.put(a, "load_ms", try json.intValue(a, t.load_ms));
    try o.put(a, "commit_ms", try json.intValue(a, t.commit_ms));
    try o.put(a, "total_ms", try json.intValue(a, t.total_ms));
}

/// Returns total `.sioq` shard bytes inside absolute directory `dir_path`.
pub fn dirSioqBytes(io: std.Io, dir_path: []const u8) u64 {
    if (dir_path.len == 0 or !std.fs.path.isAbsolute(dir_path)) return 0;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file or !isSioqShard(entry.name)) continue;
        if (dir.statFile(io, entry.name, .{})) |st| total +|= st.size else |_| {}
    }
    return total;
}

fn isSioqShard(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".sioq");
}

pub const Job = struct {
    gpa: Allocator,
    dir: []u8,
    max_bytes: u64,
    active: *std.atomic.Value(bool),
    cancel: *std.atomic.Value(bool),
};

fn adviseFile(io: std.Io, dir: std.Io.Dir, name: []const u8, budget: *u64, cancel: *std.atomic.Value(bool)) void {
    if (budget.* == 0 or cancel.load(.acquire)) return;
    var f = dir.openFile(io, name, .{ .mode = .read_only }) catch return;
    defer f.close(io);
    const stat = f.stat(io) catch return;
    if (stat.size == 0) return;
    const len: usize = @intCast(@min(stat.size, budget.*));
    const chunk_len: usize = 16 * 1024 * 1024;
    const buf = std.heap.page_allocator.alloc(u8, @min(len, chunk_len)) catch return;
    defer std.heap.page_allocator.free(buf);
    var off: u64 = 0;
    while (off < len and !cancel.load(.acquire)) {
        const want = @min(buf.len, len - @as(usize, @intCast(off)));
        const got = f.readPositionalAll(io, buf[0..want], off) catch break;
        if (got == 0) break;
        off += got;
    }
    budget.* -|= off;
}

/// Runs a bounded read-ahead pass and is joined by the owning scheduler before shutdown.
pub fn runWorker(job: *Job) void {
    defer {
        const gpa = job.gpa;
        const active = job.active;
        gpa.free(job.dir);
        gpa.destroy(job);
        active.store(false, .release);
    }
    var threaded: std.Io.Threaded = .init(job.gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, job.dir, .{ .iterate = true }) catch return;
    defer dir.close(io);
    var budget = job.max_bytes;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (job.cancel.load(.acquire)) break;
        if (entry.kind != .file or !isSioqShard(entry.name)) continue;
        adviseFile(io, dir, entry.name, &budget, job.cancel);
        if (budget == 0) break;
    }
    log.line("sioq_switch_prefetch: read-ahead pass finished (remaining={d} MiB, cancelled={})", .{ budget / (1024 * 1024), job.cancel.load(.acquire) });
}

/// Handles `POST /v1/switch/prefetch` when the scheduler is active, staging via `model_switch_stage.candidate`.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
    const sw = srv.switch_state orelse return routes.unknown(conn, a);
    const sc = srv.switch_sched orelse return routes.unknown(conn, a);
    const keyed = if (srv.keys) |k| k.enabled() else false;
    if (keyed) {
        if (!auth_scope.maySwitch(conn.key_scopes)) return auth_scope_reply.deny(conn, false, .route);
    } else if (!cancel_ids.allowed(false, conn)) {
        const err = routes.errorValue(a, "without API keys, only a direct loopback caller may prefetch a model", "permission_error", "loopback_only") catch return;
        return routes.sendValue(conn, a, 403, err);
    }
    const req = switch (parseSwitchBody(a, raw)) {
        .bad => |why| {
            const err = routes.errorValue(a, why, "invalid_request_error", "invalid_request") catch return;
            return routes.sendValue(conn, a, 400, err);
        },
        .ok => |r| r,
    };
    if (sw.busy.swap(true, .acq_rel)) {
        const err = routes.errorValue(a, "a model switch is already in progress", "server_error", "concurrent_switch") catch return;
        return routes.sendValue(conn, a, 409, err);
    }
    defer sw.busy.store(false, .release);
    const prev_plan = sw.plan;
    defer sw.plan = prev_plan;
    var stage = stage_mod.Stage.init(srv.gpa);
    defer stage.deinit();
    if (stage_mod.candidate(srv, sw, &stage, a, req.model)) |why| return why.send(conn, a);
    if (!isSioqDir(srv.io, stage.dir)) {
        const err = routes.errorValue(a, "SiOQ-Switch only prefetches .sioq containers", "invalid_request_error", "non_sioq_model") catch return;
        return routes.sendValue(conn, a, 400, err);
    }
    var max_bytes: u64 = 64 * 1024 * 1024 * 1024;
    if (json.parse(a, raw)) |p| {
        if (p == .ok and p.ok == .object) {
            if (p.ok.get("max_gib")) |g| {
                if (g == .int) {
                    const gv = std.fmt.parseInt(u64, g.int, 10) catch 0;
                    if (gv > 0 and gv <= 512) max_bytes = gv * 1024 * 1024 * 1024;
                }
            }
        }
    } else |_| {}
    if (!sc.startPrefetch(stage.dir, max_bytes)) {
        const err = routes.errorValue(a, "prefetch already active or failed to start", "server_error", "prefetch_busy") catch return;
        return routes.sendValue(conn, a, 409, err);
    }
    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "model_switch_prefetch" }) catch return;
    o.put(a, "model", .{ .string = stage.dir }) catch return;
    o.put(a, "sioq_only", .{ .bool = true }) catch return;
    o.put(a, "queued", .{ .bool = true }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}
