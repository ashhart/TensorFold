//! POST /v1/prompt_cache/flush: full by default, or retain the newest states after active requests end.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const cancel_ids = @import("cancel_ids.zig");
const log = @import("log.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const Ask = api.ImprintAsk;
const http_body = @import("http_body.zig");

pub const path = "/v1/prompt_cache/flush";

/// The engine answers once the requests in flight have ended; a long reply can hold it this long.
pub const wait_ms = 10 * 60 * 1000;

pub const Reply = struct { status: u16, body: json.Value };

/// The flush asked of `engine` and waited for: 200 with what it dropped, 501 where no store keeps states, else 503.
pub fn answer(gpa: Allocator, io: std.Io, a: Allocator, engine: api.Engine, ms: u32) !Reply {
    return answerRetaining(gpa, io, a, engine, ms, 0);
}

/// A full flush at `retain == 0`; otherwise retain that many newest complete states on the store's existing clock.
pub fn answerRetaining(gpa: Allocator, io: std.Io, a: Allocator, engine: api.Engine, ms: u32, retain: u32) !Reply {
    return answerInner(null, gpa, io, a, engine, ms, retain);
}

/// The route's operation also serializes warm submission until this flush proceeds or is withdrawn.
pub fn answerRetainingOn(srv: *Server, a: Allocator, ms: u32, retain: u32) !Reply {
    return answerInner(srv, srv.gpa, srv.io, a, srv.engine, ms, retain);
}

fn answerInner(srv: ?*Server, gpa: Allocator, io: std.Io, a: Allocator, engine: api.Engine, ms: u32, retain: u32) !Reply {
    // the ask lives in the server's memory: once the engine holds it past a 503, it leaks rather than be freed under it
    const ask = try gpa.create(Ask);
    ask.* = .{ .op = .flush, .retain = retain };
    var submitted = false;
    errdefer if (!submitted) gpa.destroy(ask); // includes OOM while constructing a refused 501
    const t0 = std.Io.Clock.awake.now(io);
    if (try holdInner(srv, io, a, engine, ask, ms, "flush", &submitted)) |refused| {
        if (refused.status == 501) gpa.destroy(ask);
        return refused;
    }
    defer gpa.destroy(ask);
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "prompt_cache.flush" });
    try o.put(a, "states", try json.intValue(a, ask.dropped));
    try o.put(a, "ram_bytes", try json.intValue(a, ask.ram_freed));
    try o.put(a, "disk_bytes", try json.intValue(a, ask.freed));
    try o.put(a, "disk", .{ .bool = ask.disk });
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    try o.put(a, "waited_seconds", .{ .float = @as(f64, @floatFromInt(ns)) / 1e9 });
    return .{ .status = 200, .body = .{ .object = o } };
}

/// A flush or drop put to `engine` and waited for: null once answered, else its 501 (untaken) or 503 (left to it).
pub fn hold(io: std.Io, a: Allocator, engine: api.Engine, ask: *Ask, ms: u32, what: []const u8) !?Reply {
    var submitted = false;
    return holdInner(null, io, a, engine, ask, ms, what, &submitted);
}

/// The server route's hold, with warm eligibility preserved unless the operation was actually taken.
pub fn holdOn(srv: *Server, a: Allocator, ask: *Ask, ms: u32, what: []const u8, submitted: *bool) !?Reply {
    return holdInner(srv, srv.io, a, srv.engine, ask, ms, what, submitted);
}

fn holdInner(srv: ?*Server, io: std.Io, a: Allocator, engine: api.Engine, ask: *Ask, ms: u32, what: []const u8, submitted: *bool) !?Reply {
    submitted.* = false;
    const queued = if (srv) |s| @import("warm.zig").beginForget(s, ask) else engine.imprintAsk(ask);
    if (!queued) {
        const none = "this engine keeps no prompt states it can drop";
        return .{ .status = 501, .body = try failure(a, none, "invalid_request_error", "not_supported") };
    }
    submitted.* = true;
    var proceeded = false;
    defer if (srv) |s| @import("warm.zig").endForget(s, proceeded);
    if (ask.wait(io, ms)) {
        proceeded = true;
        return null;
    }
    const withdrawn = ask.withdraw(); // not yet taken: it never runs, and admissions go on at once
    if (!withdrawn and ask.wait(io, ms)) {
        proceeded = true;
        return null;
    }
    proceeded = !withdrawn; // a taken 503 still runs; only a withdrawn one leaves warming untouched
    log.line("prompt cache {s}: the engine did not answer in {d} s", .{ what, ms / 1000 });
    const late = "the requests in flight did not end in time: it was withdrawn and nothing was dropped";
    const slow = "the engine did not finish in time";
    const why = try std.fmt.allocPrint(a, "{s}: {s}", .{ what, if (withdrawn) late else slow });
    return .{ .status = 503, .body = try failure(a, why, "server_error", "timeout") };
}

pub fn failure(a: Allocator, message: []const u8, kind: []const u8, code: []const u8) !json.Value {
    const err = try json.newObject(a);
    try err.put(a, "message", .{ .string = message });
    try err.put(a, "type", .{ .string = kind });
    try err.put(a, "code", .{ .string = code });
    const o = try json.newObject(a);
    try o.put(a, "error", .{ .object = err });
    return .{ .object = o };
}

fn retainFromBody(a: Allocator, raw: []const u8) (Allocator.Error || error{InvalidRetain})!u32 {
    if (raw.len == 0) return 0;
    const parsed = try json.parse(a, raw);
    const body = switch (parsed) {
        .ok => |v| v,
        .err => return 0, // a body without usable retain JSON remains the old full flush
    };
    if (body != .object) return 0;
    const field = body.get("retain") orelse return 0;
    if (field != .int) return error.InvalidRetain;
    const n = field.int64() orelse return error.InvalidRetain;
    if (n < 0 or n > std.math.maxInt(u32)) return error.InvalidRetain;
    return @intCast(n);
}
/// POST /v1/prompt_cache/flush under the request cancel route's rule: an admin key, or a direct loopback caller.
pub fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    const keyed = if (srv.keys) |k| k.enabled() else false;
    if (!cancel_ids.allowed(keyed, conn)) {
        if (keyed) return @import("auth_scope_reply.zig").deny(conn, false, .route); // closes: the body is never read
        // refused before the body: a small one is taken to keep the connection in step, a larger one closes it unread
        _ = http_body.read(conn, a, http_body.unread_limit) catch {
            conn.close = true;
        };
        const message = "without API keys, only a direct loopback caller may flush the prompt cache";
        return routes.sendValue(conn, a, 403, failure(a, message, "permission_error", "loopback_only") catch return);
    }
    // main read and dropped the body here and flushed all: a body not read, or refused, is still that full flush
    const raw: []const u8 = if (http_body.read(conn, a, http_body.limit)) |body| switch (body) {
        .ok => |b| b,
        .refused => "",
    } else |_| "";
    // --idle-unload: a resident engine is not parked under the flush; a parked one is not loaded for it
    const idle = srv.idle_manager;
    // --allow-switch: the lease keeps a switch that starts after this check from closing the engine under the flush
    const model_switch_install = @import("model_switch_install.zig");
    const lease = model_switch_install.enter(srv);
    defer lease.release(srv);
    if (lease.why != null) {
        const message = "a model switch is under way: the prompt cache is not available; retry shortly";
        return routes.sendValue(conn, a, 503, failure(a, message, "server_error", "engine_switching") catch return);
    }
    if (idle) |m| m.begin();
    defer if (idle) |m| m.end();
    if (idle) |m| if (m.isParked()) {
        const message = "the model is unloaded: no state is in RAM, and those on disk stay until a flush while it is loaded";
        return routes.sendValue(conn, a, 503, failure(a, message, "server_error", "model_unloaded") catch return);
    };
    const retain = retainFromBody(a, raw) catch |err| switch (err) {
        error.OutOfMemory => 0, // no retention count was read: main dropped the body and flushed all
        error.InvalidRetain => return routes.sendValue(conn, a, 400, failure(a, "retain must be a nonnegative 32-bit integer", "invalid_request_error", "invalid_request_error") catch return),
    };
    const got = answerRetainingOn(srv, a, wait_ms, retain) catch return conn.sendError(a, 500, "out of memory", null) catch {};
    routes.sendValue(conn, a, got.status, got.body);
}

test {
    _ = @import("cache_flush_test.zig");
}
