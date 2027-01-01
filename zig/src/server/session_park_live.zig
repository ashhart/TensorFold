//! TF_SESSION_AUTO_PARK_MS on the live server: turns' session ids, the engine's kept-state asks, the counters.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const park = @import("session_park.zig");
const Server = @import("server.zig").Server;
const Ask = api.ImprintAsk;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// How long a resume waits for the engine to bring a parked state back before the turn recomputes it exactly.
pub const restore_wait_ms = 30_000;

/// On only with a positive TF_SESSION_AUTO_PARK_MS and an engine that keeps prompt states between requests.
pub fn enabled(srv: *const Server) bool {
    return srv.config.session_auto_park_ms > 0 and srv.info.prompt_cache;
}

/// The request body's `session_id`: a string of 1 to 128 bytes; anything else is no session.
pub fn sessionOf(body: json.Value) ?[]const u8 {
    if (body != .object) return null;
    const id = body.strField("session_id") orelse return null;
    return if (id.len == 0 or id.len > park.max_id_bytes) null else id;
}

/// The request's key as the engine's lookups key it: its salted key when salted, its chunk starts and spans.
pub fn keyOf(r: *const api.Request) park.Key {
    return .{ .tokens = @import("imprint_routes.zig").askKey(r.*), .starts = r.chunks, .spans = r.decode_spans, .salt = r.cacheSalt() };
}

/// The served weights and the engine's KV layout, as a parked record is bound to them.
pub fn identity(srv: *const Server) park.Identity {
    const name = if (srv.switch_state) |sw| (if (sw.gen) |g| g.name else srv.config.served_name) else srv.config.served_name;
    var m = Sha256.init(.{});
    m.update("tf.session.model.v1\x00");
    const id = srv.config.identity;
    for ([_][]const u8{ name, srv.config.model_dir, id.version, id.backend, id.device }) |part| {
        m.update(part);
        m.update("\x00");
    }
    var l = Sha256.init(.{});
    l.update("tf.session.kv.v1\x00");
    var window: [4]u8 = undefined;
    std.mem.writeInt(u32, &window, srv.info.context_window, .little);
    l.update(&window);
    for ([_][]const u8{ @tagName(srv.info.rewind_cuts), @tagName(srv.info.structured_states), if (srv.info.cache_salt) "salt" else "plain" }) |part| {
        l.update(part);
        l.update("\x00");
    }
    return .{ .model = m.finalResult(), .layout = l.finalResult() };
}

fn nowMs(io: std.Io) i64 {
    return @intCast(@divFloor(std.Io.Clock.awake.now(io).toNanoseconds(), std.time.ns_per_ms));
}

fn hooks(srv: *Server) park.Engine {
    return .{ .ctx = srv, .park = parkKey, .released = released, .drop = drop };
}

/// A server-owned ask the engine shares: both hold a reference, so either may let it go first.
fn make(srv: *Server, op: api.ImprintOp, key: park.Key) !*Ask {
    const ask = try srv.gpa.create(Ask);
    ask.* = .{ .op = op, .salt = key.salt, .owner = srv.gpa };
    errdefer ask.releaseOwned();
    ask.prompt = try srv.gpa.dupe(u32, key.tokens);
    ask.starts = try srv.gpa.dupe(u32, key.starts);
    ask.spans = try srv.gpa.dupe([2]u32, key.spans);
    return ask;
}

/// Sends `ask` to the engine; null when it keeps no states it can answer for.
fn send(srv: *Server, ask: *Ask) ?*Ask {
    ask.retainOwned();
    if (srv.engine.imprintAsk(ask)) return ask;
    ask.releaseOwned();
    ask.releaseOwned();
    return null;
}

fn parkKey(ctx: *anyopaque, key: park.Key) ?*anyopaque {
    const srv: *Server = @ptrCast(@alignCast(ctx));
    return send(srv, make(srv, .park_one, key) catch return null);
}

fn released(_: *anyopaque, ticket: *anyopaque) ?u64 {
    const ask: *Ask = @ptrCast(@alignCast(ticket));
    if (!ask.done.load(.acquire)) return null;
    return if (ask.failed == null) ask.ram_freed else 0;
}

fn drop(_: *anyopaque, ticket: *anyopaque) void {
    const ask: *Ask = @ptrCast(@alignCast(ticket));
    ask.releaseOwned();
}

/// The engine's exact disk read of a parked key back into RAM; false: nothing came back, so the turn recomputes.
fn restore(srv: *Server, key: park.Key) bool {
    const ask = send(srv, make(srv, .load, key) catch return false) orelse return false;
    defer ask.releaseOwned();
    if (!ask.wait(srv.io, restore_wait_ms)) return false;
    return ask.loaded > 0;
}

/// Whether the engine's prompt cache holds new states back for memory pressure.
fn pressure(srv: *Server) bool {
    if (srv.idle_manager != null) return false;
    var status: api.Status = .{};
    srv.engine.status(&status, &.{});
    return if (status.prompt_cache) |c| c.hold else false;
}

/// Parks every idle session past the threshold, or all of them while the prompt cache is under pressure.
pub fn sweep(srv: *Server) void {
    if (!enabled(srv)) return;
    const held = srv.session_park.idle(srv.io) and pressure(srv);
    srv.session_park.sweep(srv.gpa, srv.io, identity(srv), hooks(srv), nowMs(srv.io), srv.config.session_auto_park_ms, held);
}

/// Before a turn reaches the engine: a parked session's state comes back from the engine's disk tier, if it can.
pub fn admit(srv: *Server, session_id: ?[]const u8, request: *const api.Request) void {
    if (!enabled(srv)) return;
    sweep(srv);
    const session = session_id orelse return;
    const key = keyOf(request);
    switch (srv.session_park.admit(srv.gpa, srv.io, session, key, identity(srv), hooks(srv))) {
        .restore => srv.session_park.settle(srv.io, restore(srv, key)),
        .none, .idle, .recompute => {},
    }
}

/// After a turn's reply: a tool call or a completed answer leaves the session idle at its turn boundary.
pub fn turnEnd(srv: *Server, session_id: ?[]const u8, request: *const api.Request, finish: []const u8) void {
    if (!enabled(srv)) return;
    const session = session_id orelse return;
    _ = srv.session_park.turnEnd(srv.gpa, srv.io, session, keyOf(request), finish, nowMs(srv.io), hooks(srv)) catch false;
}

pub fn deinit(srv: *Server) void {
    srv.session_park.deinit(srv.gpa, hooks(srv));
}

/// The /metrics lines, after a sweep when live; nothing while the feature is off.
pub fn render(srv: *Server, w: *std.Io.Writer, sweep_live: bool) !void {
    if (!enabled(srv)) return;
    if (sweep_live) sweep(srv);
    const c = srv.session_park.snapshot(srv.io);
    const rows = [_]struct { []const u8, []const u8, []const u8, u64 }{
        .{ "session_auto_parked_total", "counter", "Idle agent sessions parked at a turn boundary.", c.auto_parked },
        .{ "session_auto_resumed_total", "counter", "Parked sessions whose next turn restored the parked state.", c.auto_resumed },
        .{ "session_auto_recomputed_total", "counter", "Parked sessions whose next turn recomputed exactly.", c.auto_recomputed },
        .{ "session_active_parked_sessions", "gauge", "Sessions parked now.", c.active_parked_sessions },
        .{ "session_parked_bytes", "gauge", "RAM bytes the parks of the sessions parked now released.", c.parked_bytes },
        .{ "session_idle_sessions", "gauge", "Sessions idle at a turn boundary, not yet parked.", c.idle_sessions },
    };
    for (rows) |r| try w.print("# HELP tensorfold:{s} {s}\n# TYPE tensorfold:{s} {s}\ntensorfold:{s} {d}\n", .{ r[0], r[2], r[0], r[1], r[0], r[3] });
}

/// The /memory object `session_park`, after a sweep; absent while the feature is off.
pub fn put(srv: *Server, a: Allocator, out: json.Value) !void {
    if (!enabled(srv) or out != .object) return;
    sweep(srv);
    const c = srv.session_park.snapshot(srv.io);
    const o = try json.newObject(a);
    try o.put(a, "idle_ms", try json.intValue(a, srv.config.session_auto_park_ms));
    inline for (.{ "auto_parked", "auto_resumed", "auto_recomputed", "active_parked_sessions", "parked_bytes", "idle_sessions" }) |field|
        try o.put(a, field, try json.intValue(a, @field(c, field)));
    try out.object.put(a, "session_park", .{ .object = o });
}
