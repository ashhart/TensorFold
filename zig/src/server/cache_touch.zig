//! POST /v1/cache/touch: touch one durable prompt-cache point without loading or generating tokens.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const routes = @import("routes.zig");
const http_body = @import("http_body.zig");
const keyless_local = @import("keyless_local.zig");
const cache_handle = @import("cache_handle.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const Ask = api.ImprintAsk;

pub const path = "/v1/cache/touch";
pub const wait_ms: u32 = 50;
pub const max_inflight: u32 = @intCast(api.ImprintDisk.touch_limit);
pub const Reply = struct { status: u16, body: json.Value };

fn result(a: Allocator, touched: bool) Allocator.Error!json.Value {
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "cache.touch" });
    try o.put(a, "touched", .{ .bool = touched });
    return .{ .object = o };
}

/// Wait for the metadata-only touch, withdrawing an unanswered ask when the caller times out.
pub fn answer(gpa: Allocator, io: std.Io, a: Allocator, engine: api.Engine, ms: u32, ticket: [32]u8) !Reply {
    const ask = try gpa.create(Ask);
    ask.* = .{ .op = .touch, .ticket = ticket, .owner = gpa };
    ask.retainOwned(); // the engine's reference while it holds the ask
    switch (engine.imprintAskResult(ask)) {
        .accepted => {},
        .unsupported => {
            ask.releaseOwned();
            ask.releaseOwned();
            const message = "this engine keeps no prompt states it can touch";
            return .{
                .status = 501,
                .body = try routes.errorValue(a, message, "invalid_request_error", "not_supported"),
            };
        },
        .refused => {
            ask.releaseOwned();
            ask.releaseOwned();
            const message = "the prompt-cache touch queue is full or unavailable; retry shortly";
            return .{
                .status = 503,
                .body = try routes.errorValue(a, message, "server_error", "engine_busy"),
            };
        },
    }
    defer ask.releaseOwned(); // the caller's reference; the engine releases its own after removal or cancellation
    if (!ask.wait(io, ms)) {
        _ = engine.withdrawImprint(ask);
        const message = "the engine did not finish touching the prompt cache in time";
        return .{ .status = 503, .body = try routes.errorValue(a, message, "server_error", "timeout") };
    }
    return .{ .status = 200, .body = try result(a, ask.found) };
}

fn invalid(conn: *Conn, a: Allocator, message: []const u8) void {
    const body = routes.errorValue(a, message, "invalid_request_error", "invalid_request_error") catch return;
    routes.sendValue(conn, a, 400, body);
}

pub fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!keyless_local.allows(srv, conn))
        return keyless_local.refuse(conn, a, "touch the prompt cache", true);
    var cx: errors.Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, 64 * 1024) catch |err| switch (err) {
        error.OutOfMemory => return conn.sendError(a, 500, "out of memory", null) catch {},
        error.Refused => return invalid(conn, a, cx.message),
    };
    if (body != .object) return invalid(conn, a, "body must be an object with a non-empty cache_handle string");
    const field = body.get("cache_handle") orelse return invalid(conn, a, "cache_handle must be a non-empty string");
    if (field != .string) return invalid(conn, a, "cache_handle must be a non-empty string");
    if (field.string.len == 0) return invalid(conn, a, "cache_handle must be a non-empty string");
    const ticket = cache_handle.decode(&srv.cache_handle_key, conn.key_digest, field.string) orelse
        return routes.sendValue(conn, a, 200, result(a, false) catch return);
    // --idle-unload: a resident engine is not parked under the touch; a parked one is not loaded for it
    const idle = srv.idle_manager;
    // --allow-switch: the lease keeps a switch that starts after this check from closing the engine under the touch
    const model_switch_install = @import("model_switch_install.zig");
    const lease = model_switch_install.enter(srv);
    defer lease.release(srv);
    if (lease.why != null) {
        const message = "a model switch is under way: the prompt cache is not available; retry shortly";
        return routes.sendValue(conn, a, 503, routes.errorValue(a, message, "server_error", "engine_switching") catch return);
    }
    if (idle) |m| m.begin();
    defer if (idle) |m| m.end();
    if (idle) |m| if (m.isParked()) {
        const message = "the model is unloaded: prompt cache points are not touchable until it loads";
        return routes.sendValue(conn, a, 503, routes.errorValue(a, message, "server_error", "model_unloaded") catch return);
    };
    var held = srv.touch_inflight.load(.acquire);
    while (true) {
        if (held >= max_inflight) {
            const message = "too many prompt-cache touch requests in progress; retry shortly";
            return routes.sendValue(conn, a, 503, routes.errorValue(a, message, "server_error", "engine_busy") catch return);
        }
        if (srv.touch_inflight.cmpxchgWeak(held, held + 1, .acq_rel, .acquire)) |now| held = now else break;
    }
    defer _ = srv.touch_inflight.fetchSub(1, .acq_rel);
    const got = answer(srv.gpa, srv.io, a, srv.engine, wait_ms, ticket) catch
        return conn.sendError(a, 500, "out of memory", null) catch {};
    routes.sendValue(conn, a, got.status, got.body);
}

test {
    _ = @import("cache_touch_test.zig");
}
