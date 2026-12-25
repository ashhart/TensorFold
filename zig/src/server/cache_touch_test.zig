//! Cache touches through the dispatcher: caller rules, principal binding, exact tickets and engine outcomes.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const auth = @import("auth.zig");
const scope = @import("auth_scope.zig");
const ids = @import("ids.zig");
const handle = @import("cache_handle.zig");
const touch = @import("cache_touch.zig");
const routes = @import("routes.zig");
const http = @import("http_conn.zig");
const Server = @import("server.zig").Server;
const Allocator = std.mem.Allocator;
const Ask = api.ImprintAsk;
const t = std.testing;

/// A touch answers with `found_result`, or stays pending while `answers` is false.
const Engine = struct {
    asks: u32 = 0,
    answers: bool = true,
    accepts: bool = true,
    held: ?*Ask = null,
    withdrawals: u32 = 0,
    found_result: bool = true,
    op_seen: api.ImprintOp = .where,
    ticket_seen: [32]u8 = @splat(0),
    ticket: ?api.CacheTicket = null,
    fn engine(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .imprint = imprint } };
    }
    fn queued(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .imprint = imprint, .withdraw_imprint = withdraw } };
    }
    fn withdraw(ctx: *anyopaque, ask: *Ask) bool {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.withdrawals += 1;
        _ = ask.withdraw();
        if (e.held != ask) return false;
        e.held = null;
        ask.releaseOwned();
        return true;
    }
    fn bare(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn imprint(ctx: *anyopaque, ask: *Ask) bool {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.asks += 1;
        e.op_seen = ask.op;
        e.ticket_seen = ask.ticket;
        if (!e.accepts) return false;
        if (!e.answers) {
            e.held = ask;
            return true;
        }
        ask.found = e.found_result;
        ask.failed = null;
        ask.done.store(true, .release);
        ask.releaseOwned();
        return true;
    }
    fn info(_: *anyopaque) api.Info {
        return .{};
    }
    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        const one = [_]u32{'x'};
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &one });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop, .cache_ticket = e.ticket } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

fn serve(engine: api.Engine, keys: ?*auth.Store) !*Server {
    const text = @import("embedding_protocol_test.zig").ByteText.model();
    return Server.init(t.allocator, t.io, engine, text, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, keys);
}

/// The bytes a route writes, in place of a socket.
const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

const Caller = struct {
    peer: []const u8 = "127.0.0.1",
    headers: []const http.Header = &.{},
    key: ?[]const u8 = null,
    scopes: scope.Scopes = scope.full,
    principal: ?[32]u8 = null,
    body: []const u8 = "{}",
    length: ?[]const u8 = null,
    path: []const u8 = touch.path,
};

/// One request through the dispatcher after the key gate; status, body and raw bytes.
fn call(srv: *Server, a: Allocator, c: Caller) !struct { status: u16, body: json.Value, raw: []const u8 } {
    var wire: Wire = .{ .a = a };
    const length = c.length orelse try std.fmt.allocPrint(a, "{d}", .{c.body.len});
    const headers = try std.mem.concat(a, http.Header, &.{ &.{.{ .name = "Content-Length", .value = length }}, c.headers });
    var conn: http.Conn = .{ .fd = -1, .peer = c.peer, .buf = try a.dupe(u8, c.body), .end = c.body.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = c.path, .headers = headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .key_label = c.key, .key_scopes = c.scopes, .key_digest = c.principal };
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    // a reply that is not JSON (a plain 500) reads as null, so its status is what a test reports, not a panic
    const body: json.Value = switch (try json.parse(a, out[at + 4 ..])) {
        .ok => |v| v,
        .err => .null,
    };
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = body, .raw = out };
}

fn code(body: json.Value) []const u8 {
    return body.get("error").?.strField("code").?;
}

/// A handle body for `ticket` under the server's key and `principal`.
fn handleBody(a: Allocator, srv: *Server, principal: ?[32]u8, ticket: [32]u8) ![]const u8 {
    const text = try handle.encode(a, &srv.cache_handle_key, principal, ticket);
    return try std.fmt.allocPrint(a, "{{\"cache_handle\":\"{s}\"}}", .{text});
}

test "security: cache touch: a keyless server answers only a direct loopback caller" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    for ([_][]const u8{ "10.1.2.3", "172.16.0.7", "2001:db8::1", "::ffff:a00:1", "localhost", "0.0.0.0", "" }) |peer| {
        const got = try call(srv, a, .{ .peer = peer });
        try t.expectEqual(@as(u16, 403), got.status);
        try t.expectEqualStrings("loopback_only", code(got.body));
    }
    // a reverse proxy on the same machine: its loopback socket is refused, whatever address it forwards
    for ([_][]const u8{ "Forwarded", "X-Forwarded-For", "x-real-ip", "Via", "CF-Connecting-IP", "True-Client-IP", "X-Forwarded-Host" }) |name| {
        const got = try call(srv, a, .{ .headers = &.{.{ .name = name, .value = "127.0.0.1" }} });
        try t.expectEqual(@as(u16, 403), got.status);
        try t.expectEqualStrings("loopback_only", code(got.body));
    }
    try t.expectEqual(@as(u32, 0), e.asks); // no refused caller reached the engine
    const ticket: [32]u8 = @splat(0x5a);
    const body = try handleBody(a, srv, null, ticket);
    for ([_][]const u8{ "127.0.0.1", "127.8.9.10", "::1", "::ffff:7f00:1" }) |peer| {
        const got = try call(srv, a, .{ .peer = peer, .body = body });
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqualStrings("cache.touch", got.body.strField("object").?);
        try t.expect(got.body.get("touched").?.bool);
    }
    try t.expectEqual(@as(u32, 4), e.asks);
    try t.expectEqual(api.ImprintOp.touch, e.op_seen);
    try t.expect(std.mem.eql(u8, &ticket, &e.ticket_seen));
}

test "security: cache touch: keyed inference callers may touch under the key gate's scope rules" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{"sk-touch-test"}, "", null, false, &problem);
    defer keys.deinit();
    var e: Engine = .{};
    const srv = try serve(e.engine(), &keys);
    defer srv.deinit();
    const ticket: [32]u8 = @splat(0x6b);
    const body = try handleBody(a, srv, @as([32]u8, @splat(7)), ticket);
    try t.expect(!scope.allows(.{ .read = true }, "POST", touch.path));
    try t.expect(scope.allows(.{ .inference = true }, "POST", touch.path));
    // an inference key may touch from any address, through a proxy too
    const infer = try call(srv, a, .{
        .peer = "10.1.2.3",
        .key = "app",
        .scopes = .{ .inference = true },
        .principal = @as([32]u8, @splat(7)),
        .headers = &.{.{ .name = "X-Forwarded-For", .value = "10.9.9.9" }},
        .body = body,
    });
    try t.expectEqual(@as(u16, 200), infer.status);
    try t.expectEqualStrings("cache.touch", infer.body.strField("object").?);
    try t.expect(infer.body.get("touched").?.bool);
    try t.expectEqual(@as(u32, 1), e.asks);
    // an admin key may touch too
    const admin = try call(srv, a, .{
        .peer = "10.1.2.3",
        .key = "ops",
        .principal = @as([32]u8, @splat(7)),
        .body = body,
    });
    try t.expectEqual(@as(u16, 200), admin.status);
    try t.expectEqual(@as(u32, 2), e.asks);
}

test "cache touch: 400 for a body that is not an object, or whose handle is missing, non-string or empty" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    for ([_][]const u8{
        "not JSON",
        "[]",
        "\"handle\"",
        "123",
        "{}",
        "{\"unrelated\":1}",
        "{\"cache_handle\":123}",
        "{\"cache_handle\":true}",
        "{\"cache_handle\":null}",
        "{\"cache_handle\":\"\"}",
        "",
    }) |body| {
        const before = e.asks;
        const got = try call(srv, a, .{ .body = body });
        try t.expectEqual(@as(u16, 400), got.status);
        try t.expectEqualStrings("invalid_request_error", code(got.body));
        try t.expectEqual(before, e.asks);
    }
    const oversized = try call(srv, a, .{ .length = "65537" });
    try t.expectEqual(@as(u16, 400), oversized.status);
    try t.expectEqual(@as(u32, 0), e.asks);
}

test "cache touch: 200 touched:false for an invalid handle or one bound to another principal, engine untouched" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const ticket: [32]u8 = @splat(0x7c);
    // a tampered tag: still handle-shaped, but the tag no longer recomputes
    const good_text = try handle.encode(a, &srv.cache_handle_key, null, ticket);
    const tampered = try a.dupe(u8, good_text);
    tampered[70] = if (tampered[70] == '0') '1' else '0';
    const tampered_body = try std.fmt.allocPrint(a, "{{\"cache_handle\":\"{s}\"}}", .{tampered});
    // a handle bound to another principal: the tag covers a different principal, so it never decodes here
    const other_principal = try handleBody(a, srv, @as([32]u8, @splat(9)), ticket);
    // a handle under another key: the server's key cannot recompute its tag
    const other_key_obj = ids.Key.of("another cache key");
    const other_key = try handle.encode(a, &other_key_obj, null, ticket);
    const other_key_body = try std.fmt.allocPrint(a, "{{\"cache_handle\":\"{s}\"}}", .{other_key});
    const short_body = try std.fmt.allocPrint(a, "{{\"cache_handle\":\"{s}\"}}", .{good_text[0 .. good_text.len - 1]});
    const long_body = try std.fmt.allocPrint(a, "{{\"cache_handle\":\"{s}x\"}}", .{good_text});
    for ([_]struct { body: []const u8 }{
        .{ .body = tampered_body },
        .{ .body = other_principal },
        .{ .body = other_key_body },
        .{ .body = short_body },
        .{ .body = long_body },
    }) |c| {
        const before = e.asks;
        const got = try call(srv, a, .{ .body = c.body });
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqualStrings("cache.touch", got.body.strField("object").?);
        try t.expect(!got.body.get("touched").?.bool);
        try t.expectEqual(before, e.asks); // an undecodable handle never reaches the engine
    }
}

test "cache touch: 200 touched:true for a valid handle, asked of the engine as .touch with the exact ticket" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const ticket: [32]u8 = .{
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    };
    const body = try handleBody(a, srv, null, ticket);
    const got = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 200), got.status);
    try t.expectEqualStrings("cache.touch", got.body.strField("object").?);
    try t.expect(got.body.get("touched").?.bool);
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(api.ImprintOp.touch, e.op_seen);
    try t.expect(std.mem.eql(u8, &ticket, &e.ticket_seen)); // the exact [32] ticket, not a re-derived or truncated one
}

test "cache touch: 200 touched:false when the engine answers found=false for a valid handle" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{ .found_result = false };
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const ticket: [32]u8 = @splat(0x9e);
    const body = try handleBody(a, srv, null, ticket);
    const got = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 200), got.status);
    try t.expectEqualStrings("cache.touch", got.body.strField("object").?);
    try t.expect(!got.body.get("touched").?.bool);
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(api.ImprintOp.touch, e.op_seen);
    try t.expect(std.mem.eql(u8, &ticket, &e.ticket_seen));
}

test "cache touch: full server capacity refuses before the engine and releases an accepted slot" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const body = try handleBody(a, srv, null, @splat(0xaa));
    srv.touch_inflight.store(touch.max_inflight, .release);
    const full = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 503), full.status);
    try t.expectEqualStrings("engine_busy", code(full.body));
    try t.expectEqual(@as(u32, 0), e.asks);
    try t.expectEqual(touch.max_inflight, srv.touch_inflight.load(.acquire));
    srv.touch_inflight.store(touch.max_inflight - 1, .release);
    const accepted = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 200), accepted.status);
    try t.expect(accepted.body.get("touched").?.bool);
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(touch.max_inflight - 1, srv.touch_inflight.load(.acquire));
}

test "cache touch: an engine refusal returns busy and releases the server slot" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{ .accepts = false };
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const body = try handleBody(a, srv, null, @splat(0xaa));
    const refused = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 503), refused.status);
    try t.expectEqualStrings("engine_busy", code(refused.body));
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(@as(u32, 0), srv.touch_inflight.load(.acquire));
    e.accepts = true;
    const accepted = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 200), accepted.status);
    try t.expect(accepted.body.get("touched").?.bool);
    try t.expectEqual(@as(u32, 2), e.asks);
    try t.expectEqual(@as(u32, 0), srv.touch_inflight.load(.acquire));
}

test "cache touch: timeout removes the queued ask and releases the server slot" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{ .answers = false };
    const srv = try serve(e.queued(), null);
    defer srv.deinit();
    const body = try handleBody(a, srv, null, @splat(0xaa));
    const late = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 503), late.status);
    try t.expectEqualStrings("timeout", code(late.body));
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(@as(u32, 1), e.withdrawals);
    try t.expect(e.held == null);
    try t.expectEqual(@as(u32, 0), srv.touch_inflight.load(.acquire));
}

test "cache touch: 501 where the engine keeps no imprint hook, and a 503 whose touch was not answered" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.bare(), null);
    defer srv.deinit();
    const body = try handleBody(a, srv, null, @splat(0xaa));
    const bare = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 501), bare.status);
    try t.expectEqualStrings("not_supported", code(bare.body));
    // A taken ask stays alive after timeout until the engine observes cancellation and releases its reference.
    e.answers = false;
    const ticket: [32]u8 = @splat(0xbb);
    const late = try touch.answer(t.allocator, t.io, a, e.engine(), 0, ticket);
    const held = e.held.?;
    defer _ = held.answerTouch(null); // the engine's reference frees the ask when it answers
    try t.expectEqual(@as(u16, 503), late.status);
    try t.expectEqualStrings("timeout", code(late.body));
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(api.ImprintOp.touch, e.op_seen);
    try t.expect(std.mem.eql(u8, &ticket, &e.ticket_seen));
    try t.expect(!held.done.load(.acquire));
    try t.expect(held.canceled());
    try t.expectEqual(@as(u8, 1), held.owners.load(.acquire));
}

test "cache touch: the response wait is bounded to 50 ms" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{ .answers = false };
    const ticket: [32]u8 = @splat(0xcc);
    const start = std.Io.Timestamp.now(t.io, .awake);
    const late = try touch.answer(t.allocator, t.io, a, e.engine(), touch.wait_ms, ticket);
    const elapsed = start.durationTo(std.Io.Timestamp.now(t.io, .awake));
    const held = e.held.?;
    defer _ = held.answerTouch(null);
    try t.expectEqual(@as(u16, 503), late.status);
    try t.expectEqualStrings("timeout", code(late.body));
    try t.expect(touch.wait_ms <= 50);
    try t.expect(elapsed.nanoseconds < std.time.ns_per_s);
}

test "cache touch: a model switch or stop refuses a valid handle before the engine" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const body = try handleBody(a, srv, null, @splat(0xaa));
    var sw: @import("model_switch.zig").Switch = .{ .re = undefined };
    srv.switch_state = &sw;
    defer srv.switch_state = null;
    var manager: @import("idle_unload.zig").Manager = .{
        .gpa = t.allocator,
        .io = t.io,
        .args = .{},
        .re = undefined,
        .dir = "",
        .model_type = "",
        .idle_s = 3600,
        .last_activity_ns = 12345,
    };
    srv.idle_manager = &manager;
    defer srv.idle_manager = null;
    const idle_before = manager.last_activity_ns;
    const active_before = manager.active;
    srv.draining.store(true, .seq_cst);
    const before = srv.generating.load(.seq_cst);
    const stopped = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 503), stopped.status);
    try t.expectEqualStrings("engine_switching", code(stopped.body));
    try t.expectEqual(before, srv.generating.load(.seq_cst));
    try t.expectEqual(idle_before, manager.last_activity_ns);
    try t.expectEqual(active_before, manager.active);
    srv.draining.store(false, .seq_cst);
    sw.state.store(.loading, .seq_cst);
    const switching = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 503), switching.status);
    try t.expectEqualStrings("engine_switching", code(switching.body));
    try t.expectEqual(before, srv.generating.load(.seq_cst));
    try t.expectEqual(idle_before, manager.last_activity_ns);
    try t.expectEqual(active_before, manager.active);
    try t.expectEqual(@as(u32, 0), e.asks);
    sw.state.store(.ready, .seq_cst);
    const ready = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 200), ready.status);
    try t.expect(ready.body.get("touched").?.bool);
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(@as(u32, 0), manager.active);
}

test "cache touch: a parked model answers 503 unloaded without the engine" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var e: Engine = .{};
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const body = try handleBody(a, srv, null, @splat(0xaa));
    var manager: @import("idle_unload.zig").Manager = .{
        .gpa = t.allocator,
        .io = t.io,
        .args = .{},
        .re = undefined,
        .dir = "",
        .model_type = "",
        .idle_s = 3600,
        .last_activity_ns = 12345,
    };
    manager.parked = true;
    manager.state = .unloaded;
    srv.idle_manager = &manager;
    defer srv.idle_manager = null;
    const parked = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 503), parked.status);
    try t.expectEqualStrings("model_unloaded", code(parked.body));
    try t.expectEqual(@as(u32, 0), e.asks);
    try t.expectEqual(@as(u32, 0), manager.active);
    manager.parked = false;
    manager.state = .resident;
    const ready = try call(srv, a, .{ .body = body });
    try t.expectEqual(@as(u16, 200), ready.status);
    try t.expectEqual(@as(u32, 1), e.asks);
    try t.expectEqual(@as(u32, 0), manager.active);
}

test "cache touch: streamed include_usage final event carries the cache handle" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ticket: [32]u8 = @splat(0x7c);
    var e: Engine = .{ .ticket = ticket };
    const srv = try serve(e.engine(), null);
    defer srv.deinit();
    const body = "{\"model\":\"m\",\"prompt\":[104,105],\"max_tokens\":1,\"temperature\":0,\"stream\":true,\"stream_options\":{\"include_usage\":true}}";
    const got = try call(srv, a, .{ .path = "/v1/completions", .body = body });
    try t.expectEqual(@as(u16, 200), got.status);
    const head = std.mem.indexOf(u8, got.raw, "\r\n\r\n") orelse return error.MissingHttpHead;
    var frames = std.mem.splitSequence(u8, got.raw[head + 4 ..], "\n\n");
    var last: ?json.Value = null;
    while (frames.next()) |frame| {
        const line = std.mem.trim(u8, frame, "\r\n");
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        last = switch (try json.parse(a, line["data: ".len..])) {
            .ok => |v| v,
            .err => return error.InvalidStreamJson,
        };
    }
    const final = last orelse return error.MissingStreamEvent;
    try t.expect(final.get("usage") != null);
    try t.expectEqual(@as(usize, 0), final.get("choices").?.array.len);
    const raw_handle = final.get("cache_handle") orelse return error.MissingCacheHandle;
    try t.expect(raw_handle == .string);
    const decoded = handle.decode(&srv.cache_handle_key, null, raw_handle.string) orelse return error.BadCacheHandle;
    try t.expect(std.mem.eql(u8, &decoded, &ticket));
}
