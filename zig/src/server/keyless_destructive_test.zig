//! Keyless servers: routes that delete or rewrite stored state answer only a direct loopback caller, as the flush does.
const std = @import("std");
const t = std.testing;
const auth = @import("auth.zig");
const scope = @import("auth_scope.zig");
const http = @import("http_conn.zig");
const routes = @import("routes.zig");
const server = @import("root.zig");
const late = @import("late_system_test.zig");
const Allocator = std.mem.Allocator;

/// The bytes a route writes, in place of a socket.
const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

const Caller = struct { peer: []const u8, relayed: bool = false, key: ?[]const u8 = null };

/// One request through the dispatcher, as the connection thread hands it over after the key gate.
fn call(srv: *server.Server, a: Allocator, method: []const u8, path: []const u8, c: Caller) !struct { status: u16, loopback_only: bool } {
    var wire: Wire = .{ .a = a };
    const body = try a.dupe(u8, "{}");
    var with_proxy = [_]http.Header{ .{ .name = "Content-Length", .value = "2" }, .{ .name = "X-Forwarded-For", .value = "10.9.9.9" } };
    const headers: []http.Header = if (c.relayed) &with_proxy else with_proxy[0..1];
    var conn: http.Conn = .{ .fd = -1, .peer = c.peer, .buf = body, .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = method, .path = path, .headers = headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .close = false, .key_label = c.key, .key_scopes = scope.full };
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    if (out.len < 12) return error.NoReply;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .loopback_only = std.mem.indexOf(u8, out, "loopback_only") != null };
}

const destructive = [_][2][]const u8{
    .{ "DELETE", "/v1/imprint" },
    .{ "POST", "/v1/imprint/forget" },
    .{ "DELETE", "/v1/slide/graph" },
    .{ "DELETE", "/v1/slide/facts" },
    .{ "DELETE", "/v1/slide/fact/3" },
    .{ "DELETE", "/v1/recall" },
    .{ "DELETE", "/v1/voices/nobody" },
    .{ "POST", "/v1/slide/consolidate" },
    .{ "POST", "/v1/sessions/resume" },
};

fn serve(text: *late.DropLate, backend: *late.Capture, keys: ?*auth.Store) !*server.Server {
    const srv = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, keys);
    srv.config.voice.manage = true; // after start: managing voices needs a speech model to open
    srv.config.session_dir = "/nonexistent-tf-session-dir"; // the /v1/sessions routes answer only with --session-dir
    return srv;
}

test "security: without API keys, each route that wipes stored state refuses a remote or relayed caller by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend, null);
    defer srv.deinit();
    for (destructive) |r| {
        for ([_]Caller{ .{ .peer = "10.1.2.3" }, .{ .peer = "2001:db8::1" }, .{ .peer = "127.0.0.1", .relayed = true } }) |c| {
            const got = try call(srv, a, r[0], r[1], c);
            if (got.status != 403 or !got.loopback_only) {
                std.debug.print("{s} {s} from {s}: {d}\n", .{ r[0], r[1], c.peer, got.status });
                return error.TestDestructiveRouteAnswered; // main: the route ran for anyone who reached the port
            }
        }
        // a direct loopback caller still reaches the route's own answer
        const local = try call(srv, a, r[0], r[1], .{ .peer = "127.0.0.1" });
        try t.expect(!local.loopback_only);
    }
    // a client's own stored response is not an admin wipe: its DELETE answers as before
    const own = try call(srv, a, "DELETE", "/v1/responses/resp_none", .{ .peer = "10.1.2.3" });
    try t.expect(!own.loopback_only);
}

test "security: with API keys, the same routes keep their scope rules from any address" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{"sk-wipe-test"}, "", null, false, &problem);
    defer keys.deinit();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend, &keys);
    defer srv.deinit();
    for (destructive) |r| {
        const got = try call(srv, a, r[0], r[1], .{ .peer = "10.1.2.3", .key = "cli-1" });
        try t.expect(!got.loopback_only);
    }
}

test "security: POST /v1/sessions/resume enforces admin gate at auth_gate and handler" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var file = try @import("auth_scope_test.zig").KeyFile.init(
        "app[inference]: infer-sec\nmon[read]: read-sec\nops[admin]: admin-sec\n",
    );
    defer file.deinit();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{}, "", file.path, false, &problem);
    defer keys.deinit();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend, &keys);
    defer srv.deinit();
    // Handler defense-in-depth refuses non-admin scopes, unscoped keys and unauthenticated callers past middleware.
    for ([_]struct { scopes: scope.Scopes, label: ?[]const u8 }{
        .{ .scopes = .{ .inference = true, .listed = true }, .label = "app" },
        .{ .scopes = .{ .read = true, .listed = true }, .label = "mon" },
        .{ .scopes = scope.full, .label = null },
        .{ .scopes = scope.full, .label = "plain" },
    }) |case| {
        var wire: Wire = .{ .a = a };
        const body = try a.dupe(u8, "{}");
        var hdrs = [_]http.Header{.{ .name = "Content-Length", .value = "2" }};
        var conn: http.Conn = .{
            .fd = -1,
            .peer = "127.0.0.1",
            .buf = body,
            .end = body.len,
            .gpa = a,
            .version = "HTTP/1.1",
            .method = "POST",
            .path = "/v1/sessions/resume",
            .headers = &hdrs,
            .write_hooks = .{ .ctx = &wire, .write = Wire.write },
            .close = false,
            .auth_enabled = true,
            .key_label = case.label,
            .key_scopes = case.scopes,
        };
        routes.dispatch(srv, &conn, a);
        try t.expect(std.mem.startsWith(u8, wire.bytes.items, "HTTP/1.1 403 "));
        try t.expect(std.mem.indexOf(u8, wire.bytes.items, "insufficient_scope") != null);
    }
    // auth_gate blocks unauthenticated (401) and non-admin keys (403) before dispatch, and admits admin.
    const auth_gate = @import("auth_gate.zig");
    for ([_]struct { hdr: ?[]const u8, code: []const u8 }{
        .{ .hdr = null, .code = "HTTP/1.1 401 " },
        .{ .hdr = "Bearer infer-sec", .code = "HTTP/1.1 403 " },
        .{ .hdr = "Bearer read-sec", .code = "HTTP/1.1 403 " },
    }) |case| {
        var wire: Wire = .{ .a = a };
        var hdrs_buf: [1]http.Header = undefined;
        const hdrs: []http.Header = if (case.hdr) |h| blk: {
            hdrs_buf[0] = .{ .name = "Authorization", .value = h };
            break :blk hdrs_buf[0..1];
        } else &.{};
        var conn: http.Conn = .{
            .fd = -1,
            .peer = "127.0.0.1",
            .buf = &.{},
            .gpa = a,
            .version = "HTTP/1.1",
            .method = "POST",
            .path = "/v1/sessions/resume",
            .headers = hdrs,
            .write_hooks = .{ .ctx = &wire, .write = Wire.write },
            .close = false,
        };
        try t.expect(!auth_gate.admit(&keys, &conn, a));
        try t.expect(std.mem.startsWith(u8, wire.bytes.items, case.code));
    }
    var wire_ok: Wire = .{ .a = a };
    const body_ok = try a.dupe(u8, "{}");
    var admin_hdrs = [_]http.Header{
        .{ .name = "Authorization", .value = "Bearer admin-sec" },
        .{ .name = "Content-Length", .value = "2" },
    };
    var conn_ok: http.Conn = .{
        .fd = -1,
        .peer = "127.0.0.1",
        .buf = body_ok,
        .end = body_ok.len,
        .gpa = a,
        .version = "HTTP/1.1",
        .method = "POST",
        .path = "/v1/sessions/resume",
        .headers = &admin_hdrs,
        .write_hooks = .{ .ctx = &wire_ok, .write = Wire.write },
        .close = false,
        .auth_enabled = true,
    };
    try t.expect(auth_gate.admit(&keys, &conn_ok, a));
    routes.dispatch(srv, &conn_ok, a);
    try t.expect(std.mem.startsWith(u8, wire_ok.bytes.items, "HTTP/1.1 400 "));
}
