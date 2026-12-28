//! A request body a handler leaves unread closes the connection, so its bytes never parse as a pipelined request.
const std = @import("std");
const t = std.testing;
const http = @import("http_conn.zig");
const routes = @import("routes.zig");
const server = @import("root.zig");
const late = @import("late_system_test.zig");
const myelin_opts = @import("myelin_build_options");
const Allocator = std.mem.Allocator;

const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

const pipelined = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";

/// The dispatch's outcome on a keep-alive connection: its status, whether it closes, and the bytes left unparsed.
const Outcome = struct { status: u16, close: bool, left: []const u8, wire: []const u8 };

/// One request whose `body` and a pipelined request are already buffered; `whole` runs `Server.dispatch`.
fn run(srv: *server.Server, a: Allocator, method: []const u8, path: []const u8, headers: []const http.Header, body: []const u8, whole: bool) !Outcome {
    var wire: Wire = .{ .a = a };
    const buffered = try std.mem.concat(a, u8, &.{ body, pipelined });
    var conn: http.Conn = .{ .fd = -1, .peer = "127.0.0.1", .buf = buffered, .end = buffered.len, .gpa = a, .version = "HTTP/1.1", .method = method, .path = path, .headers = try a.dupe(http.Header, headers), .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .close = false };
    if (whole) srv.dispatch(&conn, a) else routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    if (out.len < 12) return error.NoReply;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .close = conn.close, .left = conn.pending(), .wire = out };
}

fn serve(text: *late.DropLate, backend: *late.Capture) !*server.Server {
    return server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
}

fn length(a: Allocator, body: []const u8) ![]const http.Header {
    return a.dupe(http.Header, &.{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }});
}

test "security: the disabled Myelin stub closes the connection on an unread POST body" {
    if (comptime myelin_opts.enabled) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend);
    defer srv.deinit();
    const body = "{\"source\":\"x\"}";
    for ([_][]const u8{ "/v1/myelin/install", "/v1/myelin/uninstall", "/v1/myelin/check", "/v1/myelin/graph/fuse" }) |path| {
        // the stub alone, before the dispatcher's guard
        const stub = try run(srv, a, "POST", path, try length(a, body), body, false);
        try t.expectEqual(@as(u16, 404), stub.status);
        try t.expect(stub.close);
        const whole = try run(srv, a, "POST", path, try length(a, body), body, true);
        try t.expect(whole.close);
        try t.expect(std.mem.endsWith(u8, whole.left, pipelined)); // never parsed: the connection ends here
    }
}

test "security: a route that returns with its declared body unread ends the connection" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const http_body = @import("http_body.zig");
    const smuggled = "POST /v1/sessions/freeze HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}";
    const cases = [_]struct { http.Header, bool }{
        .{ .{ .name = "Content-Length", .value = "57" }, true },
        .{ .{ .name = "Transfer-Encoding", .value = "chunked" }, true },
        .{ .{ .name = "Content-Length", .value = "0" }, false },
        .{ .{ .name = "Content-Length", .value = " 00 " }, false },
        .{ .{ .name = "X-Other", .value = "1" }, false },
    };
    for (cases) |c| {
        var hdrs = [_]http.Header{c[0]};
        // a handler that answers and returns without reading: only the declared body closes the connection
        var early: http.Conn = .{ .fd = -1, .peer = "x", .buf = try a.dupe(u8, smuggled), .end = smuggled.len, .gpa = a, .version = "HTTP/1.1", .headers = &hdrs, .close = false };
        http_body.closeUnread(&early);
        try t.expectEqual(c[1], early.close);
    }
    // the same body read whole keeps the connection for the next request
    var hdrs = [_]http.Header{.{ .name = "Content-Length", .value = "2" }};
    var read: http.Conn = .{ .fd = -1, .peer = "x", .buf = try a.dupe(u8, "{}" ++ pipelined), .end = 2 + pipelined.len, .gpa = a, .version = "HTTP/1.1", .headers = &hdrs, .close = false };
    try t.expectEqualStrings("{}", (try http_body.read(&read, a, http_body.limit)).ok);
    http_body.closeUnread(&read);
    try t.expect(!read.close);
    try t.expectEqualStrings(pipelined, read.pending());
}

test "security: Server.dispatch keeps a read body's connection and leaves the next request in place" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend);
    defer srv.deinit();
    const read = try run(srv, a, "POST", "/v1/no-such-route", try length(a, "{}"), "{}", true);
    try t.expectEqual(@as(u16, 404), read.status);
    if (read.close) std.debug.print("unexpected close after a read body: {s}\n", .{read.wire});
    try t.expect(!read.close);
    try t.expectEqualStrings(pipelined, read.left);
}

test "security: body framing trims only RFC 9110 whitespace around Content-Length and Transfer-Encoding" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const http_body = @import("http_body.zig");
    for ([_]http.Header{
        .{ .name = "Content-Length", .value = "\xa02" },
        .{ .name = "Content-Length", .value = "2\x85" },
        .{ .name = "Content-Length", .value = "\x0b2" },
        .{ .name = "Transfer-Encoding", .value = "\xa0chunked" },
        .{ .name = "Transfer-Encoding", .value = "chunked\x85" },
    }) |h| {
        var hdrs = [_]http.Header{h};
        var conn: http.Conn = .{ .fd = -1, .peer = "x", .buf = try a.dupe(u8, "{}0\r\n\r\n"), .end = 7, .gpa = a, .version = "HTTP/1.1", .headers = &hdrs, .close = false };
        const got = try http_body.read(&conn, a, http_body.limit);
        try t.expect(got == .refused);
        try t.expect(conn.close);
    }
    for ([_][]const u8{ " 2", "2\t", " \t2 " }) |v| {
        var hdrs = [_]http.Header{.{ .name = "Content-Length", .value = v }};
        var conn: http.Conn = .{ .fd = -1, .peer = "x", .buf = try a.dupe(u8, "{}"), .end = 2, .gpa = a, .version = "HTTP/1.1", .headers = &hdrs, .close = false };
        const got = try http_body.read(&conn, a, http_body.limit);
        try t.expectEqualStrings("{}", got.ok);
        try t.expect(conn.body_read);
    }
}
