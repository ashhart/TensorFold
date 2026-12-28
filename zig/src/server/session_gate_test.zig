//! Session routes: off by default and under --confidential, listed [admin] only, confined names, bounded floats.
const std = @import("std");
const t = std.testing;
const http = @import("http_conn.zig");
const routes = @import("routes.zig");
const scope = @import("auth_scope.zig");
const server = @import("root.zig");
const late = @import("late_system_test.zig");
const Allocator = std.mem.Allocator;

const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

const Reply = struct { status: u16, body: []const u8, close: bool };
const Key = struct { label: []const u8, scopes: scope.Scopes };

fn post(srv: *server.Server, a: Allocator, path: []const u8, body: []const u8, key: ?Key) !Reply {
    var wire: Wire = .{ .a = a };
    const buf = try a.dupe(u8, body);
    var hdrs = [_]http.Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }};
    var conn: http.Conn = .{ .fd = -1, .peer = "127.0.0.1", .buf = buf, .end = buf.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = path, .headers = &hdrs, .write_hooks = .{ .ctx = &wire, .write = Wire.write }, .close = false };
    if (key) |k| {
        conn.auth_enabled = true;
        conn.key_label = k.label;
        conn.key_scopes = k.scopes;
    }
    routes.dispatch(srv, &conn, a);
    const out = wire.bytes.items;
    if (out.len < 12) return error.NoReply;
    const split = std.mem.indexOf(u8, out, "\r\n\r\n") orelse out.len;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[@min(split + 4, out.len)..], .close = conn.close };
}

fn serve(text: *late.DropLate, backend: *late.Capture, dir: ?[]const u8) !*server.Server {
    const srv = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    srv.config.session_dir = dir;
    srv.config.model_dir = "/nonexistent-tf-model/m.gguf"; // passes the GGUF check; never opened by these requests
    return srv;
}

const ops = [_][]const u8{ "freeze", "thaw", "fork", "resume", "control", "verify" };

fn route(a: Allocator, op: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "/v1/sessions/{s}", .{op});
}

test "security: session routes are 404 without --session-dir and under --confidential" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend, null);
    defer srv.deinit();
    for (ops) |op| {
        const got = try post(srv, a, try route(a, op), "{\"name\":\"s1\",\"prompt\":\"hi\"}", null);
        try t.expectEqual(@as(u16, 404), got.status);
        try t.expect(got.close);
    }
    srv.config.session_dir = "/nonexistent-tf-session-dir";
    srv.config.confidential = true;
    for (ops) |op| {
        const got = try post(srv, a, try route(a, op), "{\"name\":\"s1\"}", null);
        try t.expectEqual(@as(u16, 404), got.status);
    }
}

test "security: session state routes refuse an unscoped key and every non-admin scope" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend, "/nonexistent-tf-session-dir");
    defer srv.deinit();
    for (ops[0..5]) |op| {
        for ([_]Key{
            .{ .label = "plain", .scopes = scope.full },
            .{ .label = "app", .scopes = .{ .inference = true, .listed = true } },
            .{ .label = "sw", .scopes = .{ .switching = true, .read = true, .listed = true } },
        }) |k| {
            const got = try post(srv, a, try route(a, op), "{\"name\":\"s1\"}", k);
            try t.expectEqual(@as(u16, 403), got.status);
            try t.expect(std.mem.indexOf(u8, got.body, "insufficient_scope") != null);
        }
        // a listed admin key passes the scope check and reaches the route's own validation
        const ok = try post(srv, a, try route(a, op), "{\"name\":\"../x\"}", .{ .label = "ops", .scopes = .{ .admin = true, .listed = true } });
        try t.expect(ok.status != 403);
    }
}

test "security: session requests name files under --session-dir and never a client path, model or key" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend, dir);
    defer srv.deinit();
    for ([_][]const u8{ "freeze", "thaw", "fork", "resume" }) |op| {
        for ([_][]const u8{ "../etc", "a/b", "a\\\\b", ".hidden", "", "a\\u0000b", "x.tfsnap" }) |bad| {
            const body = try std.fmt.allocPrint(a, "{{\"name\":\"{s}\",\"prompt\":\"p\",\"branches\":[\"b\"]}}", .{bad});
            const got = try post(srv, a, try route(a, op), body, null);
            try t.expectEqual(@as(u16, 400), got.status);
            try t.expect(std.mem.indexOf(u8, got.body, "invalid_name") != null);
        }
    }
    for ([_][]const u8{ "model_path", "key_path", "tfsnap_path", "receipt_path" }) |field| {
        for (ops) |op| {
            const body = try std.fmt.allocPrint(a, "{{\"name\":\"s1\",\"{s}\":\"/tmp/x.gguf\"}}", .{field});
            const got = try post(srv, a, try route(a, op), body, null);
            try t.expectEqual(@as(u16, 400), got.status);
            try t.expect(std.mem.indexOf(u8, got.body, "field_not_allowed") != null);
        }
    }
    const missing = try post(srv, a, "/v1/sessions/thaw", "{\"name\":\"nosuch\"}", null);
    try t.expectEqual(@as(u16, 404), missing.status);
    try t.expect(std.mem.indexOf(u8, missing.body, "session_not_found") != null);
    const bad_receipt = try post(srv, a, "/v1/sessions/verify", "{\"receipt_name\":\"../r\"}", null);
    try t.expectEqual(@as(u16, 400), bad_receipt.status);
}

test "security: an out-of-range freeze_ms is a 400, never a panicking cast" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend, dir);
    defer srv.deinit();
    for ([_][]const u8{ "1e300", "-5", "18446744073709551.616", "\"7\"" }) |ms| {
        const thaw = try post(srv, a, "/v1/sessions/thaw", try std.fmt.allocPrint(a, "{{\"name\":\"s1\",\"freeze_ms\":{s}}}", .{ms}), null);
        try t.expectEqual(@as(u16, 400), thaw.status);
        try t.expect(std.mem.indexOf(u8, thaw.body, "invalid_freeze_ms") != null);
        const fork = try post(srv, a, "/v1/sessions/fork", try std.fmt.allocPrint(a, "{{\"name\":\"s1\",\"branches\":[\"b\"],\"freeze_ms\":{s}}}", .{ms}), null);
        try t.expectEqual(@as(u16, 400), fork.status);
        try t.expect(std.mem.indexOf(u8, fork.body, "invalid_freeze_ms") != null);
    }
}

test "security: /v1/sessions/control takes an admission slot like any inference request" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: late.DropLate = .{};
    var backend: late.Capture = .{};
    defer t.allocator.free(backend.prompt);
    const srv = try serve(&text, &backend, "/nonexistent-tf-session-dir");
    defer srv.deinit();
    srv.config.admission = .{ .max_inflight = 1 };
    var held = switch (srv.admission.acquire(srv.io, srv.config.admission, null)) {
        .accepted => |lease| lease,
        .rejected => return error.TestUnexpectedRefusal,
    };
    const full = try post(srv, a, "/v1/sessions/control", "{\"prompt\":\"p\",\"layer\":0}", null);
    try t.expectEqual(@as(u16, 429), full.status);
    try t.expect(full.close);
    held.release();
    srv.draining.store(true, .seq_cst);
    const drained = try post(srv, a, "/v1/sessions/control", "{\"prompt\":\"p\",\"layer\":0}", null);
    try t.expectEqual(@as(u16, 503), drained.status);
}

test "security: --session-dir is off by default, parsed as a path, and refused under --confidential" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cli = @import("cli.zig");
    var u: cli.Usage = .{};
    try t.expect((try cli.parse(a, &.{"m"}, &u)).session_dir == null);
    const on = try cli.parse(a, &.{ "m", "--session-dir", "/var/lib/tensorfold/sessions" }, &u);
    try t.expectEqualStrings("/var/lib/tensorfold/sessions", on.session_dir.?);
    try t.expectEqualStrings("--session-dir", @import("confidential.zig").kept(.{ .confidential = true, .session_dir = "/var/lib/tensorfold/sessions" }).?);
    try t.expect(@import("confidential.zig").kept(.{}) == null);
}
