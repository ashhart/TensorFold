//! Real HTTP auth + routing for /v1/videos: scope, key ownership and malformed shapes.
const std = @import("std");
const json = @import("json");
const server = @import("server.zig");
const auth = @import("auth.zig");
const listener = @import("listener.zig");
const posix = @import("sys").posix;
const KeyFile = @import("auth_scope_test.zig").KeyFile;
const h = @import("videos_generations_harness.zig");

const t = std.testing;

const key_text = "app[inference]: infer-a\nsecond[inference]: infer-b\nmonitor[read]: read-c\nops[admin]: admin-d\n";

const Harness = struct {
    srv: *server.Server,
    lis: listener.Listener,
    accept: std.Thread,
    stop: std.atomic.Value(bool) = .init(false),

    fn start(x: *Harness, stub: *h.Stub, keys: *auth.Store, config: server.Config) !void {
        x.srv = try server.Server.init(t.allocator, t.io, stub.engine(), stub.text.text(), config, keys);
        errdefer x.srv.deinit();
        x.lis = try listener.Listener.open(.{ .ip4 = .loopback(0) });
        errdefer x.lis.close();
        x.accept = try std.Thread.spawn(.{}, server.Server.serve, .{ x.srv, x.lis, &x.stop });
    }

    fn deinit(x: *Harness) void {
        x.stop.store(true, .release);
        x.accept.join();
        while (x.srv.open_connections.load(.acquire) > 0) std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        x.lis.close();
        x.srv.deinit();
    }

    fn exchange(x: *Harness, a: std.mem.Allocator, raw: []const u8) ![]const u8 {
        const address: std.Io.net.IpAddress = .{ .ip4 = .loopback(x.lis.port()) };
        var storage: std.Io.Threaded.PosixAddress = undefined;
        const len = std.Io.Threaded.addressToPosix(&address, &storage);
        const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (posix.errno(rc) != .SUCCESS) return error.Socket;
        const fd: posix.socket_t = @intCast(rc);
        defer _ = posix.system.close(fd);
        if (posix.errno(posix.system.connect(fd, &storage.any, len)) != .SUCCESS) return error.Connect;
        var sent: usize = 0;
        while (sent < raw.len) {
            const n = posix.system.write(fd, raw[sent..].ptr, raw.len - sent);
            if (posix.errno(n) != .SUCCESS or n == 0) return error.Write;
            sent += @intCast(n);
        }
        var out: std.ArrayList(u8) = .empty;
        var buf: [4096]u8 = undefined;
        while (true) {
            var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
            if (try posix.poll(&fds, 5000) == 0) return error.Timeout;
            const n = posix.system.read(fd, &buf, buf.len);
            if (posix.errno(n) != .SUCCESS) return error.Read;
            if (n == 0) return out.items;
            try out.appendSlice(a, buf[0..@intCast(n)]);
        }
    }

    fn ask(x: *Harness, a: std.mem.Allocator, method: []const u8, path: []const u8, key: []const u8, body: []const u8) ![]const u8 {
        const raw = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ method, path, key, body.len, body });
        return x.exchange(a, raw);
    }

    fn waitCompleted(x: *Harness, a: std.mem.Allocator, path: []const u8, key: []const u8) !void {
        const wait_started = std.Io.Clock.awake.now(t.io).toNanoseconds();
        while (std.Io.Clock.awake.now(t.io).toNanoseconds() - wait_started < 10 * std.time.ns_per_s) {
            const reply = try x.ask(a, "GET", path, key, "");
            try status(reply, 200);
            const state = (try payload(a, reply)).get("status").?.str().?;
            if (std.mem.eql(u8, state, "completed")) return;
            if (std.mem.eql(u8, state, "failed") or std.mem.eql(u8, state, "cancelled")) return error.VideoCompletionFailed;
            try std.Io.sleep(t.io, .fromMilliseconds(5), .awake);
        }
        return error.VideoCompletionTimeout;
    }
};

fn status(reply: []const u8, code: u16) !void {
    var prefix: [32]u8 = undefined;
    const want = try std.fmt.bufPrint(&prefix, "HTTP/1.1 {d} ", .{code});
    if (!std.mem.startsWith(u8, reply, want)) {
        std.debug.print("expected {d}, got: {s}\n", .{ code, reply[0..@min(reply.len, 200)] });
        return error.UnexpectedStatus;
    }
}

fn payload(a: std.mem.Allocator, reply: []const u8) !json.Value {
    const split = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return error.NoBody;
    return (try json.parse(a, reply[split + 4 ..])).ok;
}

test "videos_auth_test. inference keys own their jobs; read, foreign inference and admin cannot read them" {
    var file = try KeyFile.init(key_text);
    defer file.deinit();
    var keys: auth.Store = undefined;
    var problem: []const u8 = "";
    keys = try auth.Store.init(t.allocator, &.{}, "", file.path, false, &problem);
    defer keys.deinit();
    var stub: h.Stub = .{};
    var x: Harness = undefined;
    try x.start(&stub, &keys, h.defaults());
    defer x.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const created = try x.ask(a, "POST", "/v1/videos", "infer-a", h.body);
    try status(created, 202);
    const id = try a.dupe(u8, (try payload(a, created)).get("id").?.str().?);
    const path = try std.fmt.allocPrint(a, "/v1/videos/{s}", .{id});
    try status(try x.ask(a, "GET", path, "infer-a", ""), 200);
    try status(try x.ask(a, "GET", path, "infer-b", ""), 404);
    try status(try x.ask(a, "GET", path, "read-c", ""), 403);
    try status(try x.ask(a, "GET", path, "admin-d", ""), 404);
    try status(try x.ask(a, "POST", try std.fmt.allocPrint(a, "{s}/cancel", .{path}), "infer-b", ""), 404);
    try status(try x.ask(a, "DELETE", path, "read-c", ""), 403);
    const denied = try x.ask(a, "POST", "/v1/videos", "read-c", h.body);
    try status(denied, 403);
    try t.expect(std.mem.indexOf(u8, denied, "insufficient_scope") != null);
    const own = try x.ask(a, "POST", "/v1/videos", "admin-d", h.body);
    try status(own, 202);
    const own_id = try a.dupe(u8, (try payload(a, own)).get("id").?.str().?);
    const own_path = try std.fmt.allocPrint(a, "/v1/videos/{s}", .{own_id});
    try status(try x.ask(a, "GET", own_path, "admin-d", ""), 200);
    try status(try x.ask(a, "GET", "/v1/videos/x/models", "admin-d", ""), 404);
    try status(try x.ask(a, "GET", "/v1/videos/x/models", "infer-a", ""), 403);
    try x.waitCompleted(a, path, "infer-a");
    try x.waitCompleted(a, own_path, "admin-d");
    try t.expectEqual(@as(u32, 2), stub.calls.load(.acquire));
}
