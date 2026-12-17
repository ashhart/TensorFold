const std = @import("std");
const boot = @import("core").boot_progress;
const Early = @import("early_health.zig").Early;
const Conn = @import("http_conn.zig").Conn;
const auth = @import("auth.zig");
const health = @import("health_test.zig");
const Server = @import("server.zig").Server;
const t = std.testing;

const Wire = struct {
    request: []const u8,
    out: std.Io.Writer.Allocating,
    at: usize = 0,

    fn now(_: *anyopaque) i64 {
        return 0;
    }
    fn read(ctx: *anyopaque, buffer: []u8, _: i32) @import("http_conn.zig").IoError!usize {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        const n = @min(buffer.len, w.request.len - w.at);
        @memcpy(buffer[0..n], w.request[w.at..][0..n]);
        w.at += n;
        return n;
    }
    fn write(ctx: *anyopaque, data: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.out.writer.writeAll(data) catch return error.Closed;
    }
};

fn ask(a: std.mem.Allocator, e: *Early, srv: ?*Server, request: []const u8) ![]const u8 {
    var wire: Wire = .{ .request = request, .out = .init(t.allocator) };
    defer wire.out.deinit();
    var conn = try Conn.init(t.allocator, -1, "startup-test");
    defer conn.deinit();
    conn.quiet_log = true;
    conn.read_hooks = .{ .ctx = &wire, .now = Wire.now, .read = Wire.read };
    conn.write_hooks = .{ .ctx = &wire, .write = Wire.write };
    try t.expectEqual(.ready, try conn.readRequest(a, false));
    if (srv) |server| server.dispatch(&conn, a) else e.handle(&conn, a);
    return a.dupe(u8, wire.out.written());
}

fn get(a: std.mem.Allocator, path: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "GET {s} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", .{path});
}

fn object(a: std.mem.Allocator, reply: []const u8) !std.json.ObjectMap {
    const at = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return error.NoBody;
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, reply[at + 4 ..], .{})).object;
}

test "boot progress protocol: loading to ready retains the existing health payload" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var e: Early = .{ .state = .{ .started_ms = 0 }, .listener = undefined, .keys = try auth.Store.init(t.allocator, &.{}, "", null, false, &problem), .browser = .{}, .gpa = t.allocator, .io = t.io };
    defer e.keys.deinit();
    const loading = try ask(a, &e, null, try get(a, "/health"));
    try t.expect(std.mem.startsWith(u8, loading, "HTTP/1.1 503 Service Unavailable\r\n"));
    try t.expect(std.mem.indexOf(u8, loading, "Retry-After: 1\r\n") != null);
    try t.expect(!(try object(a, loading)).get("ready").?.bool);
    e.state.totals(40, 400);
    e.state.shards_loaded.store(12, .monotonic);
    e.state.bytes_loaded.store(120, .monotonic);
    _ = e.state.transition(.loading_shards);
    for ([_][]const u8{ "/health?allow_loading=1", "/health?x=1&allow_loading=1", "/v1/status", "/v1/boot/progress" }) |path| {
        const reply = try ask(a, &e, null, try get(a, path));
        try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 200 OK\r\n"));
        try t.expectEqual(@as(i64, 30), (try object(a, reply)).get("percent").?.integer);
    }
    for ([_][]const u8{ "/health?allow_loading=10", "/health?x=allow_loading=1" }) |path|
        try t.expect(std.mem.startsWith(u8, try ask(a, &e, null, try get(a, path)), "HTTP/1.1 503 "));
    for ([_][]const u8{ "/v1/chat/completions", "/v1/completions", "/v1/messages" }) |path| {
        const request = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999\r\nExpect: 100-continue\r\n\r\n", .{path});
        const reply = try ask(a, &e, null, request);
        try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 503 "));
        try t.expect(std.mem.indexOf(u8, reply, "100 Continue") == null);
        const refusal = try object(a, reply);
        if (@import("anthropic.zig").route(path)) {
            try t.expectEqualStrings("error", refusal.get("type").?.string);
            try t.expectEqualStrings("overloaded_error", refusal.get("error").?.object.get("type").?.string);
        } else try t.expectEqualStrings("model_loading", refusal.get("error").?.object.get("code").?.string);
    }
    var engine: health.Idle = .{};
    var text: health.Bytes = .{};
    const srv = try Server.init(t.allocator, t.io, engine.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    try t.expect(std.mem.startsWith(u8, try ask(a, &e, srv, try get(a, "/v1/status")), "HTTP/1.1 404 "));
    boot.active.store(&e.state, .release);
    defer boot.active.store(null, .release);
    _ = e.state.transition(.ready);
    const ready = try ask(a, &e, srv, try get(a, "/health"));
    try t.expect(std.mem.startsWith(u8, ready, "HTTP/1.1 200 OK\r\n"));
    try t.expectEqualStrings("m", (try object(a, ready)).get("model").?.string);
    try t.expect((try object(a, ready)).get("phase") == null);
    const progress = try object(a, try ask(a, &e, srv, try get(a, "/v1/boot/progress")));
    try t.expect(progress.get("ready").?.bool);
    try t.expectEqual(@as(i64, 100), progress.get("percent").?.integer);
    try t.expectEqual(@as(u32, 0), engine.submits.load(.monotonic));
}

test "boot progress protocol: failed state auth and browser admission precede progress" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var e: Early = .{ .state = .{ .started_ms = 0 }, .listener = undefined, .keys = try auth.Store.init(t.allocator, &.{"example-key"}, "", null, false, &problem), .browser = .{}, .gpa = t.allocator, .io = t.io };
    defer e.keys.deinit();
    try t.expect(std.mem.startsWith(u8, try ask(a, &e, null, try get(a, "/v1/status")), "HTTP/1.1 401 "));
    try t.expect(std.mem.startsWith(u8, try ask(a, &e, null, "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://untrusted.example\r\n\r\n"), "HTTP/1.1 403 "));
    try t.expect(e.state.fail(.download_failed));
    const reply = try ask(a, &e, null, try get(a, "/health?allow_loading=1"));
    try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 503 "));
    try t.expectEqualStrings("download_failed", (try object(a, reply)).get("error_code").?.string);
    try t.expect(std.mem.indexOf(u8, reply, "example-key") == null);
    var discard: std.Io.Writer.Discarding = .init(&.{});
    var status: @import("checkpoint_cli").pull.Progress = .{ .writer = &discard.writer, .observe = @import("boot_tracking.zig").download };
    var download: boot.State = .{ .started_ms = 0 };
    _ = download.transition(.downloading);
    boot.active.store(&download, .release);
    defer boot.active.store(null, .release);
    status.update(17, 100, 0);
    try t.expectEqual(@as(u64, 17), download.snapshot(0).bytes_loaded);
    _ = download.transition(.loading_shards);
    download.totals(1, 10);
    try t.expectEqual(@as(u64, 0), download.snapshot(0).bytes_loaded);
    try t.expectEqual(@as(u64, 10), download.snapshot(0).bytes_total);
}

test "boot progress protocol: the CLI requires an explicit opt-in" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const cli = @import("cli.zig");
    var usage: cli.Usage = .{};
    try t.expect(!(try cli.parse(arena.allocator(), &.{"checkpoint"}, &usage)).early_health);
    try t.expect((try cli.parse(arena.allocator(), &.{ "checkpoint", "--early-health" }, &usage)).early_health);
}

test "boot progress protocol: startup refusals retain route-specific envelopes and numeric progress" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var e: Early = .{ .state = .{ .started_ms = 0 }, .listener = undefined, .keys = try auth.Store.init(t.allocator, &.{}, "", null, false, &problem), .browser = .{}, .gpa = t.allocator, .io = t.io };
    defer e.keys.deinit();
    _ = e.state.transition(.loading_shards);
    e.state.totals(4, 100);
    e.state.bytes_loaded.store(25, .monotonic);
    for ([_]bool{ false, true }) |failed| {
        if (failed) _ = e.state.fail(.startup_failed);
        for ([_][]const u8{ "/v1/messages", "/messages", "/v1/messages/count_tokens", "/messages/count_tokens", "/messages?beta=1", "/v1/chat/completions", "/v1/completions", "/v1/responses" }) |path| {
            const request = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999\r\nExpect: 100-continue\r\n\r\n", .{path});
            const reply = try ask(a, &e, null, request);
            try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 503 "));
            try t.expect(std.mem.indexOf(u8, reply, "Retry-After: 1\r\n") != null);
            try t.expect(std.mem.indexOf(u8, reply, "100 Continue") == null);
            const body = try object(a, reply);
            const err = body.get("error").?.object;
            try t.expectEqual(@as(i64, 25), err.get("percent").?.integer);
            try t.expect(std.mem.indexOf(u8, err.get("message").?.string, "25%") != null);
            if (@import("anthropic.zig").route(path)) {
                try t.expect(body.get("type") != null);
                try t.expectEqualStrings("error", body.get("type").?.string);
                try t.expectEqualStrings("overloaded_error", err.get("type").?.string);
                try t.expect(err.get("code") == null);
                try t.expect(err.get("param") == null);
            } else {
                try t.expect(body.get("type") == null);
                try t.expectEqualStrings("server_error", err.get("type").?.string);
                try t.expectEqualStrings(if (failed) "model_load_failed" else "model_loading", err.get("code").?.string);
                try t.expectEqual(.null, err.get("param").?);
            }
        }
    }
}
