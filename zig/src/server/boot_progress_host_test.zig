const std = @import("std");
const boot = @import("core").boot_progress;
const early = @import("early_health.zig");
const startup_listener = @import("serve_listener.zig");
const listener = @import("listener.zig").Listener;
const auth = @import("auth.zig");
const health = @import("health_test.zig");
const Server = @import("server.zig").Server;
const posix = @import("sys").posix;
const t = std.testing;

fn exchange(a: std.mem.Allocator, endpoint: [:0]const u8, method: []const u8, path: []const u8, extra: []const u8) ![]const u8 {
    const c = @import("sys").c;
    const fd = c.socket(c.AF.UNIX, c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    defer _ = c.close(fd);
    var address: c.sockaddr.un = .{ .path = @splat(0) };
    if (endpoint.len >= address.path.len) return error.PathTooLong;
    @memcpy(address.path[0..endpoint.len], endpoint);
    if (c.connect(fd, @ptrCast(&address), @sizeOf(c.sockaddr.un)) != 0) return error.ConnectFailed;
    const request = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{s}\r\n", .{ method, path, extra });
    var sent: usize = 0;
    while (sent < request.len) {
        const n = posix.system.write(fd, request[sent..].ptr, request.len - sent);
        if (posix.errno(n) != .SUCCESS or n <= 0) return error.WriteFailed;
        sent += @intCast(n);
    }
    var out: std.ArrayList(u8) = .empty;
    var buf: [4096]u8 = undefined;
    while (true) {
        var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
        if (try posix.poll(&fds, 3000) == 0) return error.ResponseTimeout;
        const n = try posix.read(fd, &buf);
        if (n == 0) return out.items;
        try out.appendSlice(a, buf[0..n]);
    }
}

fn object(a: std.mem.Allocator, reply: []const u8) !std.json.ObjectMap {
    const at = std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return error.NoBody;
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, reply[at + 4 ..], .{})).object;
}

fn code(reply: []const u8, expected: u16) !void {
    var buf: [32]u8 = undefined;
    try t.expect(std.mem.startsWith(u8, reply, try std.fmt.bufPrint(&buf, "HTTP/1.1 {d} ", .{expected})));
}

test "boot progress socket: real early socket rejects inference then serves the unchanged ready health" {
    if (comptime @import("sys").windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const endpoint = try a.dupeSentinel(u8, try std.fs.path.join(a, &.{ dir, "boot.sock" }), 0);
    const lis = try listener.openUnix(endpoint);
    defer lis.close();
    var problem: []const u8 = "";
    var e: early.Early = .{
        .state = .{ .started_ms = early.now(t.io) },
        .listener = lis,
        .keys = try auth.Store.init(t.allocator, &.{}, "", null, false, &problem),
        .browser = .{},
        .gpa = t.allocator,
        .io = t.io,
    };
    try e.start();
    defer {
        e.handed = true;
        e.deinit();
    }
    const loading = try exchange(a, endpoint, "GET", "/health", "");
    try code(loading, 503);
    try t.expect(std.mem.indexOf(u8, loading, "Retry-After: 1\r\n") != null);
    try t.expectEqualStrings("starting", (try object(a, loading)).get("phase").?.string);
    for ([_][]const u8{ "/health?allow_loading=1", "/health?x=1&allow_loading=1", "/v1/boot/progress", "/v1/status" }) |path|
        try code(try exchange(a, endpoint, "GET", path, ""), 200);
    for ([_][]const u8{ "/health?allow_loading=10", "/health?x=allow_loading=1" }) |path|
        try code(try exchange(a, endpoint, "GET", path, ""), 503);
    for ([_][]const u8{ "/v1/chat/completions", "/v1/completions", "/v1/messages" }) |path| {
        const reply = try exchange(a, endpoint, "POST", path, "Content-Length: 999999\r\nExpect: 100-continue\r\n");
        try code(reply, 503);
        const refusal = try object(a, reply);
        if (@import("anthropic.zig").route(path)) {
            try t.expectEqualStrings("error", refusal.get("type").?.string);
            try t.expectEqualStrings("overloaded_error", refusal.get("error").?.object.get("type").?.string);
        } else try t.expectEqualStrings("model_loading", refusal.get("error").?.object.get("code").?.string);
        try t.expect(std.mem.indexOf(u8, reply, "100 Continue") == null);
    }
    var engine: health.Idle = .{};
    var text: health.Bytes = .{};
    const srv = try Server.init(t.allocator, t.io, engine.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    _ = e.state.transition(.warming_up);
    e.handoff();
    var stop: std.atomic.Value(bool) = .init(false);
    const accept = try std.Thread.spawn(.{}, Server.serve, .{ srv, lis, &stop });
    _ = e.state.transition(.ready);
    defer health.quiesce(srv, &stop, accept);
    const ready = try exchange(a, endpoint, "GET", "/health", "");
    try code(ready, 200);
    const body = try object(a, ready);
    try t.expectEqualStrings("ok", body.get("status").?.string);
    try t.expectEqualStrings("m", body.get("model").?.string);
    try t.expect(body.get("phase") == null);
    const progress = try object(a, try exchange(a, endpoint, "GET", "/v1/boot/progress", ""));
    try t.expectEqual(@as(i64, 100), progress.get("percent").?.integer);
    try t.expectEqual(@as(u32, 0), engine.submits.load(.monotonic));
}

test "boot progress socket: authentication browser admission failure and cleanup use existing boundaries" {
    if (comptime @import("sys").windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const endpoint = try a.dupeSentinel(u8, try std.fs.path.join(a, &.{ dir, "boot.sock" }), 0);
    const args: @import("cli.zig").Args = .{ .model = "m", .early_health = true, .unix_socket = endpoint, .api_key = &.{"example-key"} };
    try t.expectEqual(@as(u8, 0), try startup_listener.withListener(t.allocator, a, t.io, args, &env, checkEarlyAuth, .{ a, endpoint }));
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "boot.sock", .{}));
}

fn checkEarlyAuth(a: std.mem.Allocator, endpoint: [:0]const u8, _: ?*startup_listener.Authorized, _: *?listener, early_listener: ?*early.Early) !u8 {
    const e = early_listener orelse return error.EarlyHealthNotStarted;
    try code(try exchange(a, endpoint, "POST", "/v1/completions", ""), 401);
    try code(try exchange(a, endpoint, "POST", "/v1/completions", "Authorization: Bearer example-key\r\n"), 503);
    try code(try exchange(a, endpoint, "GET", "/v1/boot/progress", ""), 401);
    try code(try exchange(a, endpoint, "GET", "/health", "Origin: https://untrusted.example\r\n"), 403);
    try t.expect(e.state.fail(.download_failed));
    const failed = try exchange(a, endpoint, "GET", "/health?allow_loading=1", "");
    try code(failed, 503);
    try t.expectEqualStrings("download_failed", (try object(a, failed)).get("error_code").?.string);
    return 0;
}

fn mapShard(path: []const u8) !void {
    var file = try @import("core").safetensors.File.open(t.allocator, t.io, path);
    file.close(t.io);
}

test "boot progress integration: only valid planned safetensors maps report once" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = "\x02\x00\x00\x00\x00\x00\x00\x00{}";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = bytes });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model-next.safetensors", .data = bytes });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model-bad.safetensors", .data = "broken" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "extra.safetensors", .data = bytes });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    var state: boot.State = .{ .started_ms = 0 };
    boot.active.store(&state, .release);
    defer boot.active.store(null, .release);
    @import("boot_tracking.zig").loading(a, t.io, dir);
    try mapShard(path);
    try t.expectEqual(@as(u64, 1), state.snapshot(0).shards_loaded);
    try t.expectEqual(@as(u64, bytes.len), state.snapshot(0).bytes_loaded);

    try mapShard(try std.fmt.allocPrint(a, "{s}/model-next.safetensors", .{dir}));
    try t.expectEqual(@as(u64, 2), state.snapshot(0).shards_loaded);
    try mapShard(try std.fs.path.join(a, &.{ dir, "model-next.safetensors" }));
    const bad = try std.fs.path.join(a, &.{ dir, "model-bad.safetensors" });
    try t.expectError(error.BadSafetensors, mapShard(bad));
    try mapShard(try std.fs.path.join(a, &.{ dir, "extra.safetensors" }));
    try t.expectEqual(@as(u64, 2), state.snapshot(0).shards_loaded);
    try t.expectEqual(@as(u64, 2 * bytes.len), state.snapshot(0).bytes_loaded);
}

/// A listening Unix stream socket at `path`, as a parent would pass with --listen-fd.
fn boundUnix(path: [:0]const u8) !std.c.fd_t {
    const c = @import("sys").c;
    var addr: c.sockaddr.un = .{ .path = undefined };
    @memset(&addr.path, 0);
    @memcpy(addr.path[0..path.len], path);
    const fd = c.socket(c.AF.UNIX, c.SOCK.STREAM, 0);
    if (fd < 0) return error.Socket;
    errdefer _ = c.close(fd);
    if (c.bind(fd, @ptrCast(&addr), @sizeOf(c.sockaddr.un)) != 0 or c.listen(fd, 8) != 0) return error.Listen;
    return fd;
}

fn earlyOn(lis: listener, problem: *[]const u8) !early.Early {
    return .{
        .state = .{ .started_ms = early.now(t.io) },
        .listener = lis,
        .keys = try auth.Store.init(t.allocator, &.{}, "", null, false, problem),
        .browser = .{},
        .gpa = t.allocator,
        .io = t.io,
    };
}

test "boot progress socket: release closes an owned socket but keeps an inherited fd open for exec" {
    const platform = @import("sys");
    if (comptime platform.windows) return error.SkipZigTest;
    const c = platform.c;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var problem: []const u8 = "";

    // owned --unix-socket: release joins the worker, closes the fd and removes the path for the rebind
    const own_path = try a.dupeSentinel(u8, try std.fs.path.join(a, &.{ dir, "own.sock" }), 0);
    const owned = try listener.openUnix(own_path);
    var e = try earlyOn(owned, &problem);
    try e.start();
    e.release();
    try t.expect(e.thread == null);
    try t.expect(e.handed);
    try t.expect(c.fcntl(owned.fd, c.F.GETFD) < 0);
    try t.expect(c.access(own_path, c.F_OK) != 0);
    e.deinit();

    // inherited --listen-fd: stays open through release and exec; a failed exec still reaches deinit's close
    var ipath_buf: [64]u8 = undefined;
    const ipath = try std.fmt.bufPrintSentinel(&ipath_buf, "/tmp/tf-early-inherit-{d}.sock", .{c.getpid()}, 0);
    defer _ = c.unlink(ipath);
    const ifd = try boundUnix(ipath);
    defer {
        if (c.fcntl(ifd, c.F.GETFD) >= 0) _ = c.close(ifd);
    }
    const inherited = try listener.inherit(ifd);
    var e2 = try earlyOn(inherited, &problem);
    try e2.start();
    e2.release();
    try t.expect(e2.thread == null);
    try t.expect(!e2.handed);
    try t.expect(c.fcntl(ifd, c.F.GETFD) >= 0);
    inherited.keepAcrossExec();
    const flags = c.fcntl(ifd, c.F.GETFD);
    try t.expect(flags >= 0);
    try t.expect(flags & c.FD_CLOEXEC == 0);
    e2.deinit();
    try t.expect(c.fcntl(ifd, c.F.GETFD) < 0);
}

test {
    _ = boot;
    _ = @import("boot_progress_protocol_test.zig");
    _ = @import("boot_shutdown_test.zig");
    _ = @import("boot_handoff_test.zig");
    _ = @import("boot_shutdown_socket_test.zig");
}

fn rawClient(endpoint: [:0]const u8) !std.c.fd_t {
    const c = @import("sys").c;
    const fd = c.socket(c.AF.UNIX, c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = c.close(fd);
    var address: c.sockaddr.un = .{ .path = @splat(0) };
    if (endpoint.len >= address.path.len) return error.PathTooLong;
    @memcpy(address.path[0..endpoint.len], endpoint);
    if (c.connect(fd, @ptrCast(&address), @sizeOf(c.sockaddr.un)) != 0) return error.ConnectFailed;
    return fd;
}

test "boot progress socket: an outstanding early read cannot outlive handoff and restart reuses the path" {
    const platform = @import("sys");
    if (comptime platform.windows) return error.SkipZigTest;
    const c = platform.c;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const endpoint = try a.dupeSentinel(u8, try std.fs.path.join(a, &.{ dir, "boot.sock" }), 0);
    const lis = try listener.openUnix(endpoint);
    var closed = false;
    defer if (!closed) lis.close();
    var problem: []const u8 = "";
    var e = try earlyOn(lis, &problem);
    try e.start();
    defer {
        e.handed = true;
        e.deinit();
    }
    const fd = try rawClient(endpoint);
    var fd_closed = false;
    defer if (!fd_closed) {
        _ = c.close(fd);
    };
    const partial = "GET /health HTTP/1.1\r\nHost: localhost\r\n";
    var sent: usize = 0;
    while (sent < partial.len) {
        const n = posix.system.write(fd, partial[sent..].ptr, partial.len - sent);
        if (posix.errno(n) != .SUCCESS or n <= 0) return error.WriteFailed;
        sent += @intCast(n);
    }
    const Watch = struct {
        var socket_fd: c_int = -1;
        var done: std.atomic.Value(bool) = .init(false);
        fn run() void {
            var waited: u32 = 0;
            while (!done.load(.acquire) and waited < 3000) : (waited += 10) std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch break;
            if (!done.load(.acquire)) _ = c.close(socket_fd);
        }
    };
    Watch.socket_fd = fd;
    Watch.done.store(false, .release);
    const watchdog = try std.Thread.spawn(.{}, Watch.run, .{});
    const started = std.Io.Clock.awake.now(t.io);
    e.handoff();
    Watch.done.store(true, .release);
    watchdog.join();
    try t.expect(started.durationTo(std.Io.Clock.awake.now(t.io)).toNanoseconds() < 3 * std.time.ns_per_s);
    var engine: health.Idle = .{};
    var text: health.Bytes = .{};
    const srv = try Server.init(t.allocator, t.io, engine.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    var stop: std.atomic.Value(bool) = .init(false);
    const accept = try std.Thread.spawn(.{}, Server.serve, .{ srv, lis, &stop });
    var quiesced = false;
    defer if (!quiesced) health.quiesce(srv, &stop, accept);
    _ = e.state.transition(.ready);
    const ready = try exchange(a, endpoint, "GET", "/health", "");
    try code(ready, 200);
    try t.expectEqualStrings("ok", (try object(a, ready)).get("status").?.string);
    _ = c.close(fd);
    fd_closed = true;
    health.quiesce(srv, &stop, accept);
    quiesced = true;
    lis.close();
    closed = true;
    try t.expect(c.access(endpoint.ptr, c.F_OK) != 0);
    const restarted = try listener.openUnix(endpoint);
    restarted.close();
    try t.expect(c.access(endpoint.ptr, c.F_OK) != 0);
}

test "boot progress socket: old owned cleanup leaves a replacement path and closes its descriptor once" {
    const platform = @import("sys");
    if (comptime platform.windows) return error.SkipZigTest;
    const c = platform.c;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const endpoint = try a.dupeSentinel(u8, try std.fs.path.join(a, &.{ dir, "old.sock" }), 0);
    const old = try listener.openUnix(endpoint);
    var problem: []const u8 = "";
    var e = try earlyOn(old, &problem);
    try t.expectEqual(@as(c_int, 0), c.unlink(endpoint.ptr));
    const replacement = try listener.openUnix(endpoint);
    var rep_closed = false;
    defer if (!rep_closed) replacement.close();
    e.deinit();
    try t.expect(c.fcntl(old.fd, c.F.GETFD) < 0);
    try t.expectEqual(@as(c_int, 0), c.access(endpoint.ptr, c.F_OK));
    replacement.close();
    rep_closed = true;
    try t.expect(c.access(endpoint.ptr, c.F_OK) != 0);
}

test "boot progress socket: a pending stop survives handoff and removes the owned path once" {
    const platform = @import("sys");
    if (comptime platform.windows) return error.SkipZigTest;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    defer @import("stop_signals.zig").reset();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const endpoint = try a.dupeSentinel(u8, try std.fs.path.join(a, &.{ dir, "stop.sock" }), 0);
    var problem: []const u8 = "";
    const lis = try listener.openUnix(endpoint);
    var e = try earlyOn(lis, &problem);
    defer {
        e.handed = true;
        e.deinit();
    }
    const Fixture = struct {
        var pending = false;
        fn listening(_: u16) void {
            const signals = @import("stop_signals.zig");
            pending = signals.stopping() and signals.count.load(.acquire) == 1;
            _ = std.c.raise(.INT);
        }
        fn run(early_ptr: *early.Early) !u8 {
            try early_ptr.start();
            @import("startup_stop.zig").serving.store(true, .release);
            try t.expectEqual(@as(c_int, 0), std.c.raise(.TERM));
            var engine: health.Idle = .{};
            var text: health.Bytes = .{};
            return @import("serve.zig").run(t.allocator, t.io, .{ .host = "127.0.0.1", .port = 0 }, .{
                .early = early_ptr,
                .engine = engine.engine(),
                .text = text.text(),
                .served = "m",
                .listener = early_ptr.listener,
                .on_listen = listening,
            });
        }
    };
    Fixture.pending = false;
    try t.expectEqual(@as(u8, 0), try @import("startup_stop.zig").run(t.io, Fixture.run, .{&e}));
    try t.expect(Fixture.pending);
    try t.expect(e.handed and e.thread == null);
    try t.expectEqual(@as(u32, 2), @import("stop_signals.zig").count.load(.acquire));
    try t.expect(platform.c.access(endpoint.ptr, platform.c.F_OK) != 0);
}
