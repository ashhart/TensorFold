const std = @import("std");
const api = @import("engine_api");
const platform = @import("sys");
const health = @import("health_test.zig");
const cli = @import("cli.zig");
const serve = @import("serve.zig");
const early_health = @import("early_health.zig");
const startup = @import("serve_listener.zig");
const Listener = @import("listener.zig").Listener;
const signals = @import("stop_signals.zig");
const posix = platform.posix;
const t = std.testing;
const health_request = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";

extern "kernel32" fn GetHandleInformation(handle: std.os.windows.HANDLE, flags: *u32) callconv(.winapi) c_int;

fn loopback(port: u16) std.Io.net.IpAddress {
    return .{ .ip4 = .loopback(port) };
}

fn tcpSocket() !posix.socket_t {
    const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
    return @intCast(rc);
}

fn expectReusableBindConflict(address: std.Io.net.IpAddress) !void {
    const fd = try tcpSocket();
    defer _ = posix.system.close(fd);
    const one: c_int = 1;
    const reuse = if (platform.windows) 0x0004 else posix.SO.REUSEADDR; // Winsock's raw SO_REUSEADDR.
    try posix.setsockopt(fd, posix.SOL.SOCKET, reuse, std.mem.asBytes(&one));
    var storage: std.Io.Threaded.PosixAddress = undefined;
    const len = std.Io.Threaded.addressToPosix(&address, &storage);
    const status = posix.errno(posix.system.bind(fd, &storage.any, len));
    // Winsock can report WSAEACCES for an attempted reuse of an exclusive binding.
    try t.expect(status == .ADDRINUSE or (platform.windows and status == .ACCES));
}

fn connectTcp(port: u16) !posix.socket_t {
    const address = loopback(port);
    var storage: std.Io.Threaded.PosixAddress = undefined;
    const len = std.Io.Threaded.addressToPosix(&address, &storage);
    const fd = try tcpSocket();
    errdefer _ = posix.system.close(fd);
    try checkConnect(posix.errno(posix.system.connect(fd, &storage.any, len)));
    return fd;
}

fn connectUnix(path: []const u8) !posix.socket_t {
    if (comptime platform.windows) return error.Unsupported;
    const c = platform.c;
    var address: c.sockaddr.un = .{ .path = @splat(0) };
    @memcpy(address.path[0..path.len], path);
    const fd = c.socket(c.AF.UNIX, c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = c.close(fd);
    try checkConnect(posix.errno(c.connect(fd, @ptrCast(&address), @sizeOf(c.sockaddr.un))));
    return fd;
}

fn checkConnect(status: posix.E) !void {
    switch (status) {
        .SUCCESS => {},
        .CONNREFUSED => return error.ConnectionRefused,
        else => return error.ConnectFailed,
    }
}

const LoadProbe = enum { refused, connected, health };

fn expectDuringLoad(connection: anyerror!posix.socket_t, probe: LoadProbe) !void {
    defer if (connection) |fd| {
        _ = posix.system.close(fd);
    } else |_| {};
    if (probe == .refused) return t.expectError(error.ConnectionRefused, connection);
    const fd = try connection;
    if (probe == .connected) return;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const reply = try health.exchangeConnected(arena.allocator(), fd, health_request);
    try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 503 "));
}

const Loader = struct {
    args: cli.Args,
    entered: bool = false,
    fail: bool = false,
    probe_early_health: bool = false,
    port: u16 = 0,
    fd: ?platform.posix.socket_t = null,
    client: ?std.Thread = null,
    ready_port: u16 = 0,
    client_result: anyerror!void = {},
    sentinel: ?c_int = null,
    close_result: anyerror!void = {},

    var active: ?*Loader = null;

    fn run(self: *Loader) !u8 {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        var env = std.process.Environ.Map.init(t.allocator);
        defer env.deinit();
        active = self;
        defer active = null;
        defer signals.reset();
        return startup.withListener(t.allocator, arena.allocator(), t.io, self.args, &env, load, .{self});
    }

    fn load(self: *Loader, authorized: ?*startup.Authorized, held: *?Listener, early: ?*early_health.Early) !u8 {
        self.entered = true;
        if (self.args.check_request != null) {
            try t.expect(authorized == null and held.* == null and early == null);
        } else {
            try t.expectEqual(self.args.early_health, early != null);
            const listener = if (early) |e| e.listener else held.* orelse return error.ListenerNotReserved;
            try expectCloseOnExec(listener);
            self.port = listener.port();
            self.fd = listener.fd;
            const probe: LoadProbe = if (early == null) .refused else if (self.probe_early_health) .health else .connected;
            if (listener.boundAddress()) |address| {
                try t.expect(self.port != 0);
                try t.expectError(error.AddressInUse, Listener.open(address));
                try expectReusableBindConflict(address);
                if (comptime @import("builtin").os.tag == .linux)
                    try expectReusableBindConflict(.{ .ip4 = .unspecified(self.port) });
                try expectDuringLoad(connectTcp(self.port), probe);
            } else if (listener.unix_path) |path| {
                try t.expectError(error.PathExists, Listener.openUnix(path));
                try expectDuringLoad(connectUnix(path), probe);
            }
        }
        if (self.fail) return error.LoadFailed;
        var idle: health.Idle = .{};
        var engine = idle.engine();
        var hooks = engine.vtable.*;
        if (self.args.cortheon) hooks.info = noText;
        engine.vtable = &hooks;
        var text: health.Bytes = .{};
        const listener = held.*;
        held.* = null;
        const result = serve.run(t.allocator, t.io, self.args, .{
            .engine = engine,
            .text = text.text(),
            .served = "prebind-test",
            .authorized = authorized,
            .listener = listener,
            .early = early,
            .on_listen = onListen,
            .stop = .{ .ctx = self, .close = onClose },
        });
        if (self.client) |thread| thread.join();
        try self.client_result;
        try self.close_result;
        return result;
    }

    fn noText(_: *anyopaque) api.Info {
        return .{ .text_generation = false };
    }

    fn onListen(port: u16) void {
        const self = active.?;
        self.ready_port = port;
        self.client = std.Thread.spawn(.{}, request, .{self}) catch |err| {
            self.client_result = err;
            signals.requested.store(true, .release);
            return;
        };
    }

    fn request(self: *Loader) void {
        defer signals.requested.store(true, .release);
        self.client_result = self.checkHttp();
    }

    fn checkHttp(self: *Loader) !void {
        try t.expectEqual(self.port, self.ready_port);
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const fd = if (self.args.unix_socket) |path| try connectUnix(path) else try connectTcp(self.ready_port);
        defer _ = posix.system.close(fd);
        const reply = try health.exchangeConnected(arena.allocator(), fd, health_request);
        try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 200 "));
        try t.expect(std.mem.indexOf(u8, try health.bodyOf(reply), "prebind-test") != null);
    }

    fn onClose(ptr: *anyopaque) void {
        const self: *Loader = @ptrCast(@alignCast(ptr));
        self.close_result = self.checkClose();
    }

    fn checkClose(self: *Loader) !void {
        const closed: Listener = .{ .fd = self.fd.? };
        try t.expect(closed.boundAddress() == null);
        if (comptime !platform.windows) if (self.sentinel) |fd| {
            if (std.c.dup2(fd, closed.fd) < 0) return error.DupFailed;
        };
    }
};

fn expectCloseOnExec(listener: Listener) !void {
    if (comptime platform.windows) {
        var flags: u32 = undefined;
        try t.expect(GetHandleInformation(@ptrFromInt(@as(usize, @bitCast(listener.fd))), &flags) != 0);
        try t.expect(flags & 1 == 0);
    } else {
        const flags = std.c.fcntl(listener.fd, std.c.F.GETFD);
        try t.expect(flags >= 0 and flags & std.c.FD_CLOEXEC != 0);
    }
}

test "serve reservation: a TCP conflict and auth refusals never reach the loader" {
    const other = try Listener.open(loopback(0));
    defer other.close();
    var load: Loader = .{ .args = .{ .port = other.port() }, .fail = true };
    try t.expectEqual(@as(u8, 1), try load.run());
    try t.expect(!load.entered);
    load.args.early_health = true;
    try t.expectEqual(@as(u8, 1), try load.run());
    try t.expect(!load.entered);
    load.args.require_api_key = true;
    try t.expectEqual(@as(u8, 2), try load.run());
    try t.expect(!load.entered);
    load.args.require_api_key = false;
    load.args.host = "::";
    try t.expectEqual(@as(u8, 2), try load.run());
    try t.expect(!load.entered);
    load.args.host = "127.0.0.1";
    load.args.api_key = &.{"invalid key"};
    try t.expectEqual(@as(u8, 1), try load.run());
    try t.expect(!load.entered);
    load.args.api_key = &.{"test-key"};
    load.args.host = ":";
    try t.expectEqual(@as(u8, 2), try load.run());
    try t.expect(!load.entered);
}

test "serve reservation: the loading callback holds the TCP port and an error frees it" {
    for ([_]bool{ false, true }) |early| {
        var load: Loader = .{ .args = .{ .port = 0, .early_health = early }, .fail = true };
        try t.expectError(error.LoadFailed, load.run());
        try t.expect(load.entered);
        try t.expectEqual(@as(u16, 0), load.ready_port);
        const rebound = try Listener.open(loopback(load.port));
        rebound.close();
    }
}

test "serve reservation: server initialization and capability refusals release the TCP port" {
    for ([_]bool{ false, true }) |early| {
        for ([_]cli.Args{
            .{ .port = 0, .cortheon = true },
            .{ .port = 0, .loop_guard = true },
            .{ .port = 0, .cache_salt_per_key = true },
            .{ .port = 0, .confidential_keep_seconds = 1 },
            .{ .port = 0, .decode_gap_ms = 1 },
        }, [_]u8{ 1, 2, 2, 2, 2 }) |args, expected| {
            var load: Loader = .{ .args = args };
            load.args.early_health = early;
            try t.expectEqual(expected, try load.run());
            try t.expect(load.entered);
            try t.expectEqual(@as(u16, 0), load.ready_port);
            const rebound = try Listener.open(loopback(load.port));
            rebound.close();
        }
    }
}

test "serve reservation: check-request authenticates inside serve.run without opening a listener" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "request.json", .data = "{" });
    const path = try tmp.dir.realPathFileAlloc(t.io, "request.json", t.allocator);
    defer t.allocator.free(path);
    const other = try Listener.open(loopback(0));
    defer other.close();
    var load: Loader = .{ .args = .{ .port = other.port(), .check_request = path, .early_health = true } };
    try t.expectEqual(@as(u8, 1), try load.run());
    try t.expect(load.entered);
    try t.expectEqual(@as(u16, 0), load.ready_port);
    load.args.unix_socket = path;
    load.entered = false;
    try t.expectEqual(@as(u8, 1), try load.run());
    try t.expect(load.entered);
    load.args.unix_socket = null;
    load.args.listen_fd = std.math.maxInt(i32);
    load.entered = false;
    try t.expectEqual(@as(u8, 1), try load.run());
    try t.expect(load.entered);
    load.args.listen_fd = null;
    load.args.require_api_key = true;
    load.entered = false;
    try t.expectEqual(@as(u8, 2), try load.run());
    try t.expect(load.entered);
}

test "serve reservation: rank and stage followers bypass listener authorization" {
    const Fixture = struct {
        fn load(authorized: ?*startup.Authorized, held: *?Listener, early: ?*early_health.Early) !u8 {
            try t.expect(authorized == null and held.* == null and early == null);
            return 0;
        }
    };
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const key_file = try std.fs.path.join(a, &.{ dir, "missing-keys" });
    const other = try Listener.open(loopback(0));
    defer other.close();
    var env = std.process.Environ.Map.init(a);
    var args: cli.Args = .{ .host = ":", .port = other.port(), .rank = 1, .api_key_file = key_file, .early_health = true };
    try t.expectEqual(@as(u8, 0), try startup.withListener(t.allocator, a, t.io, args, &env, Fixture.load, .{}));
    args.rank = 0;
    try env.put("TF_STAGE_RANK", "1");
    try t.expectEqual(@as(u8, 0), try startup.withListener(t.allocator, a, t.io, args, &env, Fixture.load, .{}));
}

test "serve reservation: the reserved endpoint serves HTTP and shutdown closes it once" {
    var pipes: [2]c_int = undefined;
    if (comptime !platform.windows) {
        if (std.c.pipe(&pipes) != 0) return error.PipeFailed;
    }
    defer if (comptime !platform.windows) for (pipes) |fd| {
        _ = std.c.close(fd);
    };
    for ([_]bool{ false, true }) |early| {
        var load: Loader = .{
            .args = .{ .port = 0, .early_health = early },
            .probe_early_health = true,
            .sentinel = if (platform.windows) null else pipes[0],
        };
        try t.expectEqual(@as(u8, 0), try load.run());
        try t.expect(load.client != null);
        if (comptime !platform.windows) {
            // The engine close hook reused the listener's fd. A second close would also close the pipe.
            defer _ = std.c.close(load.fd.?);
            try t.expect(std.c.fcntl(load.fd.?, std.c.F.GETFD) >= 0);
        }
    }
}

test "serve reservation: Unix refuses connections during plain load and serves after activation" {
    if (comptime platform.windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [80]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, ".zig-cache/tmp/{s}/prebind.sock", .{tmp.sub_path}, 0);
    for ([_]bool{ false, true }) |early| {
        var load: Loader = .{ .args = .{ .unix_socket = path, .early_health = early }, .probe_early_health = true };
        try t.expectEqual(@as(u8, 0), try load.run());
        try t.expect(load.client != null);
    }
}

test "serve reservation: Linux restarts over TIME_WAIT and holds the port until activation" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;
    var port: u16 = undefined;
    {
        var owner = try Listener.reserve(loopback(0));
        defer owner.close();
        port = owner.port();
        try owner.activate();
        const client = try connectTcp(port);
        defer _ = posix.system.close(client);
        var stop: std.atomic.Value(bool) = .init(false);
        const peer = (owner.accept(&stop) orelse return error.AcceptFailed).fd;
        defer _ = posix.system.close(peer);
        try t.expectEqual(@as(c_int, 0), posix.system.shutdown(peer, posix.SHUT.WR));
        var byte: [1]u8 = undefined;
        try t.expectEqual(@as(isize, 0), posix.system.read(client, &byte, byte.len));
        try t.expectEqual(@as(c_int, 0), posix.system.shutdown(client, posix.SHUT.WR));
        try t.expectEqual(@as(isize, 0), posix.system.read(peer, &byte, byte.len));
    }
    var reserved = try Listener.reserve(loopback(port));
    defer reserved.close();
    try expectReusableBindConflict(loopback(port));
    try expectReusableBindConflict(.{ .ip4 = .unspecified(port) });
    try expectDuringLoad(connectTcp(port), .refused);
    try reserved.activate();
    const client = try connectTcp(port);
    defer _ = posix.system.close(client);
}

test "serve reservation: Unix failure removes its own endpoint and leaves a conflicting endpoint" {
    if (comptime platform.windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [80]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, ".zig-cache/tmp/{s}/prebind.sock", .{tmp.sub_path}, 0);
    var load: Loader = .{ .args = .{ .unix_socket = path }, .fail = true };
    {
        const other = try Listener.openUnix(path);
        defer other.close();
        try t.expectEqual(@as(u8, 1), try load.run());
        try t.expect(!load.entered);
        try t.expectError(error.PathExists, Listener.openUnix(path));
    }
    try t.expectError(error.LoadFailed, load.run());
    try t.expect(load.entered);
    const inherited = try Listener.openUnix(path);
    // The path belongs to the parent of an inherited descriptor; only the descriptor is taken.
    defer _ = std.c.unlink(path);
    load.args.unix_socket = null;
    load.args.listen_fd = inherited.fd;
    try t.expectError(error.LoadFailed, load.run());
    try t.expectEqual(@as(c_int, -1), std.c.fcntl(inherited.fd, std.c.F.GETFD));
    try t.expectError(error.PathExists, Listener.openUnix(path));
}

test "serve reservation: a startup stop removes the reserved Unix endpoint" {
    if (comptime platform.windows) return error.SkipZigTest;
    defer signals.reset();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [80]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, ".zig-cache/tmp/{s}/prebind.sock", .{tmp.sub_path}, 0);
    const stop = @import("startup_stop.zig");
    const Scope = struct {
        fn run(endpoint: [:0]const u8) !u8 {
            var arena: std.heap.ArenaAllocator = .init(t.allocator);
            defer arena.deinit();
            var env = std.process.Environ.Map.init(t.allocator);
            defer env.deinit();
            return startup.withListener(t.allocator, arena.allocator(), t.io, .{ .unix_socket = endpoint }, &env, load, .{endpoint});
        }

        fn load(endpoint: [:0]const u8, _: ?*startup.Authorized, held: *?Listener, early: ?*early_health.Early) !u8 {
            try t.expect(held.* != null and early == null);
            try t.expectError(error.PathExists, Listener.openUnix(endpoint));
            try t.expectEqual(@as(c_int, 0), std.c.raise(.TERM));
            try stop.check();
            return error.SignalNotObserved;
        }
    };
    try t.expectEqual(@as(u8, 0), try stop.run(t.io, Scope.run, .{path}));
    try t.expect(signals.stopping());
    const rebound = try Listener.openUnix(path);
    rebound.close();
}
