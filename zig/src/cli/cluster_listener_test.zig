//! Listener parsing and endpoint consistency through the production cluster wrapper.
const std = @import("std");
const cli = @import("cli.zig");
const wizard = @import("cluster_wizard.zig");
const store = @import("cluster_state_store.zig");
const transport = @import("cluster_wizard_transport.zig");

test "production listener requests the parsed endpoint before reporting a bind failure" {
    const Spy = struct {
        var seen: ?std.Io.net.IpAddress = null;
        fn listen(_: ?*anyopaque, address: *const std.Io.net.IpAddress, _: std.Io.net.IpAddress.ListenOptions) std.Io.net.IpAddress.ListenError!std.Io.net.Socket {
            seen = address.*;
            return error.AddressInUse;
        }
    };
    var vtable = std.testing.io.vtable.*;
    vtable.netListenIp = Spy.listen;
    var io = std.testing.io;
    io.vtable = &vtable;
    const cases = [_][]const []const u8{
        &.{ "--host=127.0.0.2", "--port=7431" },
        &.{ "--host", "127.0.0.2", "--host=127.0.0.1", "--port", "7430", "--port=7431" },
        &.{ "--host=127.0.0.2", "--host", "127.0.0.1", "--port=7430", "--port", "7431" },
        &.{ "--host", "127.0.0.2", "--host", "127.0.0.1", "--port", "7430", "--port", "7431" },
        &.{ "--host=127.0.0.2", "--host=127.0.0.1", "--port=7430", "--port=7431" },
        &.{ "--port=0", "--host=127.0.0.1" },
    };
    for (cases) |flags| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/bind.bin", .{tmp.sub_path});
        var args: std.ArrayList([]const u8) = .empty;
        try args.appendSlice(a, &.{ "init", "--listen", "--state-file", path });
        try args.appendSlice(a, flags);
        var parse_args: std.ArrayList([]const u8) = .empty;
        try parse_args.append(a, "init");
        try parse_args.appendSlice(a, flags);
        const expected = try wizard.parseArgsWithOptions(parse_args.items, .{ .allow_port_zero = true });
        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        Spy.seen = null;
        const rc = try @import("cluster_cmd.zig").run(a, io, &out.writer, &err_w.writer, null, args.items);
        try std.testing.expectEqual(@as(u8, 1), rc);
        try std.testing.expect(Spy.seen != null);
        try std.testing.expectEqualDeep(try std.Io.net.IpAddress.parse(expected.init.host.?, expected.init.port), Spy.seen.?);
        try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "AddressInUse") != null);
        try std.testing.expectEqualStrings("", out.written());
        try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "bind.bin", .{}));
    }
}

test "listener parser shares equals and last-occurrence semantics with the wizard" {
    const cases = [_][]const []const u8{
        &.{ "init", "--host=127.0.0.1", "--port=7431" },
        &.{ "init", "--host", "localhost", "--host=127.0.0.1", "--port", "7430", "--port=7431" },
        &.{ "init", "--host=localhost", "--host", "127.0.0.1", "--port=7430", "--port", "7431" },
        &.{ "init", "--host", "localhost", "--host", "127.0.0.1", "--port", "7430", "--port", "7431" },
        &.{ "init", "--host=localhost", "--host=127.0.0.1", "--port=7430", "--port=7431" },
    };
    for (cases) |args| {
        const regular = try wizard.parseArgs(args);
        const listening = try wizard.parseArgsWithOptions(args, .{ .allow_port_zero = true });
        try std.testing.expectEqualStrings("127.0.0.1", listening.init.host.?);
        try std.testing.expectEqual(@as(u16, 7431), listening.init.port);
        try std.testing.expectEqualStrings(regular.init.host.?, listening.init.host.?);
        try std.testing.expectEqual(regular.init.port, listening.init.port);
    }
    const ephemeral = try wizard.parseArgsWithOptions(&.{ "init", "--port=0", "--host=127.0.0.1" }, .{ .allow_port_zero = true });
    try std.testing.expectEqual(@as(u16, 0), ephemeral.init.port);
    try std.testing.expectError(error.InvalidPort, wizard.parseArgs(&.{ "init", "--port=0" }));
}

test "production listener unbrackets validated IPv6 before binding equals and repeated flags" {
    const Spy = struct {
        var seen: ?std.Io.net.IpAddress = null;
        fn listen(_: ?*anyopaque, address: *const std.Io.net.IpAddress, _: std.Io.net.IpAddress.ListenOptions) std.Io.net.IpAddress.ListenError!std.Io.net.Socket {
            seen = address.*;
            return error.AddressInUse;
        }
    };
    var vtable = std.testing.io.vtable.*;
    vtable.netListenIp = Spy.listen;
    var io = std.testing.io;
    io.vtable = &vtable;
    const cases = [_]struct { flags: []const []const u8, port: u16 }{
        .{ .flags = &.{ "--host=[::1]", "--port=7431" }, .port = 7431 },
        .{ .flags = &.{ "--host", "[::1]", "--port", "7431" }, .port = 7431 },
        .{ .flags = &.{ "--host=127.0.0.1", "--host=[::1]", "--port=7430", "--port=7431" }, .port = 7431 },
        .{ .flags = &.{ "--host=127.0.0.1", "--host", "[::1]", "--port=7430", "--port", "7431" }, .port = 7431 },
        .{ .flags = &.{ "--port=0", "--host=[::1]" }, .port = 0 },
        .{ .flags = &.{ "--host=[::1]", "--port=0" }, .port = 0 },
    };
    for (cases) |case| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/bind.bin", .{tmp.sub_path});
        var args: std.ArrayList([]const u8) = .empty;
        try args.appendSlice(a, &.{ "init", "--listen", "--state-file", path });
        try args.appendSlice(a, case.flags);
        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        Spy.seen = null;
        const rc = try @import("cluster_cmd.zig").run(a, io, &out.writer, &err_w.writer, null, args.items);
        try std.testing.expectEqual(@as(u8, 1), rc);
        try std.testing.expect(Spy.seen != null);
        try std.testing.expectEqualDeep(try std.Io.net.IpAddress.parse("::1", case.port), Spy.seen.?);
        try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "AddressInUse") != null);
        try std.testing.expectEqualStrings("", out.written());
        try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "bind.bin", .{}));
    }
}

const ProbeWriter = struct {
    bytes: [8192]u8 = undefined,
    len: usize = 0,
    buffer: [256]u8 = undefined,
    writer: std.Io.Writer = undefined,
    ready: std.atomic.Value(bool) = .init(false),

    fn init(self: *@This()) void {
        self.writer = .{ .vtable = &.{ .drain = drain, .flush = flush }, .buffer = &self.buffer };
    }

    fn append(self: *@This(), bytes: []const u8) std.Io.Writer.Error!void {
        if (bytes.len > self.bytes.len - self.len) return error.WriteFailed;
        @memcpy(self.bytes[self.len..][0..bytes.len], bytes);
        self.len += bytes.len;
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *@This() = @alignCast(@fieldParentPtr("writer", w));
        try self.append(w.buffered());
        w.end = 0;
        var total: usize = 0;
        for (data[0 .. data.len - 1]) |chunk| {
            try self.append(chunk);
            total += chunk.len;
        }
        for (0..splat) |_| {
            try self.append(data[data.len - 1]);
            total += data[data.len - 1].len;
        }
        return total;
    }

    fn flush(w: *std.Io.Writer) std.Io.Writer.Error!void {
        const self: *@This() = @alignCast(@fieldParentPtr("writer", w));
        if (w.end > 0) _ = try drain(w, &.{""}, 1);
        self.ready.store(true, .release);
    }
};

const Listener = struct {
    io: std.Io,
    args: []const []const u8,
    out: *ProbeWriter,
    errors: [4096]u8 = undefined,
    error_len: usize = 0,
    finished: std.atomic.Value(bool) = .init(false),

    fn run(self: *@This()) anyerror!u8 {
        defer self.finished.store(true, .release);
        defer self.out.ready.store(true, .release);
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var env: std.process.Environ.Map = .init(a);
        var err_w: std.Io.Writer = .fixed(&self.errors);
        defer self.error_len = err_w.end;
        return cli.dispatch(a, a, self.io, &self.out.writer, &err_w, &env, self.args);
    }
};

fn waitSignal(io: std.Io, signal: *const std.atomic.Value(bool)) !void {
    const deadline = std.Io.Clock.awake.now(io).addDuration(std.Io.Duration.fromMilliseconds(transport.default_handshake_timeout_ms));
    while (!signal.load(.acquire)) {
        if (std.Io.Clock.awake.now(io).nanoseconds >= deadline.nanoseconds) return error.ListenerTimeout;
        try io.sleep(std.Io.Duration.fromMilliseconds(10), .awake);
    }
}

fn checkLiveListener(io: std.Io, flags: []const []const u8, expected_host: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const state_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/listener.bin", .{tmp.sub_path});
    const worker_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/worker.bin", .{tmp.sub_path});
    var args: std.ArrayList([]const u8) = .empty;
    try args.appendSlice(a, &.{ "cluster", "init", "--listen", "--accept-count", "1", "--state-file", state_path, "--transport", "tcp", "--json" });
    try args.appendSlice(a, flags);
    var out: ProbeWriter = .{};
    out.init();
    var listener: Listener = .{ .io = io, .args = args.items, .out = &out };
    var future = try io.concurrent(Listener.run, .{&listener});
    defer _ = future.cancel(io) catch {};
    try waitSignal(io, &out.ready);
    if (listener.finished.load(.acquire)) try std.testing.expectEqual(@as(u8, 0), try future.await(io));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.bytes[0..out.len], .{});
    const doc = parsed.value.object;
    const ep = try wizard.net.parseEndpoint(doc.get("endpoint").?.string);
    const uri = doc.get("join_uri").?.string;
    var tok = try wizard.verifyTokenUri(a, uri, std.Io.Clock.real.now(io).toSeconds());
    defer tok.deinit(a);
    try std.testing.expectEqualStrings(expected_host, ep.host);
    try std.testing.expectEqualStrings(ep.host, tok.host);
    try std.testing.expect(ep.port != 0);
    try std.testing.expectEqual(ep.port, tok.port);
    try std.testing.expectEqual(ep.port, @as(u16, @intCast(doc.get("mdns").?.object.get("port").?.integer)));
    var env: std.process.Environ.Map = .init(a);
    var join_out: std.Io.Writer.Allocating = .init(a);
    var join_err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &join_out.writer, &join_err.writer, &env, &.{ "cluster", "join", uri, "--state-file", worker_path, "--json" }));
    try waitSignal(io, &listener.finished);
    try std.testing.expectEqual(@as(u8, 0), try future.await(io));
    try std.testing.expectEqualStrings("", listener.errors[0..listener.error_len]);
    try std.testing.expectEqualStrings("", join_err.written());
    const joined = try std.json.parseFromSlice(std.json.Value, a, join_out.written(), .{});
    try std.testing.expect(joined.value.object.get("peer_authenticated").?.bool);
    var state: wizard.ClusterState = .{};
    defer state.deinit(a);
    var worker: wizard.ClusterState = .{};
    defer worker.deinit(a);
    try std.testing.expect(try store.load(a, io, state_path, &state));
    try std.testing.expect(try store.load(a, io, worker_path, &worker));
    const endpoint = try wizard.net.parseEndpoint(state.coordinator_authority.?);
    try std.testing.expectEqualStrings(expected_host, endpoint.host);
    try std.testing.expectEqual(ep.port, endpoint.port);
    try std.testing.expectEqual(@as(usize, 1), state.peers.items.len);
    try std.testing.expectEqualStrings(&state.sessionFingerprintHex().?, &worker.sessionFingerprintHex().?);
}

test "production listener future cancellation drains a pending accept and closes the socket without networking" {
    const Hook = struct {
        var original: *const std.Io.VTable = undefined;
        var accepting: std.atomic.Value(bool) = .init(false);
        var closed: std.atomic.Value(usize) = .init(0);
        fn listen(_: ?*anyopaque, address: *const std.Io.net.IpAddress, _: std.Io.net.IpAddress.ListenOptions) std.Io.net.IpAddress.ListenError!std.Io.net.Socket {
            return .{ .handle = if (@import("builtin").os.tag == .windows) @ptrFromInt(1) else -1, .address = address.* };
        }
        fn accept(ud: ?*anyopaque, _: std.Io.net.Socket.Handle, _: std.Io.net.Server.AcceptOptions) std.Io.net.Server.AcceptError!std.Io.net.Socket {
            accepting.store(true, .release);
            while (true) try original.sleep(ud, .{ .duration = .{ .raw = std.Io.Duration.fromMilliseconds(10), .clock = .awake } });
        }
        fn close(_: ?*anyopaque, sockets: []const std.Io.net.Socket) void {
            _ = closed.fetchAdd(sockets.len, .acq_rel);
        }
    };
    Hook.original = std.testing.io.vtable;
    Hook.accepting.store(false, .release);
    Hook.closed.store(0, .release);
    var vtable = std.testing.io.vtable.*;
    vtable.netListenIp = Hook.listen;
    vtable.netAccept = Hook.accept;
    vtable.netClose = Hook.close;
    var io = std.testing.io;
    io.vtable = &vtable;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}/cancel.bin", .{tmp.sub_path});
    var out: ProbeWriter = .{};
    out.init();
    var listener: Listener = .{ .io = io, .args = &.{ "cluster", "init", "--listen", "--accept-count", "1", "--host=127.0.0.1", "--port=7431", "--state-file", path, "--json" }, .out = &out };
    var future = try io.concurrent(Listener.run, .{&listener});
    defer _ = future.cancel(io) catch {};
    try waitSignal(io, &out.ready);
    try waitSignal(io, &Hook.accepting);
    try std.testing.expect(!listener.finished.load(.acquire));
    try std.testing.expectEqual(@as(u8, 1), try future.cancel(io));
    try std.testing.expect(listener.finished.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), Hook.closed.load(.acquire));
    try std.testing.expect(std.mem.indexOf(u8, listener.errors[0..listener.error_len], "coordinator accept failed: Canceled") != null);
}

test "production listener binds the final equals or repeated endpoint and advertises its actual port" {
    const io = std.testing.io;
    const bind: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var occupied = try bind.listen(io, .{});
    defer occupied.deinit(io);
    var port_buf: [8]u8 = undefined;
    const occupied_port = try std.fmt.bufPrint(&port_buf, "{d}", .{occupied.socket.address.getPort()});
    var port_eq_buf: [16]u8 = undefined;
    const occupied_equals = try std.fmt.bufPrint(&port_eq_buf, "--port={s}", .{occupied_port});
    const cases = [_][]const []const u8{
        &.{ "--host=127.0.0.1", "--port=0" },
        &.{ "--host", "unbound.example.invalid", "--host=127.0.0.1", "--port", occupied_port, "--port=0" },
        &.{ "--host=unbound.example.invalid", "--host", "127.0.0.1", occupied_equals, "--port", "0" },
        &.{ "--host=unbound.example.invalid", "--host=127.0.0.1", occupied_equals, "--port=0" },
        &.{ "--host", "unbound.example.invalid", "--host", "127.0.0.1", "--port", occupied_port, "--port", "0" },
        &.{ "--port=0", "--host=127.0.0.1" },
    };
    for (cases) |flags| try checkLiveListener(io, flags, "127.0.0.1");
}

test "production listener advertises bracketed IPv6 with a bounded authenticated join" {
    const io = std.testing.io;
    const bind = try std.Io.net.IpAddress.parse("::1", 0);
    var available = bind.listen(io, .{}) catch |e| switch (e) {
        error.AddressFamilyUnsupported, error.ProtocolUnsupportedBySystem, error.AddressUnavailable => return error.SkipZigTest,
        else => return e,
    };
    available.deinit(io);
    const cases = [_][]const []const u8{
        &.{ "--host=[::1]", "--port=0" },
        &.{ "--host=127.0.0.1", "--host", "[::1]", "--port=7431", "--port", "0" },
        &.{ "--port=7431", "--port=0", "--host=127.0.0.1", "--host=[::1]" },
    };
    for (cases) |flags| try checkLiveListener(io, flags, "::1");
}

test "production listener rejects malformed flags before binding or persisting state" {
    const cases = [_][]const []const u8{
        &.{"--port="},              &.{"--port=not-a-port"},               &.{"--port=65536"}, &.{"--port=00"},
        &.{ "--port=1", "--port" }, &.{ "--port", "invalid", "--port=0" }, &.{"--host="},      &.{ "--host", "bad..host", "--host=127.0.0.1" },
        &.{"--bogus"},              &.{"--host=[::gg]"},                   &.{"--host=[::1"},  &.{ "--host=[::gg]", "--host=[::1]" },
    };
    for (cases) |flags| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const io = std.testing.io;
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const state_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/invalid.bin", .{tmp.sub_path});
        var args: std.ArrayList([]const u8) = .empty;
        try args.appendSlice(a, &.{ "cluster", "init", "--listen", "--accept-count", "1", "--state-file", state_path, "--json" });
        try args.appendSlice(a, flags);
        var env: std.process.Environ.Map = .init(a);
        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 2), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, args.items));
        try std.testing.expectEqualStrings("", out.written());
        try std.testing.expect(err_w.written().len > 0);
        try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "invalid.bin", .{}));
    }
}
