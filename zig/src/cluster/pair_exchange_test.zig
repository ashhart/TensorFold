//! The pairing listener's window and proofs: junk or an aborted accept never ends it early; the answer is proven.
const std = @import("std");
const platform = @import("sys");
const exchange = @import("pair_exchange.zig");
const store = @import("pair_store.zig");

const io = std.testing.io;
const coord: exchange.LocalIdentity = .{ .name = "spark-1", .host = "127.0.0.1", .backend = .cuda, .transport = .roce };
const peer: exchange.LocalIdentity = .{ .name = "spark-2", .host = "127.0.0.1", .backend = .cuda, .transport = .roce };

/// The coordinator's side in a thread: one pairing within `window_ms`, its peer's name kept.
const Coordinator = struct {
    srv: *std.Io.net.Server,
    code: [43]u8,
    window_ms: u32,
    used: std.atomic.Value(bool) = .init(false),
    name: [32]u8 = undefined,
    name_len: usize = 0,
    err: ?anyerror = null,
    returned: bool = false,

    fn run(self: *Coordinator) void {
        defer self.returned = true;
        var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
        defer arena.deinit();
        const got = exchange.acceptSingleUse(arena.allocator(), io, self.srv, &self.code, coord, &self.used, self.window_ms, 3_000) catch |e| {
            self.err = e;
            return;
        };
        const outcome = got orelse return;
        @memcpy(self.name[0..outcome.peer_name.len], outcome.peer_name);
        self.name_len = outcome.peer_name.len;
    }
};

fn dial(port: u16) !std.Io.net.Stream {
    const at: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    return at.connect(io, .{ .mode = .stream });
}

fn writeAll(fd: std.c.fd_t, bytes: []const u8) bool {
    var at: usize = 0;
    while (at < bytes.len) {
        const n = std.c.write(fd, bytes[at..].ptr, bytes.len - at);
        if (n <= 0) return false;
        at += @intCast(n);
    }
    return true;
}

/// A path between peer and coordinator that sets one byte of the coordinator's answer to `byte`.
const Relay = struct {
    srv: std.Io.net.Server,
    to: u16,
    at: usize,
    byte: u8,

    fn run(r: *Relay) void {
        const c = r.srv.accept(io) catch return;
        defer c.close(io);
        const s = dial(r.to) catch return;
        defer s.close(io);
        var down: usize = 0;
        var buf: [512]u8 = undefined;
        while (true) {
            var fds = [_]std.c.pollfd{
                .{ .fd = c.socket.handle, .events = std.c.POLL.IN, .revents = 0 },
                .{ .fd = s.socket.handle, .events = std.c.POLL.IN, .revents = 0 },
            };
            if (std.c.poll(&fds, 2, 3000) <= 0) return;
            if (fds[0].revents != 0) {
                const n = std.c.read(c.socket.handle, &buf, buf.len);
                if (n <= 0 or !writeAll(s.socket.handle, buf[0..@intCast(n)])) return;
            }
            if (fds[1].revents != 0) {
                const n = std.c.read(s.socket.handle, &buf, buf.len);
                if (n <= 0) return;
                const got = buf[0..@intCast(n)];
                for (got, down..) |*b, i| if (i == r.at) {
                    b.* = r.byte;
                };
                down += got.len;
                if (!writeAll(c.socket.handle, got)) return;
            }
        }
    }
};

test "pair_exchange: junk past the old eight-attempt cap leaves the listener open, and the peer pairs in its window" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    var srv = try exchange.bindListener(io, "127.0.0.1", 0);
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();
    var ctx: Coordinator = .{ .srv = &srv, .code = try store.generateCode(io), .window_ms = 20_000 };
    const thread = try std.Thread.spawn(.{}, Coordinator.run, .{&ctx});
    defer thread.join();
    // silent closes, another protocol's bytes and a wrong magic: none of them pairs, and none ends the listener
    for (0..12) |i| {
        const s = try dial(port);
        defer s.close(io);
        const junk = [_][]const u8{ "", "GET / HTTP/1.1\r\n\r\n", "TFPR\x09not a pairing request" };
        _ = writeAll(s.socket.handle, junk[i % junk.len]);
    }
    var outcome = try exchange.connectPair(arena.allocator(), io, "127.0.0.1", port, &ctx.code, peer, 5_000);
    defer outcome.deinit(arena.allocator());
    try std.testing.expectEqualStrings("spark-1", outcome.peer_name);
}

test "pair_exchange: with no peer the pairing window closes the listener" {
    if (comptime platform.windows) return error.SkipZigTest;
    var srv = try exchange.bindListener(io, "127.0.0.1", 0);
    defer srv.deinit(io);
    var ctx: Coordinator = .{ .srv = &srv, .code = try store.generateCode(io), .window_ms = 300 };
    const t0 = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
    ctx.run();
    const took_ns = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds - t0;
    try std.testing.expectEqual(@as(?anyerror, null), ctx.err);
    try std.testing.expectEqual(@as(usize, 0), ctx.name_len);
    try std.testing.expect(took_ns < 3 * std.time.ns_per_s);
}

test "pair_exchange: a coordinator name, backend or transport changed on the way fails the peer's check" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    var srv = try exchange.bindListener(io, "127.0.0.1", 0);
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();
    var ctx: Coordinator = .{ .srv = &srv, .code = try store.generateCode(io), .window_ms = 20_000 };
    const thread = try std.Thread.spawn(.{}, Coordinator.run, .{&ctx});
    defer thread.join();
    // the answer: status, nonce, proof, the name's length, "spark-1", then its backend and transport bytes
    const name_at = 1 + 32 + 32 + 2;
    const changes = [_][2]u8{ .{ name_at, 'x' }, .{ name_at + 7, 1 }, .{ name_at + 8, 3 } };
    for (changes) |change| {
        var relay: Relay = .{ .srv = try exchange.bindListener(io, "127.0.0.1", 0), .to = port, .at = change[0], .byte = change[1] };
        defer relay.srv.deinit(io);
        const path = try std.Thread.spawn(.{}, Relay.run, .{&relay});
        defer path.join();
        try std.testing.expectError(error.PairAuthFailed, exchange.connectPair(arena.allocator(), io, "127.0.0.1", relay.srv.socket.address.getPort(), &ctx.code, peer, 5_000));
    }
    // the failed checks burned no token: the peer still pairs straight to the coordinator
    var outcome = try exchange.connectPair(arena.allocator(), io, "127.0.0.1", port, &ctx.code, peer, 5_000);
    defer outcome.deinit(arena.allocator());
    try std.testing.expectEqual(store.PairTransport.roce, outcome.peer_transport);
}

/// A listener whose first accepts fail with `errs` in turn, as a peer's SYN then RST does on BSD, macOS and Windows.
const Flaky = struct {
    real: *std.Io.net.Server,
    errs: []const std.Io.net.Server.AcceptError,
    at: usize = 0,

    pub fn accept(f: *Flaky, i: std.Io) std.Io.net.Server.AcceptError!std.Io.net.Stream {
        if (f.at < f.errs.len) {
            defer f.at += 1;
            return f.errs[f.at];
        }
        return f.real.accept(i);
    }
};

/// `acceptSingleUseOn` over `listener` in a thread, keeping its error.
const FlakyCoordinator = struct {
    listener: *Flaky,
    code: [43]u8,
    window_ms: u32,
    used: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,
    paired: bool = false,

    fn run(self: *FlakyCoordinator) void {
        var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
        defer arena.deinit();
        const got = exchange.acceptSingleUseOn(arena.allocator(), io, self.listener, &self.code, coord, &self.used, self.window_ms, 3_000) catch |e| {
            self.err = e;
            return;
        };
        self.paired = got != null;
    }
};

test "pair_exchange: a connection aborted before accept, or a protocol failure, leaves the listener open for the peer" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    var srv = try exchange.bindListener(io, "127.0.0.1", 0);
    defer srv.deinit(io);
    var flaky: Flaky = .{ .real = &srv, .errs = &.{ error.ConnectionAborted, error.ProtocolFailure, error.ConnectionAborted } };
    var ctx: FlakyCoordinator = .{ .listener = &flaky, .code = try store.generateCode(io), .window_ms = 20_000 };
    const thread = try std.Thread.spawn(.{}, FlakyCoordinator.run, .{&ctx});
    const outcome = exchange.connectPair(arena.allocator(), io, "127.0.0.1", srv.socket.address.getPort(), &ctx.code, peer, 5_000);
    thread.join();
    var got = try outcome;
    defer got.deinit(arena.allocator());
    try std.testing.expectEqualStrings("spark-1", got.peer_name);
    try std.testing.expectEqual(@as(?anyerror, null), ctx.err);
    try std.testing.expect(ctx.paired);
    try std.testing.expectEqual(@as(usize, 3), flaky.at);
}

test "pair_exchange: a listener that stops listening, or runs out of descriptors, still ends the pairing with its error" {
    if (comptime platform.windows) return error.SkipZigTest;
    var srv = try exchange.bindListener(io, "127.0.0.1", 0);
    defer srv.deinit(io);
    const fatal = [_]std.Io.net.Server.AcceptError{ error.SocketNotListening, error.ProcessFdQuotaExceeded, error.SystemFdQuotaExceeded, error.NetworkDown };
    for (fatal) |e| {
        const errs = [_]std.Io.net.Server.AcceptError{ error.ConnectionAborted, e };
        var flaky: Flaky = .{ .real = &srv, .errs = &errs };
        var ctx: FlakyCoordinator = .{ .listener = &flaky, .code = try store.generateCode(io), .window_ms = 20_000 };
        const t0 = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        ctx.run();
        const took_ns = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds - t0;
        try std.testing.expectEqual(@as(?anyerror, e), ctx.err);
        try std.testing.expect(!ctx.paired);
        try std.testing.expect(took_ns < 3 * std.time.ns_per_s);
    }
}
