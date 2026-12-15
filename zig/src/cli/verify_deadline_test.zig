//! `tensorfold verify` request deadlines against loopback servers that stay silent or stop mid-reply.

const std = @import("std");
const verify = @import("verify.zig");
const client = verify.client;
const t = std.testing;

const Mode = enum { silent, partial_head, partial_body };

/// Accepts connections and holds each one open without completing a reply until shutdown.
const Stall = struct {
    server: std.Io.net.Server,
    io: std.Io,
    mode: Mode,
    stop: std.atomic.Value(bool) = .init(false),
    accepted: std.atomic.Value(u32) = .init(0),
    thread: ?std.Thread = null,

    fn start(io: std.Io, mode: Mode) !*Stall {
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const self = try std.heap.page_allocator.create(Stall);
        self.* = .{ .server = try loopback.listen(io, .{}), .io = io, .mode = mode };
        self.thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    fn port(self: *const Stall) u16 {
        return self.server.socket.address.getPort();
    }

    fn shutdown(self: *Stall) void {
        self.stop.store(true, .release);
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (addr.connect(self.io, .{ .mode = .stream })) |conn| conn.close(self.io) else |_| {}
        if (self.thread) |th| th.join();
        self.server.deinit(self.io);
        std.heap.page_allocator.destroy(self);
    }

    fn acceptLoop(self: *Stall) void {
        var held: [8]std.Thread = undefined;
        var n: usize = 0;
        defer for (held[0..n]) |h| h.join();
        while (true) {
            const stream = self.server.accept(self.io) catch return;
            if (self.stop.load(.acquire) or n == held.len) {
                stream.close(self.io);
                return;
            }
            _ = self.accepted.fetchAdd(1, .acq_rel);
            held[n] = std.Thread.spawn(.{}, hold, .{ self, stream }) catch {
                stream.close(self.io);
                continue;
            };
            n += 1;
        }
    }

    fn hold(self: *Stall, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        var buf: [256]u8 = undefined;
        var w = stream.writer(self.io, &buf);
        const head = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n";
        switch (self.mode) {
            .silent => {},
            .partial_head => w.interface.writeAll(head) catch return,
            .partial_body => w.interface.writeAll(head ++ "Content-Length: 4096\r\n\r\n{\"choices\":[") catch return,
        }
        w.interface.flush() catch return;
        while (!self.stop.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch return;
    }
};

fn elapsedMs(io: std.Io, since: std.Io.Timestamp) i64 {
    return @intCast(@divTrunc(since.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds(), std.time.ns_per_ms));
}

test "verify deadline: a silent server, a cut-off head and a stalled body each end in Timeout near the deadline" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    const msgs = [_]client.Message{.{ .role = "user", .content = "hi" }};
    const req: client.Request = .{ .model = "m", .messages = &msgs, .max_tokens = 4 };
    for ([_]Mode{ .silent, .partial_head, .partial_body }) |mode| {
        const srv = try Stall.start(io, mode);
        defer srv.shutdown();
        var http: client.HttpResponder = .{
            .io = io,
            .base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port()}),
            .timeout_s = 1,
        };
        const began = std.Io.Clock.awake.now(io);
        try t.expectError(error.Timeout, http.responder().call(a, req));
        const took = elapsedMs(io, began);
        try t.expect(took >= 950 and took < 5000);
        try t.expectEqual(@as(u32, 1), srv.accepted.load(.acquire));
    }
}

test "verify deadline: the CLI reports a timed-out check as a failed request and exits 1" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    const srv = try Stall.start(io, .partial_body);
    defer srv.shutdown();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port()});
    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const began = std.Io.Clock.awake.now(io);
    const argv = [_][]const u8{ "--url", url, "--model", "m", "--checks", "repeat", "--timeout", "1", "--json" };
    try t.expectEqual(@as(u8, 1), try verify.run(a, io, &out.writer, &err_w.writer, &env, &argv));
    try t.expect(elapsedMs(io, began) < 5000);
    try t.expect(std.mem.indexOf(u8, out.written(), "\"kind\": \"request_error\"") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "request failed: Timeout") != null);
}

test "verify deadline: without a task to run the request on, it fails closed and is never sent" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const srv = try Stall.start(t.io, .silent);
    defer srv.shutdown();
    var single: std.Io.Threaded = .init_single_threaded;
    const msgs = [_]client.Message{.{ .role = "user", .content = "hi" }};
    var http: client.HttpResponder = .{
        .io = single.io(),
        .base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port()}),
        .timeout_s = 1,
    };
    const req: client.Request = .{ .model = "m", .messages = &msgs, .max_tokens = 4 };
    try t.expectError(error.DeadlineUnavailable, http.responder().call(a, req));
    http.timeout_s = 0;
    try t.expectError(error.DeadlineUnavailable, http.responder().call(a, req));
    try t.expectEqual(@as(u32, 0), srv.accepted.load(.acquire));
}
