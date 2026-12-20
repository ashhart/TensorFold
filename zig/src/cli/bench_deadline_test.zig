//! Bounded deadline and oversized-response tests for `tensorfold bench` against stalled loopback servers.

const std = @import("std");
const bench = @import("bench.zig");
const t = std.testing;

const StallServer = struct {
    server: std.Io.net.Server,
    io: std.Io,
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn start(io: std.Io) !*StallServer {
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const self = try std.heap.page_allocator.create(StallServer);
        self.* = .{ .server = try loopback.listen(io, .{}), .io = io };
        self.thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    fn port(self: *const StallServer) u16 {
        return self.server.socket.address.getPort();
    }

    fn shutdown(self: *StallServer) void {
        self.stop.store(true, .release);
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (addr.connect(self.io, .{ .mode = .stream })) |conn| conn.close(self.io) else |_| {}
        if (self.thread) |th| th.join();
        self.server.deinit(self.io);
        std.heap.page_allocator.destroy(self);
    }

    fn acceptLoop(self: *StallServer) void {
        var workers: [8]std.Thread = undefined;
        var n: usize = 0;
        defer for (workers[0..n]) |w| w.join();
        while (!self.stop.load(.acquire)) {
            const stream = self.server.accept(self.io) catch return;
            if (self.stop.load(.acquire) or n == workers.len) {
                stream.close(self.io);
                return;
            }
            workers[n] = std.Thread.spawn(.{}, hold, .{ self, stream }) catch {
                stream.close(self.io);
                continue;
            };
            n += 1;
        }
    }

    fn hold(self: *StallServer, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        var rbuf: [4096]u8 = undefined;
        var r = stream.reader(self.io, &rbuf);
        const req_line = r.interface.takeDelimiterInclusive('\n') catch return;
        var buf: [256]u8 = undefined;
        var w = stream.writer(self.io, &buf);
        if (std.mem.startsWith(u8, req_line, "GET /health ")) {
            const hb = "{\"status\":\"ok\",\"model\":\"stalled-model\"}";
            w.interface.print(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ hb.len, hb },
            ) catch return;
            w.interface.flush() catch return;
            return;
        }
        if (std.mem.startsWith(u8, req_line, "GET ")) {
            w.interface.writeAll("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch return;
            w.interface.flush() catch return;
            return;
        }
        w.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"choices\":[") catch return;
        w.interface.flush() catch return;
        while (!self.stop.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch return;
    }
};

test "bench deadline: stalled SSE stream hits bounded timeout and exits 1 with error recorded" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    const srv = try StallServer.start(io);
    defer srv.shutdown();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port()});

    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);

    const t0 = std.Io.Clock.awake.now(io);
    const rc = try bench.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--url",
        url,
        "--model",
        "stalled-model",
        "--suite",
        "decode",
        "--max-tokens",
        "4",
        "--timeout",
        "1",
        "--json",
    });
    const elapsed_ms: i64 = @intCast(@divTrunc(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds(), std.time.ns_per_ms));
    try t.expectEqual(@as(u8, 1), rc);
    try t.expect(elapsed_ms >= 900 and elapsed_ms < 8000);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try t.expectEqualStrings("FAIL", parsed.value.object.get("verdict").?.string);
    try t.expectEqual(@as(i64, 1), parsed.value.object.get("errors").?.integer);
    try t.expect(std.mem.indexOf(u8, out.written(), "timed out") != null);
}
