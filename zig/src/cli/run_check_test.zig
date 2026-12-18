//! Regression tests for bounded deadlines, spawned-child ownership, and reply validation in `run_check.zig`.
const std = @import("std");
const builtin = @import("builtin");
const run_check = @import("run_check.zig");
const t = std.testing;

const ServerBehavior = enum { ok, reasoning_only, silent, partial_head, health_ok_stalled_chat };

const TestServer = struct {
    server: std.Io.net.Server,
    io: std.Io,
    behavior: ServerBehavior,
    stop: std.atomic.Value(bool) = .init(false),
    accepted: std.atomic.Value(u32) = .init(0),
    saw_auth: std.atomic.Value(bool) = .init(false),
    saw_max_tokens_256: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn start(io: std.Io, behavior: ServerBehavior) !*TestServer {
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const self = try std.heap.page_allocator.create(TestServer);
        self.* = .{ .server = try loopback.listen(io, .{}), .io = io, .behavior = behavior };
        self.thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    fn port(self: *const TestServer) u16 {
        return self.server.socket.address.getPort();
    }

    fn shutdown(self: *TestServer) void {
        self.stop.store(true, .release);
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (addr.connect(self.io, .{ .mode = .stream })) |conn| conn.close(self.io) else |_| {}
        if (self.thread) |th| th.join();
        self.server.deinit(self.io);
        std.heap.page_allocator.destroy(self);
    }

    fn acceptLoop(self: *TestServer) void {
        var workers: [8]std.Thread = undefined;
        var count: usize = 0;
        defer for (workers[0..count]) |w| w.join();
        while (true) {
            const conn = self.server.accept(self.io) catch return;
            if (self.stop.load(.acquire) or count == workers.len) {
                conn.close(self.io);
                return;
            }
            _ = self.accepted.fetchAdd(1, .acq_rel);
            workers[count] = std.Thread.spawn(.{}, handleConn, .{ self, conn }) catch {
                conn.close(self.io);
                continue;
            };
            count += 1;
        }
    }

    fn handleConn(self: *TestServer, conn: std.Io.net.Stream) void {
        defer conn.close(self.io);
        var rbuf: [4096]u8 = undefined;
        var reader = conn.reader(self.io, &rbuf);
        var req_buf: [4096]u8 = undefined;
        var total: usize = 0;
        while (total < req_buf.len) {
            var vecs = [_][]u8{req_buf[total..]};
            const n = reader.interface.readVec(&vecs) catch break;
            if (n == 0) break;
            total += n;
            const got = req_buf[0..total];
            if (std.mem.indexOf(u8, got, "\r\n\r\n")) |sep| {
                const need_body = parseContentLength(got[0..sep]);
                if (total >= sep + 4 + need_body) break;
            }
        }
        const req = req_buf[0..total];
        var wbuf: [1024]u8 = undefined;
        var w = conn.writer(self.io, &wbuf);
        const is_health = std.mem.startsWith(u8, req, "GET /health ");
        switch (self.behavior) {
            .silent => self.holdUntilStop(),
            .partial_head => {
                w.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n") catch return;
                w.interface.flush() catch return;
                self.holdUntilStop();
            },
            .health_ok_stalled_chat => {
                if (is_health) {
                    w.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok") catch return;
                    w.interface.flush() catch return;
                } else {
                    w.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n{\"choices\":[") catch return;
                    w.interface.flush() catch return;
                    self.holdUntilStop();
                }
            },
            .ok, .reasoning_only => {
                if (is_health) {
                    w.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok") catch return;
                } else {
                    if (std.mem.indexOf(u8, req, "Bearer sk-probe") != null) self.saw_auth.store(true, .release);
                    if (std.mem.indexOf(u8, req, "\"max_tokens\":256") != null) self.saw_max_tokens_256.store(true, .release);
                    const body = if (self.behavior == .ok)
                        "{\"choices\":[{\"finish_reason\":\"stop\",\"message\":{\"role\":\"assistant\",\"content\":\"Ready.\"}}]}"
                    else
                        "{\"choices\":[{\"finish_reason\":\"length\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"thinking...\"}}]}";
                    w.interface.print("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch return;
                }
                w.interface.flush() catch return;
            },
        }
    }

    fn holdUntilStop(self: *TestServer) void {
        while (!self.stop.load(.acquire)) std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch return;
    }
};

fn parseContentLength(head: []const u8) usize {
    var it = std.mem.splitSequence(u8, head, "\r\n");
    while (it.next()) |line| {
        const prefix = "content-length:";
        if (line.len >= prefix.len and std.ascii.eqlIgnoreCase(line[0..prefix.len], prefix)) {
            return std.fmt.parseInt(usize, std.mem.trim(u8, line[prefix.len..], " \t"), 10) catch 0;
        }
    }
    return 0;
}

fn elapsedMs(io: std.Io, since: std.Io.Timestamp) i64 {
    return @intCast(@divTrunc(since.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds(), std.time.ns_per_ms));
}

test "run_check validateCompletionReply rejects empty, null, whitespace, and reasoning-only replies" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const invalid_cases = [_]struct { body: []const u8, needle: []const u8 }{
        .{ .body = "not json", .needle = "not valid JSON" },
        .{ .body = "[]", .needle = "not a JSON object" },
        .{ .body = "{}", .needle = "lacks choices" },
        .{ .body = "{\"choices\":[]}", .needle = "empty choices" },
        .{ .body = "{\"choices\":[null]}", .needle = "not an object" },
        .{ .body = "{\"choices\":[{}]}", .needle = "lacks message" },
        .{ .body = "{\"choices\":[{\"message\":null}]}", .needle = "message is invalid" },
        .{ .body = "{\"choices\":[{\"message\":{\"content\":\"\"}}]}", .needle = "empty answer content" },
        .{ .body = "{\"choices\":[{\"message\":{\"content\":\"   \\n\\t  \"}}]}", .needle = "empty answer content" },
        .{ .body = "{\"choices\":[{\"message\":{\"content\":null}}]}", .needle = "empty answer content" },
        .{ .body = "{\"choices\":[{\"message\":{\"content\":123}}]}", .needle = "content is invalid" },
        .{ .body = "{\"choices\":[{\"finish_reason\":\"length\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"Step 1\"}}]}", .needle = "only produced reasoning within 256 tokens" },
        .{ .body = "{\"choices\":[{\"finish_reason\":\"length\",\"message\":{\"role\":\"assistant\",\"content\":null,\"reasoning\":\"Step 1\"}}]}", .needle = "only produced reasoning within 256 tokens" },
    };
    for (invalid_cases) |c| {
        const problem = run_check.validateCompletionReply(a, c.body);
        try t.expect(problem != null);
        try t.expect(std.mem.indexOf(u8, problem.?, c.needle) != null);
    }

    const ok = run_check.validateCompletionReply(a, "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"Ready.\"}}]}");
    try t.expect(ok == null);
}

test "run_check probeEndpoint enforces 256-token budget, Bearer auth, and rejects reasoning-only over TCP" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    const ok_srv = try TestServer.start(io, .ok);
    defer ok_srv.shutdown();
    const ok_problem = try run_check.probeEndpoint(a, io, "127.0.0.1", ok_srv.port(), "Demo", "sk-probe", 5000);
    try t.expect(ok_problem == null);
    try t.expect(ok_srv.saw_auth.load(.acquire));
    try t.expect(ok_srv.saw_max_tokens_256.load(.acquire));

    const r_srv = try TestServer.start(io, .reasoning_only);
    defer r_srv.shutdown();
    const r_problem = try run_check.probeEndpoint(a, io, "127.0.0.1", r_srv.port(), "Demo", "sk-probe", 5000);
    try t.expect(r_problem != null);
    try t.expect(std.mem.indexOf(u8, r_problem.?, "only produced reasoning within 256 tokens") != null);
}

test "run_check probeEndpoint enforces real monotonic deadline on silent, cut-off, and stalled-chat servers" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    for ([_]ServerBehavior{ .silent, .partial_head, .health_ok_stalled_chat }) |behavior| {
        const srv = try TestServer.start(io, behavior);
        defer srv.shutdown();
        const began = std.Io.Clock.awake.now(io);
        const problem = try run_check.probeEndpoint(a, io, "127.0.0.1", srv.port(), "Demo", null, 350);
        const took = elapsedMs(io, began);
        try t.expect(problem != null);
        try t.expect(std.mem.indexOf(u8, problem.?, "timed out") != null);
        try t.expect(took >= 300 and took < 3500);
        try t.expect(srv.accepted.load(.acquire) >= 1);
    }

    const single_srv = try TestServer.start(io, .silent);
    defer single_srv.shutdown();
    var single: std.Io.Threaded = .init_single_threaded;
    const closed_problem = try run_check.probeEndpoint(a, single.io(), "127.0.0.1", single_srv.port(), "Demo", null, 350);
    try t.expect(closed_problem != null);
    try t.expect(std.mem.indexOf(u8, closed_problem.?, "bounded timeout runtime unavailable") != null);
    try t.expectEqual(@as(u32, 0), single_srv.accepted.load(.acquire));
}

test "run_check parseServingPort verifies served name, host match, and timestamped lines" {
    try t.expectEqual(@as(?u16, 45579), run_check.parseServingPort("[tensorfold] serving Demo at http://127.0.0.1:45579/v1 (sampling: greedy)", "Demo", "127.0.0.1"));
    try t.expectEqual(@as(?u16, 36483), run_check.parseServingPort("2026-10-30T18:54:04.123Z [tensorfold] serving Demo at http://[::1]:36483/v1 (sampling: greedy)", "Demo", "[::1]"));
    try t.expectEqual(@as(?u16, 36483), run_check.parseServingPort("[tensorfold] serving Demo at http://::1:36483/v1", "Demo", "[::1]"));
    try t.expectEqual(@as(?u16, null), run_check.parseServingPort("[tensorfold] serving Other at http://127.0.0.1:45579/v1", "Demo", "127.0.0.1"));
    try t.expectEqual(@as(?u16, null), run_check.parseServingPort("[tensorfold] serving Demo at http://203.0.113.5:45579/v1", "Demo", "127.0.0.1"));
    try t.expectEqual(@as(?u16, null), run_check.parseServingPort("[tensorfold] serving Demo at http://127.0.0.1:0/v1", "Demo", "127.0.0.1"));
}

test "run_check runCheckChild ties readiness to spawned child, rejects port collisions, and bounds stalls" {
    if (comptime builtin.os.tag == .windows) return;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    const occupant = try TestServer.start(io, .ok);
    defer occupant.shutdown();

    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const fail_argv = [_][]const u8{ "/bin/sh", "-c", "echo 'bind failed: address already in use' >&2; exit 1" };
    const rc_collide = try run_check.runCheckChild(a, io, &out.writer, &err_out.writer, null, &fail_argv, "127.0.0.1", occupant.port(), "Demo", "sk-probe", 4000);
    try t.expectEqual(@as(u8, 1), rc_collide);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "server exited before becoming ready") != null);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "address already in use") != null);
    try t.expectEqual(@as(u32, 0), occupant.accepted.load(.acquire));

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const ready_script = try std.fmt.allocPrint(a, "echo '[tensorfold] serving Demo at http://127.0.0.1:{d}/v1 (sampling: greedy)'; exec sleep 30", .{occupant.port()});
    const ok_argv = [_][]const u8{ "/bin/sh", "-c", ready_script };
    const rc_ok = try run_check.runCheckChild(a, io, &out.writer, &err_out.writer, null, &ok_argv, "127.0.0.1", 0, "Demo", "sk-probe", 5000);
    try t.expectEqual(@as(u8, 0), rc_ok);
    try t.expect(std.mem.indexOf(u8, out.written(), "Check passed: http://127.0.0.1:") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "server stopped") != null);
    try t.expect(occupant.accepted.load(.acquire) >= 2);

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const wrong_port: u16 = if (occupant.port() == 65535) 65534 else occupant.port() + 1;
    const rc_mismatch = try run_check.runCheckChild(a, io, &out.writer, &err_out.writer, null, &ok_argv, "127.0.0.1", wrong_port, "Demo", "sk-probe", 4000);
    try t.expectEqual(@as(u8, 1), rc_mismatch);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "expected") != null);

    const stall_srv = try TestServer.start(io, .health_ok_stalled_chat);
    defer stall_srv.shutdown();
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const stall_script = try std.fmt.allocPrint(a, "echo '[tensorfold] serving Demo at http://127.0.0.1:{d}/v1'; exec sleep 30", .{stall_srv.port()});
    const stall_argv = [_][]const u8{ "/bin/sh", "-c", stall_script };
    const began = std.Io.Clock.awake.now(io);
    const rc_stall = try run_check.runCheckChild(a, io, &out.writer, &err_out.writer, null, &stall_argv, "127.0.0.1", 0, "Demo", null, 400);
    const took = elapsedMs(io, began);
    try t.expectEqual(@as(u8, 1), rc_stall);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "timed out") != null);
    try t.expect(took >= 350 and took < 3500);

    const silent_srv = try TestServer.start(io, .silent);
    defer silent_srv.shutdown();
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const crash_script = try std.fmt.allocPrint(a, "echo '[tensorfold] serving Demo at http://127.0.0.1:{d}/v1'; sleep 0.05; exit 1", .{silent_srv.port()});
    const crash_argv = [_][]const u8{ "/bin/sh", "-c", crash_script };
    const crash_began = std.Io.Clock.awake.now(io);
    const rc_crash = try run_check.runCheckChild(a, io, &out.writer, &err_out.writer, null, &crash_argv, "127.0.0.1", 0, "Demo", null, 5000);
    try t.expectEqual(@as(u8, 1), rc_crash);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "server exited before completing check") != null);
    try t.expect(elapsedMs(io, crash_began) < 2500);
}
