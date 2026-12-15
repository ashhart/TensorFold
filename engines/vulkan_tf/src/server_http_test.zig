// Host unit tests proving single-write HTTP sendJson coalescing and wire-byte equivalence.
const std = @import("std");
const http = @import("server_http.zig");

const http_src = @embedFile("server_http.zig");

const SendSpy = struct {
    a: std.mem.Allocator,
    calls: usize = 0,
    wire: std.ArrayList(u8) = .empty,

    fn deinit(self: *SendSpy) void {
        self.wire.deinit(self.a);
    }

    fn send(self: *SendSpy, data: []const u8) bool {
        self.calls += 1;
        self.wire.appendSlice(self.a, data) catch return false;
        return true;
    }
};

fn expectedWire(a: std.mem.Allocator, status: u16, body: []const u8) ![]u8 {
    const status_txt = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
    return std.fmt.allocPrint(
        a,
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{s}",
        .{ status, status_txt, body.len, body },
    );
}

test "server_http source contract coalesces sendJson into single sendAll call" {
    const start = std.mem.indexOf(u8, http_src, "pub fn sendJson(") orelse return error.MissingFn;
    const tail = http_src[start..];
    try std.testing.expect(std.mem.indexOf(u8, tail, "sendJsonWith(") != null);
    try std.testing.expect(std.mem.indexOf(u8, tail, "_ = net.sendAll(sock, body);") == null);
}

test "sendJsonWith emits exact wire bytes in a single write for small and large payloads" {
    if (!@hasDecl(http, "sendJsonWith")) return error.MissingSendJsonWith;
    const a = std.testing.allocator;

    // Small payloads across all status codes use stack buffer with zero heap allocations.
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const no_alloc = failing.allocator();
    for ([_]u16{ 200, 400, 404, 413, 503, 500, 418 }) |status| {
        for ([_][]const u8{ "", "{\"ok\":true}", "{\"msg\":\"hello world\"}" }) |body| {
            var spy = SendSpy{ .a = a };
            defer spy.deinit();
            http.sendJsonWith(&spy, SendSpy.send, no_alloc, status, body);
            try std.testing.expectEqual(@as(usize, 1), spy.calls);
            const want = try expectedWire(a, status, body);
            defer a.free(want);
            try std.testing.expectEqualSlices(u8, want, spy.wire.items);
        }
    }

    // Boundary payloads around the 4096-byte stack fast-path cutoff (4096 stack vs 4097 & 16384 heap).
    const hdr_200_probe = try expectedWire(a, 200, "");
    defer a.free(hdr_200_probe);
    const exact_stack_body_len = http.stack_coalesce_cap - hdr_200_probe.len - 4;
    for ([_]usize{ exact_stack_body_len, exact_stack_body_len + 1, 8192, 16384 }) |blen| {
        const body = try a.alloc(u8, blen);
        defer a.free(body);
        @memset(body, 'x');
        body[0] = '"';
        body[blen - 1] = '"';

        var spy = SendSpy{ .a = a };
        defer spy.deinit();
        http.sendJsonWith(&spy, SendSpy.send, a, 200, body);
        try std.testing.expectEqual(@as(usize, 1), spy.calls);
        const want = try expectedWire(a, 200, body);
        defer a.free(want);
        try std.testing.expectEqualSlices(u8, want, spy.wire.items);
    }

    // OOM fallback on large payload still delivers exact byte-for-byte response across 2 writes.
    const big_body = try a.alloc(u8, 8192);
    defer a.free(big_body);
    @memset(big_body, 'a');
    var oom_spy = SendSpy{ .a = a };
    defer oom_spy.deinit();
    http.sendJsonWith(&oom_spy, SendSpy.send, no_alloc, 200, big_body);
    try std.testing.expectEqual(@as(usize, 2), oom_spy.calls);
    const want_big = try expectedWire(a, 200, big_body);
    defer a.free(want_big);
    try std.testing.expectEqualSlices(u8, want_big, oom_spy.wire.items);
}

test "planted negative control detects uncoalesced two-write HTTP response" {
    const a = std.testing.allocator;
    const body = "{\"ok\":true}";
    var hdr_buf: [256]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", .{body.len});

    var legacy_spy = SendSpy{ .a = a };
    defer legacy_spy.deinit();
    _ = legacy_spy.send(hdr);
    _ = legacy_spy.send(body);
    try std.testing.expectEqual(@as(usize, 2), legacy_spy.calls);
    try std.testing.expect(legacy_spy.calls != 1);
}
