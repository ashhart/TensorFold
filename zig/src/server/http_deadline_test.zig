//! Pipelined requests on one stream: each head gets its own budget from its own start, after the body before it.
const std = @import("std");
const http = @import("http_conn.zig");
const body = @import("http_body.zig");
const Slow = @import("http_limits_test.zig").Slow;
const testing = std.testing;

test "http deadline: a head pipelined behind a body is read in a fresh head budget once the body is done" {
    var slow: Slow = .{ .fragments = &.{ "POST /a HTTP/1.1\r\nContent-Length: 2\r\n\r\na", "bGET /b HTTP/1.1\r\n\r\n" }, .delays = &.{ 0, 90 } };
    var c = try slow.conn();
    defer c.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try testing.expectEqual(http.Outcome.ready, try c.readRequest(arena.allocator(), false));
    try testing.expectEqualStrings("/a", c.path);
    const first = try body.read(&c, arena.allocator(), body.limit);
    try testing.expectEqualStrings("ab", first.ok);
    try testing.expect(c.budget.phase == .none);
    // the next head is already buffered, so its budget is a head's, started now, not the idle wait
    try testing.expectEqual(http.Outcome.ready, try c.readRequest(arena.allocator(), true));
    try testing.expectEqualStrings("/b", c.path);
    try testing.expect(c.budget.phase == .none and !c.close);
}

test "http deadline: a pipelined head split across reads keeps one total deadline from its start" {
    const fragments = [_][]const u8{ "POST /a HTTP/1.1\r\nContent-Length: 2\r\n\r\nabGET /b", " HTTP/1.1\r\n", "X: 1\r\n", "\r\n" };
    for ([_]i32{ 30, 60 }, [_]http.Outcome{ .ready, .handled }) |delay, want| {
        var slow: Slow = .{ .fragments = &fragments, .delays = &.{ 0, delay, delay, 0 } };
        var c = try slow.conn();
        defer c.deinit();
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        try testing.expectEqual(http.Outcome.ready, try c.readRequest(arena.allocator(), false));
        try testing.expectEqualStrings("ab", (try body.read(&c, arena.allocator(), body.limit)).ok);
        const start = slow.ms;
        // 2 x 30 ms fits the 100 ms head budget; 2 x 60 ms is answered at 100 ms, though each read brings bytes
        try testing.expectEqual(want, try c.readRequest(arena.allocator(), true));
        if (want == .ready) try testing.expectEqualStrings("/b", c.path) else try testing.expect(c.close and slow.ms - start == 100);
    }
}

test "HTTP limits: Connection header honors close in token lists and repeated headers" {
    const cases = [_]struct { req: []const u8, close: bool }{
        .{ .req = "GET /a HTTP/1.1\r\nConnection: keep-alive, close\r\n\r\n", .close = true },
        .{ .req = "GET /a HTTP/1.1\r\nConnection: keep-alive\r\nConnection: close\r\n\r\n", .close = true },
        .{ .req = "GET /a HTTP/1.1\r\nConnection: close\r\nConnection: keep-alive\r\n\r\n", .close = true },
        .{ .req = "GET /a HTTP/1.0\r\nConnection: upgrade, keep-alive\r\n\r\n", .close = false },
        .{ .req = "GET /a HTTP/1.0\r\nConnection: upgrade, keep-alive, close\r\n\r\n", .close = true },
        .{ .req = "GET /a HTTP/1.1\r\nConnection: upgrade\r\n\r\n", .close = false },
    };
    for (cases) |case| {
        var slow: Slow = .{ .fragments = &.{case.req}, .delays = &.{0} };
        var c = try slow.conn();
        defer c.deinit();
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        try testing.expectEqual(http.Outcome.ready, try c.readRequest(arena.allocator(), false));
        try testing.expectEqual(case.close, c.close);
    }
}
