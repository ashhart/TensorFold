//! HTTP-1: an allocation failure while a request body is read closes the keep-alive connection.
const std = @import("std");
const testing = std.testing;
const http = @import("http_conn.zig");
const http_body = @import("http_body.zig");

test "HTTP-1: a bodyless request does not allocate while checking framing" {
    var c = try http.Conn.init(testing.allocator, -1, "127.0.0.1");
    defer c.deinit();
    c.close = false;
    var no_alloc = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });

    const unframed = try http_body.read(&c, no_alloc.allocator(), http_body.unread_limit);
    try testing.expectEqualStrings("", unframed.ok);
    var headers = [_]http.Header{.{ .name = "Content-Length", .value = "0" }};
    c.headers = &headers;
    const empty = try http_body.read(&c, no_alloc.allocator(), http_body.limit);
    try testing.expectEqualStrings("", empty.ok);
    try testing.expect(!c.close);
}

test "HTTP-1: body cap refusals still report the requested limit" {
    var c = try http.Conn.init(testing.allocator, -1, "127.0.0.1");
    defer c.deinit();
    var headers = [_]http.Header{.{ .name = "Content-Length", .value = "33" }};
    c.headers = &headers;
    c.close = false;
    const fixed = try http_body.read(&c, testing.allocator, 32);
    defer testing.allocator.free(fixed.refused);
    try testing.expectEqualStrings("request body exceeds the 32 bytes limit", fixed.refused);
    try testing.expect(c.close);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    headers[0] = .{ .name = "Transfer-Encoding", .value = "chunked" };
    c.version = "HTTP/1.1";
    c.close = false;
    @memcpy(c.buf[0..6], "1001\r\n");
    c.end = 6;
    const chunked = try http_body.read(&c, arena.allocator(), 4096);
    try testing.expectEqualStrings("request body exceeds the 4 KiB limit", chunked.refused);
    try testing.expect(c.close);
}

test "HTTP-1: OOM during fixed-length or chunked body read marks connection closed" {
    const a = testing.allocator;
    for ([_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 64\r\n\r\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxGET /next HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n20\r\nyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy\r\n0\r\n\r\n",
    }) |wire| {
        var c = try http.Conn.init(a, -1, "127.0.0.1");
        defer c.deinit();
        const Reader = struct {
            data: []const u8,
            pos: usize = 0,
            fn now(_: *anyopaque) i64 {
                return 0;
            }
            fn read(ctx: *anyopaque, dst: []u8, _: i32) error{ Closed, Timeout }!usize {
                const r: *@This() = @ptrCast(@alignCast(ctx));
                const n = @min(dst.len, r.data.len - r.pos);
                if (n == 0) return error.Closed;
                @memcpy(dst[0..n], r.data[r.pos..][0..n]);
                r.pos += n;
                return n;
            }
        };
        var rdr: Reader = .{ .data = wire };
        c.read_hooks = .{ .ctx = &rdr, .read = Reader.read, .now = Reader.now };
        var head_arena = std.heap.ArenaAllocator.init(a);
        defer head_arena.deinit();
        try testing.expectEqual(http.Outcome.ready, try c.readRequest(head_arena.allocator(), false));
        try testing.expect(!c.close);

        // The first body or chunk metadata allocation must still close the connection on OOM.
        var body_arena = std.heap.ArenaAllocator.init(a);
        defer body_arena.deinit();
        var failing = std.testing.FailingAllocator.init(body_arena.allocator(), .{ .fail_index = 0 });
        const res = http_body.read(&c, failing.allocator(), http_body.limit);
        try testing.expectError(error.OutOfMemory, res);
        try testing.expect(c.close);
    }
}
