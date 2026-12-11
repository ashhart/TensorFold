//! HTTP-1: an allocation failure while a request body is read closes the keep-alive connection.
const std = @import("std");
const testing = std.testing;
const http = @import("http_conn.zig");
const http_body = @import("http_body.zig");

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

        // Request-scoped arena matches production; failing alloc #1 triggers body OOM and must set c.close = true.
        var body_arena = std.heap.ArenaAllocator.init(a);
        defer body_arena.deinit();
        var failing = std.testing.FailingAllocator.init(body_arena.allocator(), .{ .fail_index = 1 });
        const res = http_body.read(&c, failing.allocator(), http_body.limit);
        try testing.expectError(error.OutOfMemory, res);
        try testing.expect(c.close);
    }
}
