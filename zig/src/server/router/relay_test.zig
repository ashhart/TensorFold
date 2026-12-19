//! Strict HTTP/1.1 response header and chunked transfer framing tests for ``serve --router`` relay.
const std = @import("std");
const posix = std.posix;
const http_conn = @import("../http_conn.zig");
const relay = @import("relay.zig");
const parseHead = relay.parseHead;
const Chunked = relay.Chunked;

test "serve --router: parseHead rejects ambiguous or malformed framing and status lines" {
    const empty_reason = parseHead("HTTP/1.1 200 \r\n\r\n").?;
    try std.testing.expect(empty_reason.status == 200 and !empty_reason.close and !empty_reason.chunked);
    const with_reason = parseHead("HTTP/1.1 200 OK\r\n\r\n").?;
    try std.testing.expect(with_reason.status == 200 and !with_reason.close and !with_reason.chunked);
    const split_te = parseHead("HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n\r\n").?;
    try std.testing.expect(split_te.chunked and split_te.length == null);
    const param_te = parseHead("HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip; level=1, chunked\r\n\r\n").?;
    try std.testing.expect(param_te.chunked and param_te.length == null);
    const bad_heads = [_][]const u8{
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n",
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 10\r\n\r\n",
        "HTTP/1.1 200 OK\r\nContent-Length: 12\r\nContent-Length: 12\r\n\r\n",
        "HTTP/1.1 200 OK\r\nContent-Length: +5\r\n\r\n",
        "HTTP/1.1 200 OK\r\nContent-Length : 5\r\n\r\n",
        "HTTP/1.1 200 OK\r\nMalformedHeaderWithoutColon\r\n\r\n",
        "HTTP/1.1 200 OK\r\nBad(Name): 1\r\n\r\n",
        "HTTP/1.1 200 OK\x00\r\n\r\n",
        "HTTP/1.1 200 OK\r\nX-A: a\x00b\r\n\r\n",
        "HTTP/1.1 200 OK\r\nX-A: a\x07b\r\n\r\n",
        "HTTP/1.1 200 OK\r\nX-A: a\nb\r\n\r\n",
        "HTTP/1.1 200 OK\r\nX-A: a\rb\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: gzip\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, chunked\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: \r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: , chunked\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, \r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip,,chunked\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip; bad\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked; a=1\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: bad coding, chunked\r\n\r\n",
        "HTTP/1.1 200OK\r\n\r\n",
        "HTTP/1.1 200\tOK\r\n\r\n",
        "HTTP/1.1 200\r\n\r\n",
        "HTTP/1.1  200 OK\r\n\r\n",
        "HTTP/1.1 100 Continue\r\nContent-Length: 5\r\n\r\n",
        "HTTP/1.1 100 Continue\r\nTransfer-Encoding: chunked\r\n\r\n",
        "HTTP/1.1 9999 OK\r\n\r\n",
        "HTTP/1.1 99 OK\r\n\r\n",
        "HTTP/1.9 200 OK\r\n\r\n",
    };
    for (bad_heads) |h| try std.testing.expect(parseHead(h) == null);
}

test "serve --router: chunked framing rejects malformed delimiters, extensions and trailers" {
    const valid_bodies = [_][]const u8{
        "4 ;x=1\r\nWiki\r\n0\r\n\r\n",
        "4;flag\r\nWiki\r\n0\r\n\r\n",
        "4;a=\"x\"\r\nWiki\r\n0\r\n\r\n",
        "4;a=\"x\" ;b=2\r\nWiki\r\n0\r\n\r\n",
        "4;a=\"x;y \\\"z\\\"\";b=2\r\nWiki\r\n0\r\nX-Very-Long-Custom-Trailer-Header-Name: ok\r\n\r\n",
    };
    for (valid_bodies) |valid| {
        for (1..valid.len + 1) |cut| {
            var ok: Chunked = .{};
            try std.testing.expectEqual(cut, ok.feed(valid[0..cut]));
            try std.testing.expectEqual(valid.len - cut, ok.feed(valid[cut..]));
            try std.testing.expect(ok.phase == .done and !ok.bad);
        }
    }
    const bad_bodies = [_][]const u8{
        "4 \r\nWiki\r\n0\r\n\r\n",
        "4\t\r\nWiki\r\n0\r\n\r\n",
        "4;flag \r\nWiki\r\n0\r\n\r\n",
        "4;x=1 \r\nWiki\r\n0\r\n\r\n",
        "4;a=\"x\" \r\nWiki\r\n0\r\n\r\n",
        "4xyz\r\nWiki\r\n0\r\n\r\n",
        "4;x\ny\r\nWiki\r\n0\r\n\r\n",
        "4\nWiki\r\n0\r\n\r\n",
        "4\r\nWikiEXTRA\r\n0\r\n\r\n",
        "4\r\nWiki\n0\r\n\r\n",
        "0\r\nX-T: 1\n\r\n",
        "0\r\n\rX\r\n",
        "4;\r\nWiki\r\n0\r\n\r\n",
        "4;x=\r\nWiki\r\n0\r\n\r\n",
        "4;x=1 2\r\nWiki\r\n0\r\n\r\n",
        "4;x=\"unclosed\r\nWiki\r\n0\r\n\r\n",
        "4;x=a\x00b\r\nWiki\r\n0\r\n\r\n",
        "4;bad(ext)=1\r\nWiki\r\n0\r\n\r\n",
        "0\r\nNotAHeader\r\n\r\n",
        "0\r\nX-T : 1\r\n\r\n",
        "0\r\n: 1\r\n\r\n",
        "0\r\nBad(Name): 1\r\n\r\n",
        "0\r\nX-T: a\x00b\r\n\r\n",
        "0\r\nX-T: a\x07b\r\n\r\n",
        "0\r\nContent-Length: 5\r\n\r\n",
        "0\r\nTransfer-Encoding: chunked\r\n\r\n",
        "0\r\nConnection: close\r\n\r\n",
    };
    for (bad_bodies) |body| {
        var bad: Chunked = .{};
        _ = bad.feed(body);
        try std.testing.expect(bad.bad);
    }
}

fn runRelayFixture(upstream: []const u8, written: *std.ArrayList(u8)) !relay.Result {
    const gpa = std.testing.allocator;
    var fds: [2]posix.fd_t = undefined;
    if (std.c.socketpair(posix.AF.UNIX, posix.SOCK.STREAM, 0, &fds) != 0) return error.SocketPair;
    defer _ = posix.system.close(fds[0]);
    var at: usize = 0;
    while (at < upstream.len) {
        const rc = posix.system.write(fds[1], upstream[at..].ptr, upstream.len - at);
        if (posix.errno(rc) != .SUCCESS) {
            _ = posix.system.close(fds[1]);
            return error.WriteFailed;
        }
        at += @intCast(rc);
    }
    _ = posix.system.close(fds[1]);

    const Sink = struct {
        gpa: std.mem.Allocator,
        out: *std.ArrayList(u8),
        fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.out.appendSlice(self.gpa, bytes) catch return error.Closed;
        }
        fn gone(_: *anyopaque) bool {
            return false;
        }
    };
    var sink: Sink = .{ .gpa = gpa, .out = written };
    var conn = try http_conn.Conn.init(gpa, -1, "127.0.0.1");
    defer conn.deinit();
    conn.method = "GET";
    conn.close = false;
    conn.write_hooks = .{ .ctx = &sink, .write = Sink.write };
    conn.gone_hook = .{ .ctx = &sink, .call = Sink.gone };
    return relay.relay(&conn, fds[0], .{ .idle_ms = 2000 });
}

test "serve --router: relay handles 1xx interim heads boundedly and rejects 101" {
    const gpa = std.testing.allocator;
    const final = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";

    var out1: std.ArrayList(u8) = .empty;
    defer out1.deinit(gpa);
    const r1 = try runRelayFixture("HTTP/1.1 100 Continue\r\n\r\n" ++ final, &out1);
    try std.testing.expectEqual(relay.Outcome.done, r1.outcome);
    try std.testing.expectEqual(@as(u16, 200), r1.status);
    try std.testing.expectEqualStrings(final, out1.items);

    var out2: std.ArrayList(u8) = .empty;
    defer out2.deinit(gpa);
    const two_interim = "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 103 Early Hints\r\nLink: </a.js>\r\n\r\n" ++ final;
    const r2 = try runRelayFixture(two_interim, &out2);
    try std.testing.expectEqual(relay.Outcome.done, r2.outcome);
    try std.testing.expectEqual(@as(u16, 200), r2.status);
    try std.testing.expectEqualStrings(final, out2.items);

    const nine_interim = "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 100 Continue\r\n\r\n";
    const rejected = [_][]const u8{
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n",
        "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 101 Switching Protocols\r\n\r\n",
        "HTTP/1.1 100 Continue\r\n\r\n",
        nine_interim ++ final,
    };
    for (rejected) |fixture| {
        var out_bad: std.ArrayList(u8) = .empty;
        defer out_bad.deinit(gpa);
        const r = try runRelayFixture(fixture, &out_bad);
        try std.testing.expectEqual(relay.Outcome.no_reply, r.outcome);
        try std.testing.expectEqual(@as(usize, 0), out_bad.items.len);
    }
}
