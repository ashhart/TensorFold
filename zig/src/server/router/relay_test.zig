//! Strict HTTP/1.1 response header and chunked transfer framing tests for ``serve --router`` relay.
const std = @import("std");
const relay = @import("relay.zig");
const parseHead = relay.parseHead;
const Chunked = relay.Chunked;

test "serve --router: parseHead rejects ambiguous or malformed framing and status lines" {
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
        "HTTP/1.1 9999 OK\r\n\r\n",
        "HTTP/1.1 99 OK\r\n\r\n",
        "HTTP/1.9 200 OK\r\n\r\n",
    };
    for (bad_heads) |h| try std.testing.expect(parseHead(h) == null);
}

test "serve --router: chunked framing rejects malformed delimiters, extensions and trailers" {
    const valid_bodies = [_][]const u8{
        "4 \r\nWiki\r\n0\r\n\r\n",
        "4 ;x=1\r\nWiki\r\n0\r\n\r\n",
        "4;flag\r\nWiki\r\n0\r\n\r\n",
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
