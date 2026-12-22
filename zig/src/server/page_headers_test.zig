//! Real sockets: every HTML reply forbids framing, and the slide page names what it may load and reach.
const std = @import("std");
const auth = @import("auth.zig");
const http = @import("auth_scope_http_test.zig");
const KeyFile = @import("auth_scope_test.zig").KeyFile;
const myelin_opts = @import("myelin_build_options");
const t = std.testing;

fn get(h: *http.Harness, a: std.mem.Allocator, path: []const u8) ![]const u8 {
    const line = "GET {s} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer legacy-secret\r\nConnection: close\r\n\r\n";
    return h.exchange(a, try std.fmt.allocPrint(a, line, .{path}));
}

fn has(reply: []const u8, part: []const u8) bool {
    return std.mem.indexOf(u8, reply, part) != null;
}

test "security: every HTML reply forbids framing, and the slide page loads its pinned module and reaches this server only" {
    var file = try KeyFile.init("legacy: legacy-secret\n");
    defer file.deinit();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{}, "", file.path, false, &problem);
    defer keys.deinit();
    var engine: http.Engine = .{};
    var h: http.Harness = .{};
    try h.start(&engine, &keys);
    defer h.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const long = try std.mem.concat(a, u8, &.{ "GET /slide HTTP/1.1\r\nHost: localhost\r\nX-Pad: ", try a.alloc(u8, 70_000), "\r\n\r\n" });
    @memset(long[std.mem.indexOf(u8, long, "X-Pad: ").? + 7 ..][0..70_000], 'a');
    const paths: []const []const u8 = if (comptime myelin_opts.enabled)
        &.{ "/slide", "/myelin", "/dashboard", "" }
    else
        &.{ "/slide", "/dashboard", "" };
    for (paths) |path| {
        // the last one is the server's own error page, for a header line past its limit
        const reply = if (path.len > 0) try get(&h, a, path) else try h.exchange(a, long);
        errdefer std.debug.print("{s}: {s}\n", .{ path, reply[0..@min(reply.len, 400)] });
        try t.expect(has(reply, "Content-Type: text/html"));
        try t.expect(has(reply, "\r\nX-Frame-Options: DENY\r\n"));
        try t.expect(has(reply, "\r\nContent-Security-Policy: ") and has(reply, "frame-ancestors 'none'"));
        try t.expect(has(reply, "\r\nX-Content-Type-Options: nosniff\r\n"));
    }
    const slide = try get(&h, a, "/slide");
    const split = std.mem.indexOf(u8, slide, "\r\n\r\n").?;
    // the one outside script the policy admits is the module the page's import map pins
    const three = "https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.min.js";
    try t.expect(has(slide[0..split], "script-src 'self' 'unsafe-inline' " ++ three ++ ";"));
    try t.expect(has(slide[split..], "{\"imports\": {\"three\": \"" ++ three ++ "\"}"));
    try t.expect(has(slide[0..split], "default-src 'none';") and has(slide[0..split], "connect-src 'self';"));
    try t.expect(has(try get(&h, a, "/slide/data.js"), "\r\nX-Content-Type-Options: nosniff\r\n"));
}
