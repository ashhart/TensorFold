//! Exercise the exact serving receive/dispatch boundary with fragmented input and an observable route callback.
const std = @import("std");
const t = std.testing;
const server = @import("server.zig");
const http = @import("server_http.zig");
const request = @import("server_request.zig");
const Feed = struct {
    bytes: []const u8,
    chunk: usize,
    offset: usize = 0,
    fn recv(self: *@This(), out: []u8) isize {
        const n = @min(self.bytes.len - self.offset, self.chunk, out.len);
        @memcpy(out[0..n], self.bytes[self.offset..][0..n]);
        self.offset += n;
        return @intCast(n);
    }
};
const Route = struct {
    calls: usize = 0,
    body: std.ArrayList(u8) = .empty,
    format: bool = false,
    rendered: ?[]u8 = null,
    fn deinit(self: *@This()) void {
        self.body.deinit(t.allocator);
        if (self.rendered) |s| t.allocator.free(s);
    }
    fn dispatch(self: *@This(), head: http.RequestHead, body: []const u8) !void {
        self.calls += 1;
        try t.expectEqualStrings("POST", head.method);
        try t.expectEqualStrings("/v1/chat/completions", head.path);
        try t.expectEqual(body.len, head.content_length);
        try self.body.appendSlice(t.allocator, body);
        if (self.format) {
            const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, body, .{});
            defer parsed.deinit();
            const obj = parsed.value.object;
            self.rendered = try request.formatInkling2ChatRequest(t.allocator, obj, obj.get("messages").?.array.items);
        }
    }
};

fn wire(target: []const u8, body: []const u8) ![]u8 {
    return std.fmt.allocPrint(t.allocator, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ target, body.len, body });
}

test "HTTP reception: full bodies and query colons survive every input split before one route dispatch" {
    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"a:b\"}]}";
    for ([_][]const u8{ "/v1/chat/completions", "/v1/chat/completions?foo=a:b" }) |target| {
        const raw = try wire(target, body);
        defer t.allocator.free(raw);
        for ([_]usize{ 1, 7, raw.len - body.len, 8192 }) |chunk| {
            var feed: Feed = .{ .bytes = raw, .chunk = chunk };
            var route: Route = .{};
            defer route.deinit();
            try server.receiveAndDispatch(t.allocator, &feed, Feed.recv, raw.len, &route, Route.dispatch);
            try t.expectEqual(@as(usize, 1), route.calls);
            try t.expectEqualStrings(body, route.body.items);
            try t.expectEqual(@as(usize, body.len), try http.parseContentLengthChecked(raw[0 .. raw.len - body.len - 4]));
        }
    }
}

test "HTTP reception: framing failures and incomplete bodies refuse before the route callback" {
    const cases = .{
        .{ "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx", error.ConflictingContentLength },
        .{ "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nxx", error.ConflictingContentLength },
        .{ "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", error.TransferEncodingNotSupported },
        .{ "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: +1\r\n\r\nx", error.InvalidHeader },
        .{ "POST /v1/chat/completions HTTP/1.1\r\nContent-Length : 1\r\n\r\nx", error.InvalidHeader },
        .{ "POST /v1/chat/completions HTTP/2.0\r\n\r\n", error.InvalidRequestLine },
        .{ "POST /v1/chat/completions HTTP/1.1\r\nHost: x\nBad: y\r\n\r\n", error.InvalidHeader },
        .{ "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 4\r\n\r\nabc", error.IncompleteRequest },
        .{ "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost", error.IncompleteRequest },
    };
    inline for (cases) |case| {
        var feed: Feed = .{ .bytes = case[0], .chunk = 1 };
        var route: Route = .{};
        defer route.deinit();
        try t.expectError(case[1], server.receiveAndDispatch(t.allocator, &feed, Feed.recv, 4096, &route, Route.dispatch));
        try t.expectEqual(@as(usize, 0), route.calls);
    }
}

test "HTTP reception: total-size overflow and per-backend byte limits refuse before dispatch" {
    const overflow = try std.fmt.allocPrint(t.allocator, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {d}\r\n\r\n", .{std.math.maxInt(usize)});
    defer t.allocator.free(overflow);
    const raw = try wire("/v1/chat/completions", "12345");
    defer t.allocator.free(raw);
    for ([_][]const u8{ overflow, raw }) |bytes| {
        var feed: Feed = .{ .bytes = bytes, .chunk = bytes.len };
        var route: Route = .{};
        defer route.deinit();
        const max = if (bytes.ptr == raw.ptr) raw.len - 1 else std.math.maxInt(usize);
        try t.expectError(error.RequestTooLarge, server.receiveAndDispatch(t.allocator, &feed, Feed.recv, max, &route, Route.dispatch));
        try t.expectEqual(@as(usize, 0), route.calls);
    }
}

test "HTTP reception: tool-JSON depth boundaries reach the real formatter with complete bodies" {
    for ([_]usize{ 63, 64, 65, 70 }) |depth| {
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(t.allocator);
        try body.appendSlice(t.allocator, "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":");
        for (0..depth) |_| try body.append(t.allocator, '[');
        try body.append(t.allocator, '0');
        for (0..depth) |_| try body.append(t.allocator, ']');
        try body.appendSlice(t.allocator, "}}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        const raw = try wire("/v1/chat/completions?foo=a:b", body.items);
        defer t.allocator.free(raw);
        var feed: Feed = .{ .bytes = raw, .chunk = 7 };
        var route: Route = .{ .format = true };
        defer route.deinit();
        if (depth <= 64) {
            try server.receiveAndDispatch(t.allocator, &feed, Feed.recv, raw.len, &route, Route.dispatch);
            try t.expect(route.rendered != null);
        } else {
            try t.expectError(error.JsonTooDeep, server.receiveAndDispatch(t.allocator, &feed, Feed.recv, raw.len, &route, Route.dispatch));
        }
        try t.expectEqual(@as(usize, 1), route.calls);
        try t.expectEqualStrings(body.items, route.body.items);
    }
}

test "request formatter: non-finite numbers become null while finite values and ordering stay exact" {
    const text = "{\"tools\":[{\"function\":{\"name\":\"f\",\"parameters\":{\"positive_inf\":0,\"nan\":0,\"finite\":1.5,\"negative_inf\":0}}}],\"messages\":[]}";
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, text, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    var params = obj.get("tools").?.array.items[0].object.get("function").?.object.get("parameters").?.object;
    params.getPtr("positive_inf").?.* = .{ .float = std.math.inf(f64) };
    params.getPtr("negative_inf").?.* = .{ .float = -std.math.inf(f64) };
    params.getPtr("nan").?.* = .{ .float = std.math.nan(f64) };
    const rendered = try request.formatInkling2ChatRequest(t.allocator, obj, &.{});
    defer t.allocator.free(rendered);
    const expected = "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"\",\"name\":\"f\",\"parameters\":{\"finite\":1.5,\"nan\":null,\"negative_inf\":null,\"positive_inf\":null},\"type\":\"function\"}]<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";
    try t.expectEqualStrings(expected, rendered);
}

test "HTTP receive source contract: the serving handler uses the checked transport boundary" {
    const source = @embedFile("server.zig");
    try t.expect(std.mem.indexOf(u8, source, "receiveAndDispatch(self.a, sock, net.recvChunk") != null);
    try t.expect(std.mem.indexOf(u8, source, "parseContentLength(") == null);
    try t.expect(std.mem.indexOf(u8, source, "http.parseRequestHead(request.items, max_bytes)") != null);
    try t.expect(std.mem.indexOf(u8, source, "http.checkedTotalRequestBytes(request.items.len, n, max_bytes)") != null);
}

test "HTTP reception: a trickling client past the overall receive deadline fails with RequestTimeout" {
    const FakeClock = struct {
        ms: f64 = 0.0,
        step: f64,
        fn now(self: *@This()) f64 {
            const cur = self.ms;
            self.ms += self.step;
            return cur;
        }
    };
    const raw = try wire("/v1/chat/completions", "{\"messages\":[]}");
    defer t.allocator.free(raw);

    var slow_feed: Feed = .{ .bytes = raw, .chunk = 1 };
    var slow_clock: FakeClock = .{ .step = 100.0 };
    var slow_route: Route = .{};
    defer slow_route.deinit();
    try t.expectError(
        error.RequestTimeout,
        server.receiveAndDispatchWithDeadline(t.allocator, &slow_feed, Feed.recv, raw.len, 250.0, &slow_clock, FakeClock.now, &slow_route, Route.dispatch),
    );
    try t.expectEqual(@as(usize, 0), slow_route.calls);

    var fast_feed: Feed = .{ .bytes = raw, .chunk = 16 };
    var fast_clock: FakeClock = .{ .step = 10.0 };
    var fast_route: Route = .{};
    defer fast_route.deinit();
    try server.receiveAndDispatchWithDeadline(t.allocator, &fast_feed, Feed.recv, raw.len, 5000.0, &fast_clock, FakeClock.now, &fast_route, Route.dispatch);
    try t.expectEqual(@as(usize, 1), fast_route.calls);
}
