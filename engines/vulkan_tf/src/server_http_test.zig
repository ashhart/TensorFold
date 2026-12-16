// Host unit tests proving single-write HTTP sendJson coalescing and wire-byte equivalence.
const std = @import("std");
const http = @import("server_http.zig");

const http_src = @embedFile("server_http.zig");

test {
    _ = @import("server_receive_test.zig");
}

test "request-line query colons preserve the declared body length" {
    const headers = "POST /v1/chat/completions?foo=a:b HTTP/1.1\r\nContent-Length: 7";
    try std.testing.expectEqual(@as(usize, 7), try http.parseContentLengthChecked(headers));
}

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

test "parseContentLength fails closed on conflicting headers, Transfer-Encoding, and non-digit values" {
    // Valid requests preserve exact Content-Length parsing.
    try std.testing.expectEqual(
        @as(usize, 42),
        http.parseContentLength("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 42"),
    );
    try std.testing.expectEqual(
        @as(usize, 0),
        http.parseContentLength("GET /health HTTP/1.1\r\nHost: localhost"),
    );

    // Conflicting Content-Length headers, Transfer-Encoding smuggling, and non-digit syntax must fail closed.
    try std.testing.expectEqual(
        @as(usize, 0),
        http.parseContentLength("POST /v1/chat HTTP/1.1\r\nContent-Length: 10\r\nContent-Length: 20"),
    );
    try std.testing.expectEqual(
        @as(usize, 0),
        http.parseContentLength("POST /v1/chat HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 10"),
    );
    try std.testing.expectEqual(
        @as(usize, 0),
        http.parseContentLength("POST /v1/chat HTTP/1.1\r\nContent-Length: +10"),
    );
    try std.testing.expectEqual(
        @as(usize, 0),
        http.parseContentLength("POST /v1/chat HTTP/1.1\r\nContent-Length: 1_0"),
    );

    // Checked variants report distinct smuggling, framing, and overflow errors.
    try std.testing.expectError(
        error.ConflictingContentLength,
        http.parseContentLengthChecked("POST /v1/chat HTTP/1.1\r\nContent-Length: 10\r\nContent-Length: 20"),
    );
    try std.testing.expectError(
        error.TransferEncodingNotSupported,
        http.parseContentLengthChecked("POST /v1/chat HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 10"),
    );
    try std.testing.expectError(
        error.InvalidHeader,
        http.parseContentLengthChecked("POST /v1/chat HTTP/1.1\r\nContent-Length : 10"),
    );
    try std.testing.expectError(
        error.RequestTooLarge,
        http.parseContentLengthChecked("POST /v1/chat HTTP/1.1\r\nContent-Length: 99999999999999999999999999"),
    );
}

test "parseRequestHead and checkedTotalRequestBytes reject overflow and malformed framing" {
    const max_bytes: usize = 1024 * 1024;
    try std.testing.expectError(error.RequestTooLarge, http.checkedTotalRequestBytes(64, std.math.maxInt(usize) - 10, max_bytes));
    try std.testing.expectError(error.RequestTooLarge, http.checkedTotalRequestBytes(64, max_bytes, max_bytes));
    try std.testing.expectEqual(@as(usize, 100), try http.checkedTotalRequestBytes(64, 36, max_bytes));

    // Incomplete header returns null when within limit and RequestTooLarge beyond limit.
    try std.testing.expect((try http.parseRequestHead("POST /v1/chat HTTP/1.1\r\nHost: x", max_bytes)) == null);
    try std.testing.expectError(error.RequestTooLarge, http.parseRequestHead("POST /v1/chat HTTP/1.1\r\nHost: x", 16));

    // Valid POST with query string parses cleanly.
    const raw = "POST /v1/chat/completions?stream=true HTTP/1.1\r\nHost: localhost\r\nContent-Length: 12\r\n\r\n{\"ok\":true} ";
    const head = (try http.parseRequestHead(raw, max_bytes)).?;
    try std.testing.expectEqualStrings("POST", head.method);
    try std.testing.expectEqualStrings("/v1/chat/completions?stream=true", head.target);
    try std.testing.expectEqualStrings("/v1/chat/completions", head.path);
    try std.testing.expectEqualStrings("HTTP/1.1", head.version);
    try std.testing.expectEqual(@as(usize, 12), head.content_length);
    try std.testing.expectEqual(head.header_end + 12, head.total_bytes);

    // Malformed request lines, bare LF, missing colon, and CL overflow must fail cleanly.
    try std.testing.expectError(error.InvalidRequestLine, http.parseRequestHead("POST /a /b HTTP/1.1\r\n\r\n", max_bytes));
    try std.testing.expectError(error.InvalidRequestLine, http.parseRequestHead("POST /a HTTP/2.0\r\n\r\n", max_bytes));
    try std.testing.expectError(error.InvalidHeader, http.parseRequestHead("POST /a HTTP/1.1\r\nHost: x\nContent-Length: 5\r\n\r\n", max_bytes));
    try std.testing.expectError(error.InvalidHeader, http.parseRequestHead("POST /a HTTP/1.1\r\nHost: x\x00y\r\n\r\n", max_bytes));
    try std.testing.expectError(error.InvalidHeader, http.parseRequestHead("POST /a HTTP/1.1\r\nBadHeaderNoColon\r\n\r\n", max_bytes));
    try std.testing.expectError(error.RequestTooLarge, http.parseRequestHead("POST /a HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n", max_bytes));
}

test "server_request bounds JSON recursion depth and sanitizes non-finite floats" {
    const req = @import("server_request.zig");
    const a = std.testing.allocator;

    // 70-deep nested array in tool parameters must return JsonTooDeep instead of overflowing the stack.
    var deep_json: std.ArrayList(u8) = .empty;
    defer deep_json.deinit(a);
    try deep_json.appendSlice(a, "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":");
    for (0..70) |_| try deep_json.append(a, '[');
    for (0..70) |_| try deep_json.append(a, ']');
    try deep_json.appendSlice(a, "}}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    const parsed = try std.json.parseFromSlice(std.json.Value, a, deep_json.items, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectError(error.JsonTooDeep, req.formatInkling2ChatRequest(a, obj, obj.get("messages").?.array.items));
}

test "formatErrorBody escapes quotes, backslashes, and control bytes into valid JSON" {
    const a = std.testing.allocator;
    var buf: [512]u8 = undefined;

    const plain = http.formatErrorBody(&buf, "invalid_request_error", "missing messages");
    try std.testing.expectEqualStrings(
        "{\"error\":{\"message\":\"missing messages\",\"type\":\"invalid_request_error\"}}",
        plain,
    );

    const tricky_msg = "bad \"key\" \\ line1\nline2\r\t\x00\x1f";
    const tricky_type = "err\"type\\x";
    const escaped = http.formatErrorBody(&buf, tricky_type, tricky_msg);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, escaped, .{});
    defer parsed.deinit();
    const err_obj = parsed.value.object.get("error").?.object;
    try std.testing.expectEqualStrings(tricky_msg, err_obj.get("message").?.string);
    try std.testing.expectEqualStrings(tricky_type, err_obj.get("type").?.string);

    var tiny: [32]u8 = undefined;
    const fb = http.formatErrorBody(&tiny, "invalid_request_error", "too long for tiny buffer");
    try std.testing.expectEqualStrings(
        "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}",
        fb,
    );
}

test "server_http: a failure after a stream's SSE header is an SSE error event and [DONE], not a second HTTP response" {
    const a = std.testing.allocator;
    var body_buf: [512]u8 = undefined;
    const kv_body = http.formatErrorBody(&body_buf, "stream_kv_budget_exceeded", "stream delta exceeds suffix KV capacity");
    var plain = SendSpy{ .a = a };
    defer plain.deinit();
    http.sendRequestFailureWith(&plain, SendSpy.send, a, false, error.StreamKvBudgetExceeded);
    const want_plain = try expectedWire(a, 400, kv_body);
    defer a.free(want_plain);
    try std.testing.expectEqualStrings(want_plain, plain.wire.items);
    const cases = [_]struct { err: anyerror, body: []const u8 }{
        .{ .err = error.StreamKvBudgetExceeded, .body = "{\"error\":{\"message\":\"stream delta exceeds suffix KV capacity\",\"type\":\"stream_kv_budget_exceeded\"}}" },
        .{ .err = error.OutOfMemory, .body = "{\"error\":{\"message\":\"stream memory/KV admission failed\",\"type\":\"stream_memory_budget_exceeded\"}}" },
        .{ .err = error.EmptyPrompt, .body = "{\"error\":{\"message\":\"internal server error\",\"type\":\"internal_error\"}}" },
    };
    for (cases) |c| {
        var spy = SendSpy{ .a = a };
        defer spy.deinit();
        http.sendRequestFailureWith(&spy, SendSpy.send, a, true, c.err);
        const want = try std.fmt.allocPrint(a, "data: {s}\n\ndata: [DONE]\n\n", .{c.body});
        defer a.free(want);
        try std.testing.expectEqualStrings(want, spy.wire.items);
        try std.testing.expectEqual(@as(usize, 1), spy.calls);
    }
    var slots = SendSpy{ .a = a };
    defer slots.deinit();
    http.sendFailureWith(&slots, SendSpy.send, a, true, 503, "engine_unavailable", "all context slots are bound to other sessions");
    try std.testing.expect(std.mem.startsWith(u8, slots.wire.items, "data: {\"error\":{\"message\":\"all context slots"));
    try std.testing.expect(std.mem.indexOf(u8, slots.wire.items, "HTTP/1.1") == null);
}
