//! Single-write HTTP JSON framing, strict request-head parsing, and JSON helpers for mlx_tf.
const std = @import("std");
const origin = @import("server_origin.zig");

pub const stack_frame_bytes: usize = 4096;
pub const max_request_bytes: usize = 16 * 1024 * 1024;
pub const request_timeout_ms: f64 = 30_000.0;

pub const RequestHeadError = error{
    InvalidRequestLine,
    InvalidHeader,
    UnsupportedTransferEncoding,
    InvalidContentLength,
    ConflictingContentLength,
    PayloadTooLarge,
};

pub const ReadRequestError = RequestHeadError || error{
    OutOfMemory,
    RequestTooLarge,
    IncompleteBody,
    RequestTimeout,
};

pub const ByteSpan = struct {
    start: usize,
    len: usize,

    pub fn slice(self: ByteSpan, buf: []const u8) []const u8 {
        if (self.start > buf.len or self.len > buf.len - self.start) return &.{};
        return buf[self.start .. self.start + self.len];
    }
};

pub const RequestHead = struct {
    method_span: ByteSpan,
    path_span: ByteSpan,
    content_length: usize,

    pub fn method(self: RequestHead, buf: []const u8) []const u8 {
        return self.method_span.slice(buf);
    }

    pub fn path(self: RequestHead, buf: []const u8) []const u8 {
        return self.path_span.slice(buf);
    }
};

pub const FramedRequest = struct {
    head: RequestHead,
    header_end: usize,

    pub fn method(self: FramedRequest, buf: []const u8) []const u8 {
        return self.head.method(buf);
    }

    pub fn path(self: FramedRequest, buf: []const u8) []const u8 {
        return self.head.path(buf);
    }

    pub fn body(self: FramedRequest, buf: []const u8) []const u8 {
        return sliceRequestBody(buf, self.header_end, self.head.content_length);
    }
};

pub fn statusText(status: u16) []const u8 {
    return switch (status) {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
}

pub fn formatJsonHeader(buf: []u8, status: u16, body_len: usize) ![]const u8 {
    return std.fmt.bufPrint(
        buf,
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n{s}Connection: close\r\n\r\n",
        .{ status, statusText(status), body_len, origin.corsLines() },
    );
}

/// Coalesce HTTP header + JSON body into a single writeAll call via stack fast path or heap fallback.
pub fn sendJsonWith(a: std.mem.Allocator, writer: anytype, status: u16, body: []const u8) void {
    var stack_buf: [stack_frame_bytes]u8 = undefined;
    const hdr = formatJsonHeader(&stack_buf, status, body.len) catch return;
    const total = std.math.add(usize, hdr.len, body.len) catch {
        _ = writer.writeAll(hdr);
        _ = writer.writeAll(body);
        return;
    };
    if (total <= stack_buf.len) {
        @memcpy(stack_buf[hdr.len..total], body);
        _ = writer.writeAll(stack_buf[0..total]);
        return;
    }
    if (a.alloc(u8, total)) |frame| {
        defer a.free(frame);
        @memcpy(frame[0..hdr.len], hdr);
        @memcpy(frame[hdr.len..total], body);
        _ = writer.writeAll(frame);
        return;
    } else |_| {}
    _ = writer.writeAll(hdr);
    _ = writer.writeAll(body);
}

fn isTokenChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or switch (ch) {
        '!', '#', '$', '%', '&', '\'', '*', '+', '-', '.', '^', '_', '`', '|', '~' => true,
        else => false,
    };
}

fn parseStrictDecimalUsize(raw: []const u8) ?usize {
    if (raw.len == 0) return null;
    var acc: usize = 0;
    for (raw) |ch| {
        if (ch < '0' or ch > '9') return null;
        acc = std.math.mul(usize, acc, 10) catch return null;
        acc = std.math.add(usize, acc, ch - '0') catch return null;
    }
    return acc;
}

/// Strictly validate HTTP/1.x request line, header syntax, Transfer-Encoding refusal, and Content-Length.
pub fn parseRequestHead(headers: []const u8, max_body_bytes: usize) RequestHeadError!RequestHead {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    const first_line = lines.next() orelse return error.InvalidRequestLine;
    if (first_line.len == 0) return error.InvalidRequestLine;

    const sp1 = std.mem.indexOfScalar(u8, first_line, ' ') orelse return error.InvalidRequestLine;
    const method = first_line[0..sp1];
    if (method.len == 0) return error.InvalidRequestLine;
    for (method) |ch| if (!isTokenChar(ch)) return error.InvalidRequestLine;

    const rest = first_line[sp1 + 1 ..];
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse return error.InvalidRequestLine;
    const raw_target = rest[0..sp2];
    const version = rest[sp2 + 1 ..];
    if (raw_target.len == 0) return error.InvalidRequestLine;
    for (raw_target) |ch| if (ch <= 0x20 or ch == 0x7F) return error.InvalidRequestLine;
    if (!std.mem.eql(u8, version, "HTTP/1.1") and !std.mem.eql(u8, version, "HTTP/1.0")) {
        return error.InvalidRequestLine;
    }

    var seen_cl: ?usize = null;
    while (lines.next()) |line| {
        if (line.len == 0) return error.InvalidHeader;
        if (line[0] == ' ' or line[0] == '\t') return error.InvalidHeader;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.InvalidHeader;
        const name = line[0..colon];
        if (name.len == 0) return error.InvalidHeader;
        for (name) |ch| if (!isTokenChar(ch)) return error.InvalidHeader;

        const val_raw = line[colon + 1 ..];
        for (val_raw) |ch| if (ch == 0 or ch == '\r' or ch == '\n') return error.InvalidHeader;
        const val = std.mem.trim(u8, val_raw, " \t");

        if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            return error.UnsupportedTransferEncoding;
        }
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            const parsed_cl = parseStrictDecimalUsize(val) orelse return error.InvalidContentLength;
            if (seen_cl) |prev| {
                if (prev != parsed_cl) return error.ConflictingContentLength;
            } else {
                seen_cl = parsed_cl;
            }
        }
    }

    const cl = seen_cl orelse 0;
    if (cl > max_body_bytes) return error.PayloadTooLarge;
    const path_len = std.mem.indexOfScalar(u8, raw_target, '?') orelse raw_target.len;
    return .{
        .method_span = .{ .start = 0, .len = sp1 },
        .path_span = .{ .start = sp1 + 1, .len = path_len },
        .content_length = cl,
    };
}

fn zeroClock(_: void) f64 {
    return 0.0;
}

/// Incrementally read HTTP headers and body into `req_buf`; offsets stay valid across buffer growth.
pub fn readRequestWith(
    a: std.mem.Allocator,
    reader: anytype,
    req_buf: *std.ArrayList(u8),
    max_bytes: usize,
) ReadRequestError!?FramedRequest {
    return readRequestWithDeadline(a, reader, req_buf, max_bytes, std.math.inf(f64), {}, zeroClock);
}

/// Incrementally read HTTP headers and body with an overall wall-clock deadline in milliseconds.
pub fn readRequestWithDeadline(
    a: std.mem.Allocator,
    reader: anytype,
    req_buf: *std.ArrayList(u8),
    max_bytes: usize,
    timeout_ms: f64,
    clock_ctx: anytype,
    comptime nowMsFn: anytype,
) ReadRequestError!?FramedRequest {
    var chunk: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var req_head: ?RequestHead = null;
    const start_ms = nowMsFn(clock_ctx);
    // Bytes before this offset cannot begin the header terminator, so each read searches only what it could complete.
    var scan_from: usize = 0;

    while (true) {
        if (nowMsFn(clock_ctx) - start_ms > timeout_ms) return error.RequestTimeout;
        const n = reader.readSome(&chunk);
        if (n == 0) break;
        if (nowMsFn(clock_ctx) - start_ms > timeout_ms) return error.RequestTimeout;
        try req_buf.appendSlice(a, chunk[0..n]);
        if (header_end == null) {
            if (std.mem.indexOfPos(u8, req_buf.items, scan_from, "\r\n\r\n")) |pos| {
                header_end = pos + 4;
                req_head = try parseRequestHead(req_buf.items[0..pos], max_bytes);
            } else {
                scan_from = req_buf.items.len -| 3;
            }
        }
        if (header_end) |he| {
            if (hasCompleteBody(req_buf.items.len, he, req_head.?.content_length)) break;
        }
        // Only an unterminated head is capped here: a parsed head has already bounded the body by Content-Length.
        if (header_end == null and req_buf.items.len > max_bytes) return error.RequestTooLarge;
    }

    const he = header_end orelse return null;
    const head = req_head orelse return null;
    // A peer that closes before sending Content-Length bytes sent an incomplete message, never a shorter request.
    if (!hasCompleteBody(req_buf.items.len, he, head.content_length)) return error.IncompleteBody;
    return .{ .head = head, .header_end = he };
}

fn appendBuf(buf: []u8, pos: *usize, s: []const u8) bool {
    if (s.len > buf.len - pos.*) return false;
    @memcpy(buf[pos.* .. pos.* + s.len], s);
    pos.* += s.len;
    return true;
}

fn appendEscapedBuf(buf: []u8, pos: *usize, s: []const u8) bool {
    for (s) |ch| {
        const ok = switch (ch) {
            '"' => appendBuf(buf, pos, "\\\""),
            '\\' => appendBuf(buf, pos, "\\\\"),
            '\n' => appendBuf(buf, pos, "\\n"),
            '\r' => appendBuf(buf, pos, "\\r"),
            '\t' => appendBuf(buf, pos, "\\t"),
            0x00...0x08, 0x0B, 0x0C, 0x0E...0x1F => blk: {
                var esc: [6]u8 = undefined;
                const e = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{ch}) catch unreachable;
                break :blk appendBuf(buf, pos, e);
            },
            else => appendBuf(buf, pos, &[_]u8{ch}),
        };
        if (!ok) return false;
    }
    return true;
}

/// Format a JSON error response body with full JSON string escaping.
pub fn formatErrorJson(buf: []u8, err_type: []const u8, msg: []const u8) []const u8 {
    const fallback = "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}";
    var pos: usize = 0;
    if (!appendBuf(buf, &pos, "{\"error\":{\"message\":\"")) return fallback;
    if (!appendEscapedBuf(buf, &pos, msg)) return fallback;
    if (!appendBuf(buf, &pos, "\",\"type\":\"")) return fallback;
    if (!appendEscapedBuf(buf, &pos, err_type)) return fallback;
    if (!appendBuf(buf, &pos, "\"}}")) return fallback;
    return buf[0..pos];
}

pub fn jsonSafeUsize(val: std.json.Value, fallback: usize) usize {
    return switch (val) {
        .integer => |i| std.math.cast(usize, i) orelse fallback,
        else => fallback,
    };
}

pub fn jsonSafeF32(val: std.json.Value, fallback: f32) f32 {
    const out: f32 = switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => return fallback,
    };
    return if (std.math.isFinite(out)) out else fallback;
}

pub fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return parseStrictDecimalUsize(val) orelse 0;
        }
    }
    return 0;
}

pub fn hasCompleteBody(buf_len: usize, header_end: usize, content_len: usize) bool {
    return buf_len >= header_end and (buf_len - header_end) >= content_len;
}

pub fn sliceRequestBody(buf: []const u8, header_end: usize, content_len: usize) []const u8 {
    if (header_end >= buf.len) return &.{};
    const avail = buf.len - header_end;
    return buf[header_end .. header_end + @min(avail, content_len)];
}

const MockWriter = struct {
    a: std.mem.Allocator,
    writes: usize = 0,
    bytes: std.ArrayList(u8) = .empty,

    fn deinit(self: *MockWriter) void {
        self.bytes.deinit(self.a);
    }

    pub fn writeAll(self: *MockWriter, data: []const u8) bool {
        self.writes += 1;
        self.bytes.appendSlice(self.a, data) catch return false;
        return true;
    }
};

fn legacyWireBytes(a: std.mem.Allocator, status: u16, body: []const u8) ![]u8 {
    var hdr_buf: [256]u8 = undefined;
    const hdr = try formatJsonHeader(&hdr_buf, status, body.len);
    const out = try a.alloc(u8, hdr.len + body.len);
    @memcpy(out[0..hdr.len], hdr);
    @memcpy(out[hdr.len..], body);
    return out;
}

test "sendJsonWith coalesces small stack payloads into 1 write with 0 heap allocs" {
    const a = std.testing.allocator;
    var fail_alloc = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    for ([_]u16{ 200, 400, 404, 413, 500, 503 }) |st| {
        var mw = MockWriter{ .a = a };
        defer mw.deinit();
        const body = "{\"status\":\"ok\"}";
        sendJsonWith(fail_alloc.allocator(), &mw, st, body);
        try std.testing.expectEqual(@as(usize, 1), mw.writes);
        const want = try legacyWireBytes(a, st, body);
        defer a.free(want);
        try std.testing.expectEqualSlices(u8, want, mw.bytes.items);
    }
}

test "sendJsonWith coalesces >4KiB payloads via heap and falls back cleanly on OOM" {
    const a = std.testing.allocator;
    const big = try a.alloc(u8, 6000);
    defer a.free(big);
    @memset(big, 'x');
    const want = try legacyWireBytes(a, 200, big);
    defer a.free(want);

    var mw_heap = MockWriter{ .a = a };
    defer mw_heap.deinit();
    sendJsonWith(a, &mw_heap, 200, big);
    try std.testing.expectEqual(@as(usize, 1), mw_heap.writes);
    try std.testing.expectEqualSlices(u8, want, mw_heap.bytes.items);

    var oom = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var mw_oom = MockWriter{ .a = a };
    defer mw_oom.deinit();
    sendJsonWith(oom.allocator(), &mw_oom, 200, big);
    try std.testing.expectEqual(@as(usize, 2), mw_oom.writes);
    try std.testing.expectEqualSlices(u8, want, mw_oom.bytes.items);
}

test "Content-Length helpers resist maxInt(usize) overflow and slice exact bodies" {
    const hdr = "POST /v1/completions HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n{}";
    const he = std.mem.indexOf(u8, hdr, "\r\n\r\n").? + 4;
    const cl = parseContentLength(hdr[0 .. he - 4]);
    try std.testing.expectEqual(std.math.maxInt(usize), cl);
    try std.testing.expect(!hasCompleteBody(hdr.len, he, cl));
    try std.testing.expectEqualStrings("{}", sliceRequestBody(hdr, he, cl));

    const ok_hdr = "POST /v1/completions HTTP/1.1\r\ncontent-length: 5\r\n\r\nhelloEXTRA";
    const ok_he = std.mem.indexOf(u8, ok_hdr, "\r\n\r\n").? + 4;
    const ok_cl = parseContentLength(ok_hdr[0 .. ok_he - 4]);
    try std.testing.expectEqual(@as(usize, 5), ok_cl);
    try std.testing.expect(hasCompleteBody(ok_hdr.len, ok_he, ok_cl));
    try std.testing.expectEqualStrings("hello", sliceRequestBody(ok_hdr, ok_he, ok_cl));
}

test "statusText reports exact HTTP reason phrases for 413 and 503" {
    try std.testing.expectEqualStrings("Payload Too Large", statusText(413));
    try std.testing.expectEqualStrings("Service Unavailable", statusText(503));
}

test "parseRequestHead refuses smuggling, malformed headers, and oversized payloads" {
    const valid_hdr = "POST /v1/chat/completions?foo=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 12\r\nContent-Length: 12";
    const ok = try parseRequestHead(valid_hdr, max_request_bytes);
    try std.testing.expectEqualStrings("POST", ok.method(valid_hdr));
    try std.testing.expectEqualStrings("/v1/chat/completions", ok.path(valid_hdr));
    try std.testing.expectEqual(@as(usize, 12), ok.content_length);

    try std.testing.expectError(
        error.UnsupportedTransferEncoding,
        parseRequestHead("POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked", max_request_bytes),
    );
    try std.testing.expectError(
        error.ConflictingContentLength,
        parseRequestHead("POST /v1/completions HTTP/1.1\r\nContent-Length: 4\r\nContent-Length: 8", max_request_bytes),
    );
    for ([_][]const u8{
        "POST /v1/completions HTTP/1.1\r\nContent-Length: abc",
        "POST /v1/completions HTTP/1.1\r\nContent-Length: -5",
        "POST /v1/completions HTTP/1.1\r\nContent-Length: +5",
        "POST /v1/completions HTTP/1.1\r\nContent-Length: 10, 20",
        "POST /v1/completions HTTP/1.1\r\nContent-Length: 999999999999999999999999999",
    }) |bad_cl| {
        try std.testing.expectError(error.InvalidContentLength, parseRequestHead(bad_cl, max_request_bytes));
    }
    try std.testing.expectError(
        error.PayloadTooLarge,
        parseRequestHead("POST /v1/completions HTTP/1.1\r\nContent-Length: 1025", 1024),
    );
    for ([_][]const u8{
        "POST /v1/completions HTTP/2.0",
        "POST /bad path HTTP/1.1",
        "BAD METHOD /v1/models HTTP/1.1",
    }) |bad_rl| {
        try std.testing.expectError(error.InvalidRequestLine, parseRequestHead(bad_rl, max_request_bytes));
    }
    for ([_][]const u8{
        "GET /health HTTP/1.1\r\n obs-fold: value",
        "GET /health HTTP/1.1\r\nBad Header : value",
        "GET /health HTTP/1.1\r\nMissingColon",
    }) |bad_hdr| {
        try std.testing.expectError(error.InvalidHeader, parseRequestHead(bad_hdr, max_request_bytes));
    }
}

test "formatErrorJson escapes special characters and jsonSafe helpers guard bounds" {
    const a = std.testing.allocator;
    var buf: [512]u8 = undefined;
    const raw = formatErrorJson(&buf, "invalid_request_error", "bad \"quote\" \\\n\t\x01");
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const err_obj = parsed.value.object.get("error").?.object;
    try std.testing.expectEqualStrings("bad \"quote\" \\\n\t\x01", err_obj.get("message").?.string);
    try std.testing.expectEqualStrings("invalid_request_error", err_obj.get("type").?.string);

    var tiny: [16]u8 = undefined;
    try std.testing.expectEqualStrings(
        "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}",
        formatErrorJson(&tiny, "invalid_request_error", "overflow"),
    );

    try std.testing.expectEqual(@as(usize, 42), jsonSafeUsize(.{ .integer = -1 }, 42));
    try std.testing.expectEqual(@as(usize, 7), jsonSafeUsize(.{ .integer = 7 }, 42));
    try std.testing.expectEqual(@as(f32, 0.5), jsonSafeF32(.{ .float = 1e40 }, 0.5));
    try std.testing.expectEqual(@as(f32, 0.5), jsonSafeF32(.{ .float = -1e40 }, 0.5));
    try std.testing.expectEqual(@as(f32, 0.25), jsonSafeF32(.{ .float = 0.25 }, 0.5));
}

const FragmentReader = struct {
    data: []const u8,
    pos: usize = 0,
    first_chunk_len: usize,
    next_chunk_len: usize,
    req_buf: ?*const std.ArrayList(u8) = null,
    ptr_after_first: ?usize = null,
    reads: usize = 0,

    pub fn readSome(self: *FragmentReader, dst: []u8) usize {
        if (self.reads == 1) {
            if (self.req_buf) |rb| self.ptr_after_first = @intFromPtr(rb.items.ptr);
        }
        if (self.pos >= self.data.len) return 0;
        const step = if (self.reads == 0) self.first_chunk_len else self.next_chunk_len;
        const n = @min(@min(dst.len, step), self.data.len - self.pos);
        @memcpy(dst[0..n], self.data[self.pos .. self.pos + n]);
        self.pos += n;
        self.reads += 1;
        return n;
    }
};

test "readRequestWith frames a request within the body limit the same way however its reads are split" {
    const a = std.testing.allocator;
    const body: [60]u8 = @splat('x');
    const wire = "POST /v1/completions HTTP/1.1\r\nContent-Length: 60\r\n\r\n" ++ body;
    for ([_]usize{ 128, 16, 1 }) |step| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        var reader = FragmentReader{ .data = wire, .first_chunk_len = step, .next_chunk_len = step };
        const got = readRequestWith(a, &reader, &buf, 64) catch |err| return std.testing.expectEqual(@as(?ReadRequestError, null), err);
        const framed = got orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings(&body, framed.body(buf.items));
    }
}

test "readRequestWith keeps method and path valid across req_buf reallocation during fragmented body reads" {
    const a = std.testing.allocator;
    const body_len: usize = 65536;
    const body_src = try a.alloc(u8, body_len);
    defer a.free(body_src);
    for (body_src, 0..) |*b, i| b.* = @intCast('a' + (i % 26));

    const head_bytes = try std.fmt.allocPrint(
        a,
        "POST /v1/chat/completions?stream=false HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n",
        .{body_len},
    );
    defer a.free(head_bytes);

    const wire = try a.alloc(u8, head_bytes.len + body_len);
    defer a.free(wire);
    @memcpy(wire[0..head_bytes.len], head_bytes);
    @memcpy(wire[head_bytes.len..], body_src);

    var req_buf: std.ArrayList(u8) = .empty;
    defer req_buf.deinit(a);
    var reader = FragmentReader{
        .data = wire,
        .first_chunk_len = head_bytes.len,
        .next_chunk_len = 512,
        .req_buf = &req_buf,
    };

    const framed = (try readRequestWith(a, &reader, &req_buf, max_request_bytes)) orelse return error.TestUnexpectedResult;
    try std.testing.expect(reader.ptr_after_first != null);
    try std.testing.expect(@intFromPtr(req_buf.items.ptr) != reader.ptr_after_first.?);
    try std.testing.expectEqualStrings("POST", framed.method(req_buf.items));
    try std.testing.expectEqualStrings("/v1/chat/completions", framed.path(req_buf.items));
    try std.testing.expectEqualSlices(u8, body_src, framed.body(req_buf.items));

    // Early framing errors and oversized unterminated heads refuse before reading a full payload.
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(a);
    var te_reader = FragmentReader{
        .data = "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        .first_chunk_len = 128,
        .next_chunk_len = 128,
    };
    try std.testing.expectError(
        error.UnsupportedTransferEncoding,
        readRequestWith(a, &te_reader, &err_buf, max_request_bytes),
    );

    err_buf.clearRetainingCapacity();
    var big_hdr: [160]u8 = @splat('a');
    const big_prefix = "POST /v1/completions HTTP/1.1\r\nX-Pad: ";
    @memcpy(big_hdr[0..big_prefix.len], big_prefix);
    var big_reader = FragmentReader{
        .data = &big_hdr,
        .first_chunk_len = 64,
        .next_chunk_len = 64,
    };
    try std.testing.expectError(error.RequestTooLarge, readRequestWith(a, &big_reader, &err_buf, 64));
}

test "readRequestWith refuses a body cut short of its Content-Length instead of serving the prefix" {
    const a = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var short = FragmentReader{
        .data = "POST /v1/completions HTTP/1.1\r\nContent-Length: 64\r\n\r\n{\"prompt\":\"hi\"}",
        .first_chunk_len = 16,
        .next_chunk_len = 16,
    };
    try std.testing.expectError(error.IncompleteBody, readRequestWith(a, &short, &buf, max_request_bytes));

    buf.clearRetainingCapacity();
    var whole = FragmentReader{
        .data = "POST /v1/completions HTTP/1.1\r\nContent-Length: 15\r\n\r\n{\"prompt\":\"hi\"}",
        .first_chunk_len = 16,
        .next_chunk_len = 16,
    };
    const framed = (try readRequestWith(a, &whole, &buf, max_request_bytes)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("{\"prompt\":\"hi\"}", framed.body(buf.items));
}
