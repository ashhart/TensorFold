//! HTTP headers, JSON responses and errors for the Vulkan server.
const net = @import("server_net.zig").net;
const std = @import("std");
const origin = @import("server_origin.zig");

pub const HttpParseError = error{
    InvalidRequestLine,
    InvalidHeader,
    ConflictingContentLength,
    TransferEncodingNotSupported,
    RequestTooLarge,
};

pub const RequestHead = struct {
    method: []const u8,
    target: []const u8,
    path: []const u8,
    version: []const u8,
    content_length: usize,
    header_end: usize,
    total_bytes: usize,
    /// The request line and headers as received, for the Host and Origin check.
    head: []const u8 = "",
};

fn isTokenChar(c: u8) bool {
    return switch (c) {
        '0'...'9', 'a'...'z', 'A'...'Z', '!', '#', '$', '%', '&', '\'', '*', '+', '-', '.', '^', '_', '`', '|', '~' => true,
        else => false,
    };
}

fn parseDecimalUsize(raw: []const u8) HttpParseError!usize {
    if (raw.len == 0) return error.InvalidHeader;
    var val: usize = 0;
    for (raw) |c| {
        if (c < '0' or c > '9') return error.InvalidHeader;
        val = std.math.mul(usize, val, 10) catch return error.RequestTooLarge;
        val = std.math.add(usize, val, c - '0') catch return error.RequestTooLarge;
    }
    return val;
}

pub fn checkedTotalRequestBytes(header_end: usize, content_len: usize, max_bytes: usize) HttpParseError!usize {
    const total = std.math.add(usize, header_end, content_len) catch return error.RequestTooLarge;
    if (total > max_bytes) return error.RequestTooLarge;
    return total;
}

fn parseHeaderLines(headers: []const u8, skip_request_line: bool) HttpParseError!usize {
    var seen_cl = false;
    var cl_val: usize = 0;
    var line_idx: usize = 0;
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| : (line_idx += 1) {
        if (std.mem.indexOfAny(u8, line, "\r\n") != null) return error.InvalidHeader;
        if (line.len == 0) {
            if (line_idx == 0 and !skip_request_line) return 0;
            return error.InvalidHeader;
        }
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse {
            if (line_idx == 0 and skip_request_line) continue;
            return error.InvalidHeader;
        };
        if (line_idx == 0 and skip_request_line) continue;
        const name = line[0..colon];
        if (name.len == 0) return error.InvalidHeader;
        for (name) |c| {
            if (!isTokenChar(c)) return error.InvalidHeader;
        }
        const raw_field = line[colon + 1 ..];
        for (raw_field) |c| {
            if (c == 0) return error.InvalidHeader;
        }
        if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            return error.TransferEncodingNotSupported;
        }
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            if (seen_cl) return error.ConflictingContentLength;
            const raw_val = std.mem.trim(u8, raw_field, " \t");
            cl_val = try parseDecimalUsize(raw_val);
            seen_cl = true;
        }
    }
    return cl_val;
}

const RequestLine = struct { method: []const u8, target: []const u8, path: []const u8, version: []const u8 };

fn parseRequestLine(first_line: []const u8) HttpParseError!RequestLine {
    var parts = std.mem.splitScalar(u8, first_line, ' ');
    const method = parts.next() orelse return error.InvalidRequestLine;
    const target = parts.next() orelse return error.InvalidRequestLine;
    const version = parts.next() orelse return error.InvalidRequestLine;
    if (parts.next() != null) return error.InvalidRequestLine;

    if (method.len == 0 or target.len == 0) return error.InvalidRequestLine;
    for (method) |c| {
        if (!isTokenChar(c)) return error.InvalidRequestLine;
    }
    for (target) |c| {
        if (c <= 0x20 or c >= 0x7F) return error.InvalidRequestLine;
    }
    if (!std.mem.eql(u8, version, "HTTP/1.1") and !std.mem.eql(u8, version, "HTTP/1.0")) {
        return error.InvalidRequestLine;
    }

    const path = if (std.mem.indexOfScalar(u8, target, '?')) |q| target[0..q] else target;
    return .{ .method = method, .target = target, .path = path, .version = version };
}

pub fn parseContentLengthChecked(headers: []const u8) HttpParseError!usize {
    if (headers.len == 0) return 0;
    const first_end = std.mem.indexOf(u8, headers, "\r\n") orelse headers.len;
    const has_req_line = if (parseRequestLine(headers[0..first_end])) |_| true else |_| false;
    return parseHeaderLines(headers, has_req_line);
}

pub fn parseContentLength(headers: []const u8) usize {
    return parseContentLengthChecked(headers) catch 0;
}

pub fn parseRequestHead(raw: []const u8, max_bytes: usize) HttpParseError!?RequestHead {
    const pos = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse {
        if (raw.len > max_bytes) return error.RequestTooLarge;
        return null;
    };
    const header_end = std.math.add(usize, pos, 4) catch return error.RequestTooLarge;
    if (header_end > max_bytes) return error.RequestTooLarge;

    const head_bytes = raw[0..pos];
    const line_end = std.mem.indexOf(u8, head_bytes, "\r\n") orelse head_bytes.len;
    const first_line = head_bytes[0..line_end];
    if (std.mem.indexOfAny(u8, first_line, "\r\n") != null) return error.InvalidRequestLine;

    const line = try parseRequestLine(first_line);

    const content_len = if (line_end < head_bytes.len)
        try parseHeaderLines(head_bytes[line_end + 2 ..], false)
    else
        0;
    const total_bytes = try checkedTotalRequestBytes(header_end, content_len, max_bytes);

    return .{
        .method = line.method,
        .target = line.target,
        .path = line.path,
        .version = line.version,
        .content_length = content_len,
        .header_end = header_end,
        .total_bytes = total_bytes,
        .head = raw[0..header_end],
    };
}

const fallback_error_body = "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}";

fn writeEscapedJsonStr(buf: []u8, pos: *usize, s: []const u8) error{NoSpaceLeft}!void {
    const hex = "0123456789abcdef";
    for (s) |c| {
        const esc: []const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            0x08 => "\\b",
            0x0c => "\\f",
            else => {
                if (c < 0x20) {
                    if (pos.* + 6 > buf.len) return error.NoSpaceLeft;
                    buf[pos.*..][0..6].* = .{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0x0f] };
                    pos.* += 6;
                    continue;
                }
                if (pos.* + 1 > buf.len) return error.NoSpaceLeft;
                buf[pos.*] = c;
                pos.* += 1;
                continue;
            },
        };
        if (pos.* + esc.len > buf.len) return error.NoSpaceLeft;
        @memcpy(buf[pos.*..][0..esc.len], esc);
        pos.* += esc.len;
    }
}

/// Formats a JSON error envelope with RFC 8259 string escaping, falling back safely if `buf` is too small.
pub fn formatErrorBody(buf: []u8, err_type: []const u8, msg: []const u8) []const u8 {
    const p0 = "{\"error\":{\"message\":\"";
    const p1 = "\",\"type\":\"";
    const p2 = "\"}}";
    var pos: usize = 0;
    if (buf.len < p0.len) return fallback_error_body;
    @memcpy(buf[pos..][0..p0.len], p0);
    pos += p0.len;
    writeEscapedJsonStr(buf, &pos, msg) catch return fallback_error_body;
    if (pos + p1.len > buf.len) return fallback_error_body;
    @memcpy(buf[pos..][0..p1.len], p1);
    pos += p1.len;
    writeEscapedJsonStr(buf, &pos, err_type) catch return fallback_error_body;
    if (pos + p2.len > buf.len) return fallback_error_body;
    @memcpy(buf[pos..][0..p2.len], p2);
    pos += p2.len;
    return buf[0..pos];
}

pub fn sendError(sock: net.Socket, status: u16, err_type: []const u8, msg: []const u8) void {
    var buf: [512]u8 = undefined;
    sendJson(sock, status, formatErrorBody(&buf, err_type, msg));
}

/// After a stream's SSE header, a failure is an SSE error event and [DONE], never a second HTTP response.
pub fn sendFailureWith(
    ctx: anytype,
    comptime sendFn: fn (@TypeOf(ctx), []const u8) bool,
    a: std.mem.Allocator,
    streaming: bool,
    status: u16,
    err_type: []const u8,
    msg: []const u8,
) void {
    var buf: [512]u8 = undefined;
    const body = formatErrorBody(&buf, err_type, msg);
    if (!streaming) return sendJsonWith(ctx, sendFn, a, status, body);
    var sse: [buf.len + 32]u8 = undefined;
    _ = sendFn(ctx, std.fmt.bufPrint(&sse, "data: {s}\n\ndata: [DONE]\n\n", .{body}) catch return);
}

pub fn sendFailure(sock: net.Socket, streaming: bool, status: u16, err_type: []const u8, msg: []const u8) void {
    sendFailureWith(sock, net.sendAll, std.heap.c_allocator, streaming, status, err_type, msg);
}

/// The reply for a handler error; device-memory failures with recorded details are reported by the caller.
pub fn sendRequestFailureWith(ctx: anytype, comptime sendFn: fn (@TypeOf(ctx), []const u8) bool, a: std.mem.Allocator, streaming: bool, err: anyerror) void {
    const r: struct { u16, []const u8, []const u8 } = switch (err) {
        error.OutOfDeviceMemory => .{ 503, "out_of_memory", "device memory exhausted; allocation details unavailable" },
        error.OutOfMemory, error.StreamMemoryBudgetExceeded => .{ 503, "stream_memory_budget_exceeded", "stream memory/KV admission failed" },
        error.StreamKvBudgetExceeded => .{ 400, "stream_kv_budget_exceeded", "stream delta exceeds suffix KV capacity" },
        else => .{ 500, "internal_error", "internal server error" },
    };
    sendFailureWith(ctx, sendFn, a, streaming, r[0], r[1], r[2]);
}

pub const stack_coalesce_cap: usize = 4096;

pub fn sendJsonWith(
    ctx: anytype,
    comptime sendFn: fn (@TypeOf(ctx), []const u8) bool,
    a: std.mem.Allocator,
    status: u16,
    body: []const u8,
) void {
    var stack_buf: [stack_coalesce_cap]u8 = undefined;
    const status_txt = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
    const hdr = std.fmt.bufPrint(stack_buf[0..256], "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n{s}Connection: close\r\n\r\n", .{
        status, status_txt, body.len, origin.corsLines(),
    }) catch return;

    // Fast path: coalesce header and small body into the stack buffer with zero heap allocation.
    const total = std.math.add(usize, hdr.len, body.len) catch {
        if (sendFn(ctx, hdr)) _ = sendFn(ctx, body);
        return;
    };
    if (total <= stack_buf.len) {
        @memcpy(stack_buf[hdr.len..total], body);
        _ = sendFn(ctx, stack_buf[0..total]);
        return;
    }

    // Large body fallback: coalesce into one heap buffer so TCP sends a single write.
    const heap_buf = a.alloc(u8, total) catch {
        if (sendFn(ctx, hdr)) _ = sendFn(ctx, body);
        return;
    };
    defer a.free(heap_buf);
    @memcpy(heap_buf[0..hdr.len], hdr);
    @memcpy(heap_buf[hdr.len..total], body);
    _ = sendFn(ctx, heap_buf);
}

pub fn sendJson(sock: net.Socket, status: u16, body: []const u8) void {
    sendJsonWith(sock, net.sendAll, std.heap.c_allocator, status, body);
}
