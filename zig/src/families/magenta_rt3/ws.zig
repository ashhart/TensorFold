//! Zero-dependency HTTP/1.1 and RFC 6455 WebSocket helpers for magenta-rt3-server.
const std = @import("std");
const posix = @import("sys").posix;

const ws_guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

pub const HttpRequest = struct {
    method: []const u8,
    path: []const u8,
    ws_key: ?[]const u8 = null,
    upgrade_ws: bool = false,
    content_length: usize = 0,
    header_end: usize = 0,
};

pub const WsOpcode = enum(u4) {
    cont = 0x0,
    text = 0x1,
    binary = 0x2,
    close = 0x8,
    ping = 0x9,
    pong = 0xA,
    _,
};

pub const WsFrame = struct {
    opcode: WsOpcode,
    payload: []u8,
};

/// Compute RFC 6455 Sec-WebSocket-Accept from Sec-WebSocket-Key.
pub fn wsAcceptKey(key: []const u8) [28]u8 {
    var sha = std.crypto.hash.Sha1.init(.{});
    sha.update(key);
    sha.update(ws_guid);
    var out: [28]u8 = undefined;
    _ = std.base64.standard.Encoder.encode(&out, &sha.finalResult());
    return out;
}

/// Parse an HTTP/1.1 request header block terminated by `\r\n\r\n`.
pub fn parseHttpRequest(buf: []const u8) !?HttpRequest {
    const end_idx = std.mem.indexOf(u8, buf, "\r\n\r\n") orelse return null;
    const head = buf[0..end_idx];
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    const req_line = lines.next() orelse return error.BadHttpRequest;
    var parts = std.mem.tokenizeScalar(u8, req_line, ' ');
    const method = parts.next() orelse return error.BadHttpRequest;
    const raw_path = parts.next() orelse return error.BadHttpRequest;
    const path = if (std.mem.indexOfScalar(u8, raw_path, '?')) |q| raw_path[0..q] else raw_path;

    var req = HttpRequest{ .method = method, .path = path, .header_end = end_idx + 4 };
    while (lines.next()) |line| {
        const col = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..col], " \t");
        const val = std.mem.trim(u8, line[col + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "sec-websocket-key")) {
            req.ws_key = val;
        } else if (std.ascii.eqlIgnoreCase(name, "upgrade")) {
            if (std.ascii.eqlIgnoreCase(val, "websocket")) req.upgrade_ws = true;
        } else if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            req.content_length = std.fmt.parseInt(usize, val, 10) catch return error.BadHttpRequest;
        }
    }
    return req;
}

pub fn writeAll(fd: posix.socket_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = posix.system.write(fd, data[off..].ptr, data.len - off);
        if (rc <= 0) {
            const err = posix.errno(rc);
            if (err == .INTR) continue;
            return error.WriteFailed;
        }
        off += @intCast(rc);
    }
}

pub fn readExact(fd: posix.socket_t, dst: []u8) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const rc = posix.system.read(fd, dst[off..].ptr, dst.len - off);
        if (rc == 0) return error.Closed;
        if (rc < 0) {
            const err = posix.errno(rc);
            if (err == .INTR) continue;
            return error.ReadFailed;
        }
        off += @intCast(rc);
    }
}

/// Poll `fd` for readable data with timeout in milliseconds (0 = non-blocking check).
pub fn pollReadable(fd: posix.socket_t, timeout_ms: i32) bool {
    var pfd = [1]posix.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
    const rc = posix.system.poll(&pfd, 1, timeout_ms);
    return rc > 0 and (pfd[0].revents & (posix.POLL.IN | posix.POLL.HUP | posix.POLL.ERR)) != 0;
}

pub fn writeHttpResponse(
    gpa: std.mem.Allocator,
    fd: posix.socket_t,
    status: u16,
    reason: []const u8,
    content_type: []const u8,
    extra_headers: []const u8,
    body: []const u8,
) !void {
    const hdr = try std.fmt.allocPrint(
        gpa,
        "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n{s}\r\n",
        .{ status, reason, content_type, body.len, extra_headers },
    );
    defer gpa.free(hdr);
    try writeAll(fd, hdr);
    if (body.len > 0) try writeAll(fd, body);
}

pub fn writeWsUpgrade(fd: posix.socket_t, client_key: []const u8) !void {
    const acc = wsAcceptKey(client_key);
    var buf: [256]u8 = undefined;
    const msg = try std.fmt.bufPrint(
        &buf,
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {s}\r\n\r\n",
        .{acc},
    );
    try writeAll(fd, msg);
}

/// Encode and send an unmasked server-to-client RFC 6455 frame.
pub fn writeWsFrame(fd: posix.socket_t, opcode: WsOpcode, payload: []const u8) !void {
    var hdr: [10]u8 = undefined;
    hdr[0] = 0x80 | @as(u8, @backingInt(opcode));
    var hlen: usize = 2;
    if (payload.len < 126) {
        hdr[1] = @intCast(payload.len);
    } else if (payload.len <= 0xFFFF) {
        hdr[1] = 126;
        std.mem.writeInt(u16, hdr[2..4], @intCast(payload.len), .big);
        hlen = 4;
    } else {
        hdr[1] = 127;
        std.mem.writeInt(u64, hdr[2..10], payload.len, .big);
        hlen = 10;
    }
    try writeAll(fd, hdr[0..hlen]);
    if (payload.len > 0) try writeAll(fd, payload);
}

/// Read a single RFC 6455 frame (unmasking client payloads), rejecting frames above `max_len`.
pub fn readWsFrame(gpa: std.mem.Allocator, fd: posix.socket_t, max_len: usize) !WsFrame {
    var b2: [2]u8 = undefined;
    try readExact(fd, &b2);
    const opcode: WsOpcode = @fromBackingInt(@intCast(@as(u4, @truncate(b2[0] & 0x0F))));
    const masked = (b2[1] & 0x80) != 0;
    var plen: usize = b2[1] & 0x7F;
    if (plen == 126) {
        var ext: [2]u8 = undefined;
        try readExact(fd, &ext);
        plen = std.mem.readInt(u16, &ext, .big);
    } else if (plen == 127) {
        var ext: [8]u8 = undefined;
        try readExact(fd, &ext);
        const len64 = std.mem.readInt(u64, &ext, .big);
        if (len64 > max_len) return error.FrameTooLarge;
        plen = @intCast(len64);
    }
    if (plen > max_len) return error.FrameTooLarge;
    var mask: [4]u8 = .{ 0, 0, 0, 0 };
    if (masked) try readExact(fd, &mask);
    const payload = try gpa.alloc(u8, plen);
    errdefer gpa.free(payload);
    if (plen > 0) try readExact(fd, payload);
    if (masked) {
        for (payload, 0..) |*byte, i| byte.* ^= mask[i & 3];
    }
    return .{ .opcode = opcode, .payload = payload };
}

test "RFC 6455 Sec-WebSocket-Accept and HTTP request parser" {
    const t = std.testing;
    // RFC 6455 Section 1.3 canonical test vector.
    const acc = wsAcceptKey("dGhlIHNhbXBsZSBub25jZQ==");
    try t.expectEqualStrings("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", &acc);

    const raw =
        "GET /v1/stream?foo=1 HTTP/1.1\r\n" ++
        "Host: localhost:8090\r\n" ++
        "Upgrade: websocket\r\n" ++
        "Connection: Upgrade\r\n" ++
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    const req = (try parseHttpRequest(raw)).?;
    try t.expectEqualStrings("GET", req.method);
    try t.expectEqualStrings("/v1/stream", req.path);
    try t.expect(req.upgrade_ws);
    try t.expectEqualStrings("dGhlIHNhbXBsZSBub25jZQ==", req.ws_key.?);
    try t.expectEqual(raw.len, req.header_end);
}
