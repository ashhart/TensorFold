//! One request forwarded to a child, and its reply relayed to the client byte for byte as the bytes arrive.
const std = @import("std");
const http_conn = @import("../http_conn.zig");
const router_caller = @import("../router_caller.zig");
const Conn = http_conn.Conn;
const Allocator = std.mem.Allocator;
const posix = std.posix;

/// How an exchange ended: the whole reply relayed, the client gone, no reply head from the child, or a reply cut short.
pub const Outcome = enum { done, client_gone, no_reply, cut };

pub const Result = struct { outcome: Outcome, status: u16 = 0 };

/// Milliseconds the child may send nothing, before its reply's head or between its bytes.
pub const Limits = struct { idle_ms: i64 = 3_600_000 };

/// Request headers the router sets or ends itself: hop-by-hop, framing, the host, the keys and the origin it checked.
const dropped = [_][]const u8{ "host", "content-length", "transfer-encoding", "connection", "keep-alive", "proxy-connection", "te", "trailer", "upgrade", "expect", "authorization", "x-api-key", "x-goog-api-key", "proxy-authorization", "origin" };

/// Sends ``conn``'s request with ``body`` to the child on ``port`` under its ``key``, then relays the reply.
pub fn forward(conn: *Conn, a: Allocator, port: u16, key: []const u8, body: []const u8, limits: Limits) Result {
    const fd = connect(port) orelse return .{ .outcome = .no_reply };
    defer _ = posix.system.close(fd);
    const head = requestHead(a, conn, port, key, body.len) catch return .{ .outcome = .no_reply };
    if (!send(fd, head) or !send(fd, body)) return .{ .outcome = .no_reply };
    return relay(conn, fd, limits);
}

/// The forwarded head: the client's request and end-to-end headers, the child's host and key, and the admitted caller.
pub fn requestHead(a: Allocator, conn: *const Conn, port: u16, key: []const u8, length: usize) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "{s} {s} {s}\r\nHost: 127.0.0.1:{d}\r\n", .{ conn.method, conn.path, conn.version, port });
    for (conn.headers) |h| {
        if (listed(&dropped, h.name) or connectionNames(conn, h.name) or router_caller.isCallerHeader(h.name)) continue;
        try out.print(a, "{s}: {s}\r\n", .{ h.name, h.value });
    }
    try out.print(a, "Authorization: Bearer {s}\r\nContent-Length: {d}\r\n", .{ key, length });
    try router_caller.write(&out, a, .{ .scopes = conn.key_scopes, .digest = conn.key_digest });
    if (conn.close) try out.appendSlice(a, "Connection: close\r\n");
    try out.appendSlice(a, "\r\n");
    return out.items;
}

fn listed(names: []const []const u8, name: []const u8) bool {
    for (names) |n| if (std.ascii.eqlIgnoreCase(n, name)) return true;
    return false;
}

/// Whether the client's Connection header names ``name`` as hop-by-hop.
fn connectionNames(conn: *const Conn, name: []const u8) bool {
    for (conn.headers) |h| if (std.ascii.eqlIgnoreCase(h.name, "connection") and hasToken(h.value, name)) return true;
    return false;
}

fn hasToken(value: []const u8, token: []const u8) bool {
    var it = std.mem.splitScalar(u8, value, ',');
    while (it.next()) |part| if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, part, " \t"), token)) return true;
    return false;
}

/// Keeps ``fd`` out of the children the router starts, which would otherwise hold its connection open.
pub fn closeOnExec(fd: posix.fd_t) void {
    _ = @import("sys").c.fcntl(fd, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
}

fn connect(port: u16) ?posix.socket_t {
    const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(rc) != .SUCCESS) return null;
    const fd: posix.socket_t = @intCast(rc);
    closeOnExec(fd);
    var addr: posix.sockaddr.in = .{ .family = posix.AF.INET, .port = std.mem.nativeToBig(u16, port), .addr = std.mem.nativeToBig(u32, 0x7f000001) };
    if (posix.errno(posix.system.connect(fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in))) != .SUCCESS) {
        _ = posix.system.close(fd);
        return null;
    }
    return fd;
}

fn send(fd: posix.socket_t, bytes: []const u8) bool {
    var at: usize = 0;
    while (at < bytes.len) {
        var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.OUT, .revents = 0 }};
        if ((posix.poll(&fds, 30_000) catch return false) == 0) return false;
        const rc = posix.system.write(fd, bytes[at..].ptr, bytes.len - at);
        switch (posix.errno(rc)) {
            .SUCCESS => at += @intCast(rc),
            .AGAIN, .INTR => {},
            else => return false,
        }
    }
    return true;
}

/// The reply head's status and framing.
pub const Head = struct { status: u16, length: ?u64 = null, chunked: bool = false, close: bool = false };

fn isTchar(b: u8) bool {
    return std.ascii.isAlphanumeric(b) or switch (b) {
        '!', '#', '$', '%', '&', '\'', '*', '+', '-', '.', '^', '_', '`', '|', '~' => true,
        else => false,
    };
}

fn validFieldValueByte(b: u8) bool {
    return b == '\t' or (b >= 0x20 and b != 0x7f);
}

fn validHeaderName(name: []const u8) bool {
    if (name.len == 0) return false;
    for (name) |b| if (!isTchar(b)) return false;
    return true;
}

fn validHeaderValue(value: []const u8) bool {
    for (value) |b| if (!validFieldValueByte(b)) return false;
    return true;
}

fn forbiddenTrailer(name: []const u8) bool {
    const names = [_][]const u8{
        "content-length", "transfer-encoding", "trailer", "host",    "connection",
        "keep-alive",     "proxy-connection",  "te",      "upgrade",
    };
    for (names) |n| if (std.ascii.eqlIgnoreCase(n, name)) return true;
    return false;
}

fn parseContentLength(value: []const u8) ?u64 {
    if (value.len == 0) return null;
    for (value) |b| if (!std.ascii.isDigit(b)) return null;
    return std.fmt.parseInt(u64, value, 10) catch null;
}

fn parseTransferEncoding(value: []const u8, chunked: *bool) bool {
    var i: usize = 0;
    var any = false;
    while (true) {
        while (i < value.len and (value[i] == ' ' or value[i] == '\t')) i += 1;
        const start = i;
        while (i < value.len and isTchar(value[i])) i += 1;
        if (i == start) return false;
        const coding = value[start..i];
        if (chunked.*) return false;
        const is_chunked = std.ascii.eqlIgnoreCase(coding, "chunked");
        while (true) {
            while (i < value.len and (value[i] == ' ' or value[i] == '\t')) i += 1;
            if (i >= value.len or value[i] != ';') break;
            if (is_chunked) return false;
            i += 1;
            while (i < value.len and (value[i] == ' ' or value[i] == '\t')) i += 1;
            const ns = i;
            while (i < value.len and isTchar(value[i])) i += 1;
            if (i == ns) return false;
            while (i < value.len and (value[i] == ' ' or value[i] == '\t')) i += 1;
            if (i >= value.len or value[i] != '=') return false;
            i += 1;
            while (i < value.len and (value[i] == ' ' or value[i] == '\t')) i += 1;
            if (i < value.len and value[i] == '"') {
                i += 1;
                while (true) {
                    if (i >= value.len) return false;
                    const b = value[i];
                    i += 1;
                    if (b == '"') break;
                    if (b == '\\') {
                        if (i >= value.len or !validFieldValueByte(value[i])) return false;
                        i += 1;
                    } else if (!validFieldValueByte(b)) return false;
                }
            } else {
                const vs = i;
                while (i < value.len and isTchar(value[i])) i += 1;
                if (i == vs) return false;
            }
        }
        any = true;
        if (is_chunked) chunked.* = true;
        while (i < value.len and (value[i] == ' ' or value[i] == '\t')) i += 1;
        if (i >= value.len) break;
        if (value[i] != ',') return false;
        i += 1;
    }
    return any;
}

/// A reply head through its blank line; null when it is not an HTTP status line with valid framing.
pub fn parseHead(head: []const u8) ?Head {
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    const first = lines.next() orelse return null;
    if (!validHeaderValue(first)) return null;
    if (!std.mem.startsWith(u8, first, "HTTP/1.1 ") and !std.mem.startsWith(u8, first, "HTTP/1.0 ")) return null;
    if (first.len < 13 or first[12] != ' ') return null;
    const ver = first[0..8];
    const code = first[9..12];
    for (code) |b| if (!std.ascii.isDigit(b)) return null;
    const status = std.fmt.parseInt(u16, code, 10) catch return null;
    if (status < 100 or status > 599) return null;
    var out: Head = .{ .status = status, .close = std.mem.eql(u8, ver, "HTTP/1.0") };
    var saw_te = false;
    while (lines.next()) |line| {
        if (line.len == 0) break;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return null;
        const name = line[0..colon];
        if (!validHeaderName(name)) return null;
        if (!validHeaderValue(line[colon + 1 ..])) return null;
        const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            if (out.length != null) return null;
            out.length = parseContentLength(value) orelse return null;
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            saw_te = true;
            if (!parseTransferEncoding(value, &out.chunked)) return null;
        } else if (std.ascii.eqlIgnoreCase(name, "connection")) {
            if (hasToken(value, "close")) out.close = true;
            if (hasToken(value, "keep-alive")) out.close = false;
        }
    }
    if (saw_te and out.length != null) return null;
    if (status < 200 and (saw_te or out.length != null)) return null;
    return out;
}

/// Where a chunked body ends, read as it passes: the relayed bytes are never decoded or changed.
pub const Chunked = struct {
    phase: enum {
        size,
        size_ws,
        ext_name_ws,
        ext_name,
        ext_after_name,
        ext_val_ws,
        ext_val_tok,
        ext_val_q,
        ext_val_esc,
        ext_after_val,
        size_lf,
        data,
        data_cr,
        data_lf,
        trailer_start,
        trailer_end_lf,
        trailer_name,
        trailer_val,
        trailer_lf,
        done,
    } = .size,
    size: u64 = 0,
    digits: u8 = 0,
    left: u64 = 0,
    trailer_name: [32]u8 = undefined,
    trailer_name_len: u8 = 0,
    trailer_name_over: bool = false,
    bad: bool = false,

    /// How many of ``bytes`` belong to the body; fewer than all once it has ended.
    pub fn feed(c: *Chunked, bytes: []const u8) usize {
        var i: usize = 0;
        while (i < bytes.len and c.phase != .done) {
            if (c.phase == .data) {
                const take: usize = @intCast(@min(c.left, bytes.len - i));
                c.left -= take;
                i += take;
                if (c.left == 0) c.phase = .data_cr;
                continue;
            }
            const b = bytes[i];
            i += 1;
            switch (c.phase) {
                .size => if (std.fmt.charToDigit(b, 16)) |d| {
                    c.digits += 1;
                    if (c.digits > 15) {
                        c.stopBad();
                        continue;
                    }
                    c.size = c.size * 16 + d;
                } else |_| {
                    if (c.digits == 0) {
                        c.stopBad();
                    } else if (b == '\r') {
                        c.phase = .size_lf;
                    } else if (b == ';') {
                        c.phase = .ext_name_ws;
                    } else if (b == ' ' or b == '\t') {
                        c.phase = .size_ws;
                    } else {
                        c.stopBad();
                    }
                },
                .size_ws => if (b == ';') {
                    c.phase = .ext_name_ws;
                } else if (b == ' ' or b == '\t') {} else {
                    c.stopBad();
                },
                .ext_name_ws => if (isTchar(b)) {
                    c.phase = .ext_name;
                } else if (b == ' ' or b == '\t') {} else {
                    c.stopBad();
                },
                .ext_name => if (isTchar(b)) {} else if (b == ' ' or b == '\t') {
                    c.phase = .ext_after_name;
                } else if (b == '=') {
                    c.phase = .ext_val_ws;
                } else if (b == ';') {
                    c.phase = .ext_name_ws;
                } else if (b == '\r') {
                    c.phase = .size_lf;
                } else {
                    c.stopBad();
                },
                .ext_after_name => if (b == ' ' or b == '\t') {} else if (b == '=') {
                    c.phase = .ext_val_ws;
                } else if (b == ';') {
                    c.phase = .ext_name_ws;
                } else {
                    c.stopBad();
                },
                .ext_val_ws => if (isTchar(b)) {
                    c.phase = .ext_val_tok;
                } else if (b == '"') {
                    c.phase = .ext_val_q;
                } else if (b == ' ' or b == '\t') {} else {
                    c.stopBad();
                },
                .ext_val_tok => if (isTchar(b)) {} else if (b == ' ' or b == '\t') {
                    c.phase = .size_ws;
                } else if (b == ';') {
                    c.phase = .ext_name_ws;
                } else if (b == '\r') {
                    c.phase = .size_lf;
                } else {
                    c.stopBad();
                },
                .ext_val_q => if (b == '"') {
                    c.phase = .ext_after_val;
                } else if (b == '\\') {
                    c.phase = .ext_val_esc;
                } else if (validFieldValueByte(b)) {} else {
                    c.stopBad();
                },
                .ext_val_esc => if (validFieldValueByte(b)) {
                    c.phase = .ext_val_q;
                } else {
                    c.stopBad();
                },
                .ext_after_val => if (b == '\r') {
                    c.phase = .size_lf;
                } else if (b == ';') {
                    c.phase = .ext_name_ws;
                } else if (b == ' ' or b == '\t') {
                    c.phase = .size_ws;
                } else {
                    c.stopBad();
                },
                .size_lf => if (b == '\n') c.sized() else c.stopBad(),
                .data_cr => if (b == '\r') {
                    c.phase = .data_lf;
                } else {
                    c.stopBad();
                },
                .data_lf => if (b == '\n') {
                    c.phase = .size;
                    c.size = 0;
                    c.digits = 0;
                } else {
                    c.stopBad();
                },
                .trailer_start => if (b == '\r') {
                    c.phase = .trailer_end_lf;
                } else if (isTchar(b)) {
                    c.trailer_name[0] = b;
                    c.trailer_name_len = 1;
                    c.trailer_name_over = false;
                    c.phase = .trailer_name;
                } else {
                    c.stopBad();
                },
                .trailer_end_lf => if (b == '\n') {
                    c.phase = .done;
                } else {
                    c.stopBad();
                },
                .trailer_name => if (isTchar(b)) {
                    if (c.trailer_name_len < c.trailer_name.len) {
                        c.trailer_name[c.trailer_name_len] = b;
                        c.trailer_name_len += 1;
                    } else c.trailer_name_over = true;
                } else if (b == ':') {
                    if (!c.trailer_name_over and forbiddenTrailer(c.trailer_name[0..c.trailer_name_len])) {
                        c.stopBad();
                    } else c.phase = .trailer_val;
                } else {
                    c.stopBad();
                },
                .trailer_val => if (b == '\r') {
                    c.phase = .trailer_lf;
                } else if (validFieldValueByte(b)) {} else {
                    c.stopBad();
                },
                .trailer_lf => if (b == '\n') {
                    c.phase = .trailer_start;
                } else {
                    c.stopBad();
                },
                .data, .done => unreachable,
            }
        }
        return i;
    }

    fn sized(c: *Chunked) void {
        if (c.digits == 0) return c.stopBad();
        if (c.size == 0) {
            c.phase = .trailer_start;
        } else {
            c.phase = .data;
            c.left = c.size;
        }
    }

    fn stopBad(c: *Chunked) void {
        c.bad = true;
        c.phase = .done;
    }
};

/// A reply body's end: none, a length, chunks, or the child closing its socket.
const Framing = union(enum) {
    none,
    length: u64,
    chunked: Chunked,
    close,

    fn of(head: Head, method: []const u8) Framing {
        if (std.mem.eql(u8, method, "HEAD") or head.status / 100 == 1 or head.status == 204 or head.status == 304) return .none;
        if (head.chunked) return .{ .chunked = .{} };
        if (head.length) |n| return .{ .length = n };
        return .close;
    }

    fn feed(f: *Framing, bytes: []const u8) usize {
        switch (f.*) {
            .none => return 0,
            .length => |*left| {
                const take: usize = @intCast(@min(left.*, bytes.len));
                left.* -= take;
                return take;
            },
            .chunked => |*c| return c.feed(bytes),
            .close => return bytes.len,
        }
    }

    fn done(f: Framing) bool {
        return switch (f) {
            .none => true,
            .length => |left| left == 0,
            .chunked => |c| c.phase == .done,
            .close => false,
        };
    }
};

const Read = union(enum) { data: usize, eof, failed, client_gone };

/// The child's next bytes, while watching the client for a hangup; nothing for ``idle_ms`` is a failure.
fn read(conn: *Conn, fd: posix.socket_t, into: []u8, limits: Limits, watch: *bool) Read {
    var waited: i64 = 0;
    while (true) {
        var fds = [_]posix.pollfd{
            .{ .fd = fd, .events = posix.POLL.IN, .revents = 0 },
            .{ .fd = if (watch.*) conn.fd else -1, .events = posix.POLL.IN, .revents = 0 },
        };
        const ready = posix.poll(&fds, 1000) catch return .failed;
        if (fds[0].revents != 0) {
            const n = posix.read(fd, into) catch return .failed;
            return if (n == 0) .eof else .{ .data = n };
        }
        // a client that sends more without leaving is checked each second, not polled, so its bytes cannot spin this
        if (fds[1].revents != 0) watch.* = false;
        if (conn.peerGone()) return .client_gone;
        if (ready == 0) waited += 1000;
        if (waited >= limits.idle_ms) return .failed;
    }
}

const max_interim_heads = 8;

/// The reply from the child on ``fd``: its head and body written to the client as they come, then where it ended.
pub fn relay(conn: *Conn, fd: posix.socket_t, limits: Limits) Result {
    var buf: [64 << 10]u8 = undefined;
    var got: usize = 0;
    var watch = true;
    var interim: usize = 0;
    const head_end, const head = while (true) {
        const end = while (true) {
            if (std.mem.indexOf(u8, buf[0..got], "\r\n\r\n")) |i| break i + 4;
            if (got == buf.len) return .{ .outcome = .no_reply };
            switch (read(conn, fd, buf[got..], limits, &watch)) {
                .data => |n| got += n,
                .eof, .failed => return .{ .outcome = .no_reply },
                .client_gone => return .{ .outcome = .client_gone },
            }
        };
        const parsed = parseHead(buf[0..end]) orelse return .{ .outcome = .no_reply };
        if (parsed.status < 200) {
            if (parsed.status == 101 or interim >= max_interim_heads) return .{ .outcome = .no_reply };
            const rem = got - end;
            std.mem.copyForwards(u8, buf[0..rem], buf[end..got]);
            got = rem;
            interim += 1;
            continue;
        }
        break .{ end, parsed };
    };
    var framing = Framing.of(head, conn.method);
    const first = head_end + framing.feed(buf[head_end..got]);
    conn.writeAll(buf[0..first]) catch return .{ .outcome = .client_gone, .status = head.status };
    while (!framing.done()) {
        switch (read(conn, fd, &buf, limits, &watch)) {
            .data => |n| conn.writeAll(buf[0..framing.feed(buf[0..n])]) catch return .{ .outcome = .client_gone, .status = head.status },
            .eof => if (framing == .close) break else return .{ .outcome = .cut, .status = head.status },
            .failed => return .{ .outcome = .cut, .status = head.status },
            .client_gone => return .{ .outcome = .client_gone, .status = head.status },
        }
    }
    if (framing == .chunked and framing.chunked.bad) return .{ .outcome = .cut, .status = head.status };
    if (head.close or framing == .close) conn.close = true;
    conn.response_complete = true;
    return .{ .outcome = .done, .status = head.status };
}

test "serve --router: a chunked body ends after its last chunk and trailers, however the bytes are split" {
    const body = "4\r\nWiki\r\n5;x=1\r\npedia\r\n0\r\nX-T: 1\r\n\r\n";
    const then = body ++ "next";
    for (1..body.len + 1) |cut| {
        var c: Chunked = .{};
        const first = c.feed(then[0..cut]);
        try std.testing.expectEqual(cut, first);
        const rest = c.feed(then[cut..]);
        try std.testing.expectEqual(body.len - cut, rest);
        try std.testing.expect(c.phase == .done and !c.bad);
    }
    var bad: Chunked = .{};
    _ = bad.feed("zz\r\n");
    try std.testing.expect(bad.bad);
}

test "serve --router: a reply head gives its status and framing" {
    const sse = parseHead("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n").?;
    try std.testing.expect(sse.status == 200 and sse.close and sse.length == null and !sse.chunked);
    const json = parseHead("HTTP/1.1 404 Not Found\r\ncontent-length: 12\r\n\r\n").?;
    try std.testing.expect(json.status == 404 and json.length.? == 12 and !json.close);
    try std.testing.expect(parseHead("HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n").?.chunked);
    try std.testing.expect(parseHead("HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip; level=1, chunked\r\n\r\n").?.chunked);
    try std.testing.expect(parseHead("HTTP/1.0 200 OK\r\n\r\n").?.close);
    try std.testing.expect(parseHead("SSH-2.0\r\n\r\n") == null);
    try std.testing.expect(parseHead("HTTP/1.1 200 OK\r\nContent-Length: x\r\n\r\n") == null);
}
