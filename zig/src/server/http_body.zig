//! Bounded request bodies, fixed-length or chunked, refused as the Python server refuses them.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const limit = 32 * 1024 * 1024;
/// A body no route reads is taken only to keep the connection in step, so it gets a small cap of its own.
pub const unread_limit = 64 * 1024;
const metadata_limit = 65536;

/// A body, or the refusal a RequestError carries (the connection then closes).
pub const Body = union(enum) { ok: []const u8, refused: []const u8 };

fn refuse(c: *Conn, message: []const u8) Body {
    c.close = true; // once framing is uncertain, unread bytes must not become another request
    return .{ .refused = message };
}

/// RFC 9110 optional whitespace: space and horizontal tab only.
fn isSpace(ch: u8) bool {
    return ch == ' ' or ch == '\t';
}

fn strip(s: []const u8) []const u8 {
    var start: usize = 0;
    var end = s.len;
    while (start < end and isSpace(s[start])) start += 1;
    while (end > start and isSpace(s[end - 1])) end -= 1;
    return s[start..end];
}

fn limitMessage(a: Allocator, max: usize) Allocator.Error![]const u8 {
    if (max % (1024 * 1024) == 0)
        return std.fmt.allocPrint(a, "request body exceeds the {d} MiB limit", .{max / (1024 * 1024)});
    if (max % 1024 == 0)
        return std.fmt.allocPrint(a, "request body exceeds the {d} KiB limit", .{max / 1024});
    return std.fmt.allocPrint(a, "request body exceeds the {d} bytes limit", .{max});
}

/// Whether the request declares a body: any Transfer-Encoding, or a Content-Length other than zero.
pub fn framed(c: *const Conn) bool {
    for (c.headers) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "Transfer-Encoding")) return true;
        if (!std.ascii.eqlIgnoreCase(h.name, "Content-Length")) continue;
        for (h.value) |ch| if (ch != '0' and !isSpace(ch)) return true;
    }
    return false;
}

/// After a route: a declared body it left unread ends the connection, so those bytes never parse as a request.
pub fn closeUnread(c: *Conn) void {
    if (!c.body_read and framed(c)) c.close = true;
}

/// Reads one body without consuming the next request on the connection.
pub fn read(c: *Conn, a: Allocator, max: usize) Allocator.Error!Body {
    const body = try readFramed(c, a, max);
    if (body == .ok) c.body_read = true;
    return body;
}

fn readFramed(c: *Conn, a: Allocator, max: usize) Allocator.Error!Body {
    errdefer c.close = true;
    var transfers = false;
    var lengths = false;
    for (c.headers) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "Transfer-Encoding")) transfers = true;
        if (std.ascii.eqlIgnoreCase(h.name, "Content-Length")) lengths = true;
    }
    if (transfers) {
        if (lengths) return refuse(c, "Content-Length and Transfer-Encoding cannot be combined");
        var codings: usize = 0;
        var chunked = true;
        for (c.headers) |h| {
            if (!std.ascii.eqlIgnoreCase(h.name, "Transfer-Encoding")) continue;
            var it = std.mem.splitScalar(u8, h.value, ',');
            while (it.next()) |coding| {
                codings += 1;
                if (!std.ascii.eqlIgnoreCase(strip(coding), "chunked")) chunked = false;
            }
        }
        if (!chunked or codings != 1 or !std.mem.eql(u8, c.version, "HTTP/1.1"))
            return refuse(c, "unsupported request Transfer-Encoding; expected chunked over HTTP/1.1");
        c.budget.body(c.nowMs(), c.timeouts.request);
        defer c.budget = .{};
        return chunks(c, a, max);
    }
    if (!lengths) return .{ .ok = "" };
    var size: ?u64 = null;
    for (c.headers) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "Content-Length")) continue;
        var it = std.mem.splitScalar(u8, h.value, ',');
        while (it.next()) |raw| {
            const value = strip(raw);
            if (value.len == 0 or value.len > 4300) return refuse(c, "invalid Content-Length");
            for (value) |ch| if (!std.ascii.isDigit(ch)) return refuse(c, "invalid Content-Length");
            const n = std.fmt.parseInt(u64, value, 10) catch std.math.maxInt(u64);
            if (size != null and size.? != n) return refuse(c, "conflicting Content-Length values");
            size = n;
        }
    }
    if (size.? > max) return refuse(c, try limitMessage(a, max));
    c.budget.body(c.nowMs(), c.timeouts.request);
    c.budget.declared(size.?, c.timeouts.request);
    defer c.budget = .{};
    var body: std.ArrayList(u8) = .empty;
    if ((c.readExact(a, &body, size.?) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => 0,
    }) != size.?) return refuse(c, "incomplete request body");
    return .{ .ok = body.items };
}

fn metaLine(c: *Conn, a: Allocator) Allocator.Error!?[]const u8 {
    const data = c.readLine(a, metadata_limit + 1, c.timeouts.read_ms) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    if (data.len > metadata_limit or !std.mem.endsWith(u8, data, "\r\n")) return null;
    return data[0 .. data.len - 2];
}

fn chunks(c: *Conn, a: Allocator, max: usize) Allocator.Error!Body {
    var body: std.ArrayList(u8) = .empty;
    var framing: usize = 0;
    while (true) {
        const head = try metaLine(c, a) orelse return refuse(c, "invalid or oversized chunked request framing");
        framing += head.len + 2;
        if (framing > metadata_limit) return refuse(c, "chunk metadata exceeds the request framing limit");
        const semi = std.mem.indexOfScalar(u8, head, ';');
        const size_text = if (semi) |i| std.mem.trimEnd(u8, head[0..i], " \t") else head;
        if (size_text.len == 0) return refuse(c, "invalid chunk size");
        for (size_text) |ch| if (!std.ascii.isHex(ch)) return refuse(c, "invalid chunk size");
        const size = std.fmt.parseInt(u64, size_text, 16) catch std.math.maxInt(u64);
        if (size > max or body.items.len + size > max) return refuse(c, try limitMessage(a, max));
        if (size == 0) {
            while (true) {
                const trailer = try metaLine(c, a) orelse return refuse(c, "invalid or oversized chunked request framing");
                framing += trailer.len + 2;
                if (framing > metadata_limit or (trailer.len > 0 and !trailerName(trailer)))
                    return refuse(c, "invalid or oversized request trailers");
                if (trailer.len == 0) return .{ .ok = body.items };
            }
        }
        c.budget.declared(size, c.timeouts.request);
        const got = c.readExact(a, &body, size) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => 0,
        };
        if (got != size) return refuse(c, "incomplete request body");
        framing += 2;
        if (framing > metadata_limit) return refuse(c, "chunk metadata exceeds the request framing limit");
        var crlf: std.ArrayList(u8) = .empty;
        const n = c.readExact(a, &crlf, 2) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => 0,
        };
        if (n != 2) return refuse(c, "incomplete request body");
        if (!std.mem.eql(u8, crlf.items, "\r\n")) return refuse(c, "invalid chunk terminator");
    }
}

/// A trailer opens with a token and a colon.
fn trailerName(line: []const u8) bool {
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const ch = line[i];
        const token = std.ascii.isAlphanumeric(ch) or std.mem.indexOfScalar(u8, "!#$%&'*+.^_`|~-", ch) != null;
        if (!token) break;
    }
    return i > 0 and i < line.len and line[i] == ':';
}

/// The body as JSON (an empty body reads as ``{}``): a framing refusal, or the decoder's message as another exception.
pub fn readJson(conn: *Conn, cx: *errors.Cx) errors.Refused!json.Value {
    return readJsonMax(conn, cx, limit);
}

/// readJson with its own limit (a route whose requests carry audio).
pub fn readJsonMax(conn: *Conn, cx: *errors.Cx, max: usize) errors.Refused!json.Value {
    const raw = switch (try read(conn, cx.a, max)) {
        .ok => |b| b,
        .refused => |message| return cx.refuse(message),
    };
    return switch (try json.parse(cx.a, if (raw.len == 0) "{}" else raw)) {
        .ok => |v| v,
        .err => |message| cx.other(message),
    };
}

test "security: chunk size lines share a bounded framing budget" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var wire: std.ArrayList(u8) = .empty;
    for (0..3) |_| {
        try wire.appendNTimes(a, '0', 32000);
        try wire.appendSlice(a, "1\r\na\r\n");
    }
    try wire.appendSlice(a, "0\r\n\r\n");
    var conn = try Conn.init(std.testing.allocator, 0, "fixture");
    defer conn.deinit();
    conn.version = "HTTP/1.1";
    conn.close = false;
    var headers = [_]@import("http_conn.zig").Header{.{ .name = "Transfer-Encoding", .value = "chunked" }};
    conn.headers = &headers;
    @memcpy(conn.buf[0..wire.items.len], wire.items);
    conn.end = wire.items.len;
    const body = try read(&conn, a, limit);
    try std.testing.expect(body == .refused);
    try std.testing.expect(conn.close);
}
