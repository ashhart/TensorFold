//! Which requests the HTTP server answers: a page on another site gets neither a reply it can read nor a turn.
const std = @import("std");

/// The most bytes an allowed origin holds, so that every reply head still fits its fixed buffer.
pub const max_origin = 64;
/// Room for any reply head this file writes.
pub const head_max = 320;

const allow_name = "Access-Control-Allow-Origin: ";
const event_stream = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n";
const end = "Connection: close\r\n\r\n";
const plain = "http://";
const secure = "https://";

pub const Refusal = enum {
    host,
    origin,

    pub fn message(r: Refusal) []const u8 {
        return switch (r) {
            .host => "the Host header does not name this machine, and the server listens on loopback only",
            .origin => "requests from another web origin are refused",
        };
    }
};

/// What the server accepts. The default is a loopback server that allows no other origin.
pub const Policy = struct {
    /// The server listens on loopback only, so a Host it is sent names this machine.
    loopback: bool = true,
    /// The one other origin that may call the server and read its replies; empty for none.
    allowed: []const u8 = "",

    /// Why the request with this head is refused, or null when it is served.
    pub fn refuses(p: Policy, head: []const u8) ?Refusal {
        var host: ?[]const u8 = null;
        var page: ?[]const u8 = null;
        var lines = std.mem.splitSequence(u8, head, "\r\n");
        _ = lines.next(); // the request line
        while (lines.next()) |line| {
            if (line.len == 0) break;
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(line[0..colon], "host")) {
                if (host != null) return .host;
                host = value;
            } else if (std.ascii.eqlIgnoreCase(line[0..colon], "origin")) {
                if (page != null) return .origin;
                page = value;
            }
        }
        // a name rebound to this machine reaches a loopback server with its own Host
        if (p.loopback) if (host) |h| if (!local(h)) return .host;
        // a browser names the page's origin on every request another site makes; other clients send none
        const from = page orelse return null;
        if (p.allowed.len != 0 and std.mem.eql(u8, from, p.allowed)) return null;
        const h = host orelse return .origin;
        const own = std.ascii.startsWithIgnoreCase(from, plain) and std.ascii.eqlIgnoreCase(from[plain.len..], h);
        return if (own) null else .origin;
    }
};

/// Whether a Host value names this machine: localhost, 127.x.x.x or [::1], with or without a port.
fn local(host: []const u8) bool {
    if (std.mem.startsWith(u8, host, "[")) {
        const close = std.mem.indexOfScalar(u8, host, ']') orelse return false;
        return std.mem.eql(u8, host[0 .. close + 1], "[::1]") and port(host[close + 1 ..]);
    }
    const colon = std.mem.indexOfScalar(u8, host, ':') orelse host.len;
    if (!port(host[colon..])) return false;
    const name = host[0..colon];
    if (std.ascii.eqlIgnoreCase(name, "localhost")) return true;
    var parts = std.mem.splitScalar(u8, name, '.');
    var count: usize = 0;
    while (parts.next()) |part| : (count += 1) {
        if (part.len == 0 or part.len > 3) return false;
        for (part) |ch| if (!std.ascii.isDigit(ch)) return false;
        const n = std.fmt.parseInt(u16, part, 10) catch return false;
        if (n > 255 or (count == 0 and n != 127)) return false;
    }
    return count == 4;
}

/// Nothing, or a colon and one to five digits.
fn port(text: []const u8) bool {
    if (text.len == 0) return true;
    if (text[0] != ':' or text.len == 1 or text.len > 6) return false;
    for (text[1..]) |ch| if (!std.ascii.isDigit(ch)) return false;
    return true;
}

/// `text` when it is an origin as a browser sends one: http or https, a host, an optional port, and nothing else.
pub fn origin(text: []const u8) ?[]const u8 {
    const t = std.mem.trim(u8, text, " \t\r\n");
    if (t.len == 0 or t.len > max_origin) return null;
    const scheme = if (std.mem.startsWith(u8, t, secure)) secure else if (std.mem.startsWith(u8, t, plain)) plain else return null;
    const rest = t[scheme.len..];
    if (rest.len == 0) return null;
    for (rest) |ch| if (!(std.ascii.isAlphanumeric(ch) or std.mem.indexOfScalar(u8, ".-:[]", ch) != null)) return null;
    return t;
}

var cors_buf: [max_origin + 48]u8 = undefined;
var cors: []const u8 = "";

/// Allows `text` as the one other origin, or none when it is not one, and returns what is now allowed.
pub fn allow(text: ?[]const u8) []const u8 {
    cors = "";
    const o = origin(text orelse return "") orelse return "";
    cors = std.fmt.bufPrint(&cors_buf, allow_name ++ "{s}\r\nVary: Origin\r\n", .{o}) catch return "";
    return cors[allow_name.len..][0..o.len];
}

/// The CORS lines every reply carries: none, unless an origin is allowed, and then that origin and never `*`.
pub fn corsLines() []const u8 {
    return cors;
}

/// The head of a streamed reply.
pub fn eventStreamHead(buf: *[head_max]u8) []const u8 {
    return std.fmt.bufPrint(buf, event_stream ++ "{s}" ++ end, .{cors}) catch event_stream ++ end;
}

/// The reply to OPTIONS: a browser's preflight passes only for the allowed origin.
pub fn preflight(buf: *[head_max]u8) []const u8 {
    const none = "HTTP/1.1 204 No Content\r\n" ++ end;
    if (cors.len == 0) return none;
    const methods = "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";
    return std.fmt.bufPrint(buf, "HTTP/1.1 204 No Content\r\n{s}" ++ methods ++ end, .{cors}) catch none;
}

fn refusal(p: Policy, comptime lines: []const u8) ?Refusal {
    return p.refuses("POST /v1/chat/completions HTTP/1.1\r\n" ++ lines ++ "\r\n");
}

test "server origin: a loopback server answers to its own names and refuses a rebound one" {
    const p: Policy = .{};
    const none: ?Refusal = null;
    inline for (.{ "localhost:8080", "LOCALHOST", "127.0.0.1:8080", "127.8.9.1", "[::1]:8080", "[::1]" }) |h|
        try std.testing.expectEqual(none, refusal(p, "Host: " ++ h ++ "\r\nContent-Length: 2\r\n"));
    const rebound = .{ "evil.example:8080", "127.0.0.1.evil.example", "localhost.evil.example", "192.0.2.1", "127.0.0.1:80:80", "127.0.0", "127.0.0.256", "[::2]", "[::1", "localhost:port", "" };
    inline for (rebound) |h| try std.testing.expectEqual(@as(?Refusal, .host), refusal(p, "host: " ++ h ++ "\r\n"));
    try std.testing.expectEqual(@as(?Refusal, .host), refusal(p, "Host: localhost\r\nHost: localhost\r\n"));
    // a client that sends no Host is no browser, and a server on a LAN address is reached by any name
    try std.testing.expectEqual(none, refusal(p, "Content-Length: 2\r\n"));
    try std.testing.expectEqual(none, refusal(.{ .loopback = false }, "Host: box.lan:8080\r\n"));
}

test "server origin: a page on another origin is refused, and one allowed origin is served" {
    const p: Policy = .{};
    const none: ?Refusal = null;
    const cross = .{ "http://evil.example", "null", "http://localhost:3000", "https://localhost:8080", "http://localhost:8080/", "file://" };
    inline for (cross) |o| try std.testing.expectEqual(@as(?Refusal, .origin), refusal(p, "Host: localhost:8080\r\nOrigin: " ++ o ++ "\r\n"));
    try std.testing.expectEqual(@as(?Refusal, .origin), refusal(p, "Host: localhost:8080\r\nORIGIN:http://evil.example\r\n"));
    try std.testing.expectEqual(@as(?Refusal, .origin), refusal(p, "Origin: http://localhost:8080\r\n"));
    try std.testing.expectEqual(@as(?Refusal, .origin), refusal(p, "Host: localhost:8080\r\nOrigin: http://localhost:8080\r\nOrigin: http://localhost:8080\r\n"));
    try std.testing.expectEqual(none, refusal(p, "Host: localhost:8080\r\nOrigin: http://localhost:8080\r\n"));
    // the same on a LAN address: only the server's own origin, or the one that is allowed
    const lan: Policy = .{ .loopback = false, .allowed = "http://localhost:3000" };
    try std.testing.expectEqual(@as(?Refusal, .origin), refusal(lan, "Host: 192.0.2.5:8080\r\nOrigin: http://evil.example\r\n"));
    try std.testing.expectEqual(@as(?Refusal, .origin), refusal(lan, "Host: 192.0.2.5:8080\r\nOrigin: http://localhost:3001\r\n"));
    try std.testing.expectEqual(none, refusal(lan, "Host: 192.0.2.5:8080\r\nOrigin: http://localhost:3000\r\n"));
    try std.testing.expectEqual(none, refusal(lan, "Host: 192.0.2.5:8080\r\n"));
}

test "server origin: no reply names every origin, and an allowed one is named exactly" {
    var buf: [head_max]u8 = undefined;
    defer _ = allow(null);
    const refused = [_][]const u8{
        "",           "*",                        "null",                                                              "http://", "ftp://a.example", "http://a.example/b",
        "http://a b", "http://a.example\r\nX: y", "https://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.example",
    };
    for (refused) |text| {
        try std.testing.expectEqualStrings("", allow(text));
        try std.testing.expectEqualStrings("", corsLines());
        try std.testing.expect(std.mem.indexOf(u8, eventStreamHead(&buf), "Access-Control") == null);
        try std.testing.expectEqualStrings("HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n", preflight(&buf));
    }
    // the longest origin still fits every head
    const longest = "https://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.example";
    try std.testing.expectEqualStrings(longest, allow(" " ++ longest ++ "\n"));
    const line = "Access-Control-Allow-Origin: " ++ longest ++ "\r\nVary: Origin\r\n";
    try std.testing.expectEqualStrings(line, corsLines());
    try std.testing.expectEqualStrings(event_stream ++ line ++ end, eventStreamHead(&buf));
    const options = preflight(&buf);
    try std.testing.expect(std.mem.indexOf(u8, options, line) != null and std.mem.indexOf(u8, options, "Allow-Methods: GET, POST, OPTIONS") != null);
    try std.testing.expect(std.mem.endsWith(u8, options, end) and std.mem.indexOf(u8, options, "*") == null);
}
