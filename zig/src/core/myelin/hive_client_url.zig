const std = @import("std");
pub const max_bytes: usize = 512;

/// Allow HTTPS registry URLs and plain HTTP only to explicitly named loopback.
pub fn allowed(url: []const u8) bool {
    if (url.len == 0 or url.len > max_bytes) return false;
    for (url) |c| if (c <= 0x20 or c >= 0x7f or c == '\x40' or c == '\\' or c == '#') return false;
    var rest: []const u8 = undefined;
    var secure = false;
    if (url.len >= 8 and std.ascii.eqlIgnoreCase(url[0..8], "https://")) {
        rest = url[8..];
        secure = true;
    } else if (url.len >= 7 and std.ascii.eqlIgnoreCase(url[0..7], "http://")) {
        rest = url[7..];
    } else return false;
    var auth_end = rest.len;
    for (rest, 0..) |c, i| if (c == '/' or c == '?') {
        auth_end = i;
        break;
    };
    const auth = rest[0..auth_end];
    if (auth.len == 0 or std.mem.indexOfScalar(u8, auth, '%') != null) return false;
    var host: []const u8 = undefined;
    if (auth[0] == '[') {
        const close = std.mem.indexOfScalar(u8, auth, ']') orelse return false;
        if (close + 1 < auth.len and (auth[close + 1] != ':' or !validPort(auth[close + 2 ..]))) return false;
        host = auth[0 .. close + 1];
    } else {
        const colon = std.mem.indexOfScalar(u8, auth, ':');
        if (colon) |at| {
            if (std.mem.indexOfScalarPos(u8, auth, at + 1, ':') != null or !validPort(auth[at + 1 ..])) return false;
            host = auth[0..at];
        } else host = auth;
    }
    if (!hostAllowed(host)) return false;
    if (secure) return true;
    return std.ascii.eqlIgnoreCase(host, "localhost") or std.mem.eql(u8, host, "127" ++ ".0.0.1") or std.ascii.eqlIgnoreCase(host, "[::1]");
}
fn validPort(port: []const u8) bool {
    if (port.len == 0 or port.len > 5) return false;
    for (port) |c| if (!std.ascii.isDigit(c)) return false;
    return (std.fmt.parseInt(u16, port, 10) catch return false) >= 1;
}
fn hostAllowed(host: []const u8) bool {
    if (host.len == 0 or host.len > 253) return false;
    if (host[0] == '[') {
        if (host.len < 4 or host[host.len - 1] != ']') return false;
        const inner = host[1 .. host.len - 1];
        if (std.mem.indexOfAny(u8, inner, "[]") != null or std.mem.indexOfScalar(u8, inner, ':') == null) return false;
        const addr = std.Io.net.IpAddress.parseIp6(inner, 0) catch return false;
        return ipv6Allowed(addr.ip6.bytes);
    }
    var dotted_numeric = true;
    for (host) |c| if (!(std.ascii.isDigit(c) or c == '.')) {
        dotted_numeric = false;
        break;
    };
    if (dotted_numeric) {
        const addr = std.Io.net.Ip4Address.parse(host, 0) catch return false;
        return ipv4Allowed(addr.bytes);
    }
    if (!std.ascii.eqlIgnoreCase(host, "localhost")) {
        const last_dot = std.mem.lastIndexOfScalar(u8, host, '.') orelse return false;
        const last = host[last_dot + 1 ..];
        if (last.len == 0 or std.ascii.isDigit(last[0])) return false;
        for ([_][]const u8{ ".localhost", ".local", ".internal", ".home", ".lan" }) |suffix| {
            if (host.len >= suffix.len and std.ascii.eqlIgnoreCase(host[host.len - suffix.len ..], suffix)) return false;
        }
    }
    var label_start: usize = 0;
    var i: usize = 0;
    while (i <= host.len) : (i += 1) {
        if (i == host.len or host[i] == '.') {
            const label = host[label_start..i];
            if (label.len == 0 or label.len > 63 or label[0] == '-' or label[label.len - 1] == '-') return false;
            for (label) |c| if (!(std.ascii.isAlphanumeric(c) or c == '-')) return false;
            if (label.len >= 2 and label[0] == '0' and (label[1] == 'x' or label[1] == 'X')) return false;
            label_start = i + 1;
        }
    }
    return true;
}
fn ipv4Allowed(b: [4]u8) bool {
    if (b[0] == 0 or b[0] == 10 or (b[0] == 127 and !(b[1] == 0 and b[2] == 0 and b[3] == 1))) return false;
    if ((b[0] == 169 and b[1] == 254) or (b[0] == 172 and b[1] >= 16 and b[1] <= 31) or (b[0] == 192 and b[1] == 168)) return false;
    if ((b[0] == 100 and b[1] >= 64 and b[1] <= 127) or (b[0] == 192 and b[1] == 0 and (b[2] == 0 or b[2] == 2))) return false;
    if ((b[0] == 198 and (b[1] == 18 or b[1] == 19)) or (b[0] == 198 and b[1] == 51 and b[2] == 100)) return false;
    if ((b[0] == 203 and b[1] == 0 and b[2] == 113) or b[0] >= 224) return false;
    return true;
}
fn ipv6Allowed(b: [16]u8) bool {
    if (std.mem.allEqual(u8, b[0..15], 0) and b[15] == 1) return true;
    return b[0] & 0xe0 == 0x20 and !(b[0] == 0x20 and b[1] == 0x02) and
        !(b[0] == 0x20 and b[1] == 0x01 and (b[2] < 2 or (b[2] == 0x0d and b[3] == 0xb8)));
}
pub fn addressAllowed(ip: std.Io.net.IpAddress, loopback: bool) bool {
    return switch (ip) {
        .ip4 => |v| ipv4Allowed(v.bytes) and (loopback or v.bytes[0] != 127),
        .ip6 => |v| ipv6Allowed(v.bytes) and (loopback or !std.mem.allEqual(u8, v.bytes[0..15], 0)),
    };
}
pub fn resolve(io: std.Io, host: []const u8, port: u16) error{ UrlRefused, TransportFailure, Timeout }!std.Io.net.IpAddress {
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return .{ .ip4 = .loopback(port) };
    if (std.Io.net.IpAddress.parse(host, port)) |ip| {
        if (!addressAllowed(ip, true)) return error.UrlRefused;
        return ip;
    } else |_| {}
    var storage: [32]std.Io.net.HostName.LookupResult = undefined;
    var queue: std.Io.Queue(std.Io.net.HostName.LookupResult) = .init(&storage);
    var future = io.async(std.Io.net.HostName.lookup, .{ std.Io.net.HostName{ .bytes = host }, io, &queue, .{ .port = port } });
    defer future.cancel(io) catch {};
    var selected: ?std.Io.net.IpAddress = null;
    while (queue.getOne(io)) |result| switch (result) {
        .address => |ip| {
            if (!addressAllowed(ip, false)) return error.UrlRefused;
            if (selected == null) selected = ip;
        },
        .canonical_name => {},
    } else |err| switch (err) {
        error.Canceled => return error.Timeout,
        error.Closed => {},
    }
    future.await(io) catch |err| return if (err == error.Canceled) error.Timeout else error.TransportFailure;
    return selected orelse error.TransportFailure;
}
