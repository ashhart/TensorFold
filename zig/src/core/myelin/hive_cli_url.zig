//! Registry URL preflight; transport must also validate resolved DNS addresses before connecting.
const std = @import("std");
pub const max_bytes: usize = 512;

pub fn valid(url: []const u8) bool {
    if (url.len == 0 or url.len > max_bytes) return false;
    for (url) |c| if (c <= 0x20 or c >= 0x7f or c == '\x40' or c == '\\' or c == '%' or c == '?' or c == '#') return false;
    const secure = std.ascii.startsWithIgnoreCase(url, "https://");
    const start: usize = if (secure) 8 else if (std.ascii.startsWithIgnoreCase(url, "http://")) 7 else return false;
    const rest = url[start..];
    const end = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    const auth = rest[0..end];
    if (auth.len == 0) return false;
    const host = hostOf(auth) orelse return false;
    if (!hostAllowed(host)) return false;
    if (!secure and !namedLoopback(host)) return false;
    var segments = std.mem.splitScalar(u8, rest[end..], '/');
    while (segments.next()) |part| {
        if (std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..")) return false;
        for (part) |c| if (!std.ascii.isAlphanumeric(c) and c != '-' and c != '_' and c != '.' and c != '~') return false;
    }
    return true;
}

fn hostOf(auth: []const u8) ?[]const u8 {
    if (auth[0] == '[') {
        const close = std.mem.indexOfScalar(u8, auth, ']') orelse return null;
        const tail = auth[close + 1 ..];
        if (tail.len != 0 and (tail[0] != ':' or !validPort(tail[1..]))) return null;
        return auth[0 .. close + 1];
    }
    const colon = std.mem.indexOfScalar(u8, auth, ':') orelse return auth;
    if (!validPort(auth[colon + 1 ..])) return null;
    return auth[0..colon];
}

fn validPort(text: []const u8) bool {
    if (text.len == 0 or text.len > 5) return false;
    for (text) |c| if (!std.ascii.isDigit(c)) return false;
    return (std.fmt.parseInt(u16, text, 10) catch return false) != 0;
}

fn namedLoopback(host: []const u8) bool {
    return std.ascii.eqlIgnoreCase(host, "localhost") or std.mem.eql(u8, host, "127" ++ ".0.0.1") or
        std.mem.eql(u8, host, "[::1]");
}

fn hostAllowed(host: []const u8) bool {
    if (host.len == 0 or host.len > 253) return false;
    if (namedLoopback(host)) return true;
    if (host[0] == '[') {
        if (host.len < 4 or host[host.len - 1] != ']') return false;
        const ip = std.Io.net.Ip6Address.parse(host[1 .. host.len - 1], 0) catch return false;
        const first = std.mem.readInt(u16, ip.bytes[0..2], .big);
        const second = std.mem.readInt(u16, ip.bytes[2..4], .big);
        return (first & 0xe000) == 0x2000 and first != 0x2002 and
            !(first == 0x2001 and (second < 0x0200 or second == 0x0db8));
    }
    var numeric = true;
    for (host) |c| if (!std.ascii.isDigit(c) and c != '.') {
        numeric = false;
        break;
    };
    if (numeric) {
        const ip = std.Io.net.Ip4Address.parse(host, 0) catch return false;
        return publicIpv4(ip.bytes);
    }
    const final = host[(std.mem.lastIndexOfScalar(u8, host, '.') orelse return false) + 1 ..];
    if (final.len == 0 or std.ascii.isDigit(final[0])) return false;
    for ([_][]const u8{ "local", "internal", "home", "lan" }) |suffix|
        if (std.ascii.eqlIgnoreCase(final, suffix)) return false;
    var labels = std.mem.splitScalar(u8, host, '.');
    while (labels.next()) |label| {
        if (label.len == 0 or label.len > 63 or label[0] == '-' or label[label.len - 1] == '-') return false;
        if (std.ascii.eqlIgnoreCase(label, "localhost") or std.ascii.startsWithIgnoreCase(label, "0x")) return false;
        for (label) |c| if (!std.ascii.isAlphanumeric(c) and c != '-') return false;
    }
    return true;
}

fn publicIpv4(bytes: [4]u8) bool {
    const ip = std.mem.readInt(u32, &bytes, .big);
    const Prefix = struct { network: u32, bits: u6 };
    const blocked = [_]Prefix{
        .{ .network = 0x00000000, .bits = 8 },  .{ .network = 0x0a000000, .bits = 8 },
        .{ .network = 0x64400000, .bits = 10 }, .{ .network = 0x7f000000, .bits = 8 },
        .{ .network = 0xa9fe0000, .bits = 16 }, .{ .network = 0xac100000, .bits = 12 },
        .{ .network = 0xc0000000, .bits = 16 }, .{ .network = 0xc0586300, .bits = 24 },
        .{ .network = 0xc0a80000, .bits = 16 }, .{ .network = 0xc6120000, .bits = 15 },
        .{ .network = 0xc6336400, .bits = 24 }, .{ .network = 0xcb007100, .bits = 24 },
        .{ .network = 0xe0000000, .bits = 3 },
    };
    for (blocked) |prefix| {
        const shift: u5 = @intCast(32 - prefix.bits);
        if ((ip >> shift) == (prefix.network >> shift)) return false;
    }
    return true;
}
