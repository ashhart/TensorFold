const std = @import("std");
pub const max_bytes: usize = 512;

pub fn allowed(url: []const u8) bool {
    if (url.len == 0) return true;
    if (url.len > max_bytes) return false;
    for (url) |c| if (c <= 0x20 or c >= 0x7f or c == '\x40' or c == '\\') return false;
    var rest: []const u8 = undefined;
    var secure = false;
    if (url.len >= 8 and std.ascii.eqlIgnoreCase(url[0..8], "https://")) {
        rest = url[8..];
        secure = true;
    } else if (url.len >= 7 and std.ascii.eqlIgnoreCase(url[0..7], "http://")) {
        rest = url[7..];
    } else return false;
    var auth_end = rest.len;
    for (rest, 0..) |c, i| if (c == '/' or c == '?' or c == '#') {
        auth_end = i;
        break;
    };
    const auth = rest[0..auth_end];
    if (auth.len == 0) return false;
    var host: []const u8 = undefined;
    if (auth[0] == '[') {
        const close = std.mem.indexOfScalar(u8, auth, ']') orelse return false;
        if (close + 1 < auth.len) {
            if (auth[close + 1] != ':' or !validPort(auth[close + 2 ..])) return false;
        }
        host = auth[0 .. close + 1];
    } else {
        const colon = std.mem.indexOfScalar(u8, auth, ':');
        if (colon) |at| {
            if (std.mem.indexOfScalarPos(u8, auth, at + 1, ':') != null) return false;
            if (!validPort(auth[at + 1 ..])) return false;
            host = auth[0..at];
        } else host = auth;
    }
    if (std.ascii.eqlIgnoreCase(host, "localhost") or std.mem.eql(u8, host, "127" ++ ".0.0.1") or
        std.mem.eql(u8, host, "[::1]")) return true;
    return secure and publicHost(host);
}
fn validPort(port: []const u8) bool {
    if (port.len == 0 or port.len > 5) return false;
    var value: u32 = 0;
    for (port) |c| {
        if (!std.ascii.isDigit(c)) return false;
        value = value * 10 + (c - '0');
    }
    return value >= 1 and value <= 65535;
}
fn publicHost(host: []const u8) bool {
    if (host.len == 0 or host.len > 253) return false;
    if (host[0] == '[') {
        if (host.len < 4 or host[host.len - 1] != ']') return false;
        const ip = std.Io.net.Ip6Address.parse(host[1 .. host.len - 1], 0) catch return false;
        const b = ip.bytes;
        // Only global unicast, excluding transition mechanisms and documentation space.
        return b[0] & 0xe0 == 0x20 and !(b[0] == 0x20 and b[1] == 0x02) and
            !(b[0] == 0x20 and b[1] == 0x01 and (b[2] < 2 or (b[2] == 0x0d and b[3] == 0xb8)));
    }
    if (std.Io.net.Ip4Address.parse(host, 0)) |ip| {
        const b = ip.bytes;
        return b[0] != 0 and b[0] != 10 and b[0] != 127 and b[0] < 224 and
            !(b[0] == 100 and b[1] >= 64 and b[1] <= 127) and
            !(b[0] == 169 and b[1] == 254) and !(b[0] == 172 and b[1] >= 16 and b[1] <= 31) and
            !(b[0] == 192 and (b[1] == 168 or b[1] == 0 or (b[1] == 88 and b[2] == 99))) and
            !(b[0] == 198 and (b[1] == 18 or b[1] == 19 or (b[1] == 51 and b[2] == 100))) and
            !(b[0] == 203 and b[1] == 0 and b[2] == 113);
    } else |_| {}
    const last = host[(std.mem.lastIndexOfScalar(u8, host, '.') orelse return false) + 1 ..];
    // Numeric final labels include browser IPv4 alternatives such as decimal, octal and hex.
    if (last.len == 0 or std.ascii.isDigit(last[0])) return false;
    for ([_][]const u8{ ".localhost", ".local", ".internal", ".home", ".lan" }) |suffix| {
        if (host.len >= suffix.len and std.ascii.eqlIgnoreCase(host[host.len - suffix.len ..], suffix)) return false;
    }
    var labels = std.mem.splitScalar(u8, host, '.');
    while (labels.next()) |label| {
        if (label.len == 0 or label.len > 63 or label[0] == '-' or label[label.len - 1] == '-') return false;
        for (label) |c| if (!(std.ascii.isAlphanumeric(c) or c == '-')) return false;
    }
    return true;
}
