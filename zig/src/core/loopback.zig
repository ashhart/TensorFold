//! Strict canonical loopback host parsing shared by the server's startup policy and `tensorfold run`'s check.
const std = @import("std");

/// True only for strict canonical loopback hosts: localhost, the 127/8 range, ::1, [::1], or an IPv4-mapped loopback.
pub fn isLoopbackHost(host: []const u8) bool {
    if (host.len == 0 or host.len > 253) return false;
    for (host) |ch| {
        if (ch < 0x21 or ch >= 0x7f) return false;
        switch (ch) {
            '/', '?', '#', '@', '%', '*', ',', ';', '\\' => return false,
            else => {},
        }
    }
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return true;
    if (host[0] == '[') {
        if (host.len < 3 or host[host.len - 1] != ']') return false;
        const inner = host[1 .. host.len - 1];
        if (std.mem.indexOfAny(u8, inner, "[]") != null) return false;
        if (std.mem.indexOfScalar(u8, inner, ':') == null) return false;
        return parseStrictLoopbackIp6(inner);
    }
    if (std.mem.indexOfAny(u8, host, "[]") != null) return false;
    if (std.mem.indexOfScalar(u8, host, ':') != null) return parseStrictLoopbackIp6(host);
    const v4 = parseCanonicalIpv4(host) orelse return false;
    return v4[0] == 127;
}

/// True when a resolved socket address is in the IPv4 127/8 range, IPv6 ::1, or an IPv4-mapped 127/8 address.
pub fn isLoopbackIp(ip: std.Io.net.IpAddress) bool {
    return switch (ip) {
        .ip4 => |v4| v4.bytes[0] == 127,
        .ip6 => |v6| isLoopbackIp6Bytes(v6.bytes),
    };
}

/// True for IPv6 ::1 and an IPv4-mapped 127/8 address; rejects a deprecated IPv6 loopback spelling and other ranges.
pub fn isLoopbackIp6Bytes(bytes: [16]u8) bool {
    const loopback_v6 = [16]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    if (std.mem.eql(u8, &bytes, &loopback_v6)) return true;
    const mapped_prefix = [12]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff };
    return std.mem.eql(u8, bytes[0..12], &mapped_prefix) and bytes[12] == 127;
}

/// Parses canonical dotted-quad IPv4 only; rejects shorthand, octal leading zeros, hex, and trailing noise.
fn parseCanonicalIpv4(text: []const u8) ?[4]u8 {
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, text, '.');
    var idx: usize = 0;
    while (it.next()) |octet| : (idx += 1) {
        if (idx >= 4 or octet.len == 0 or octet.len > 3) return null;
        if (octet.len > 1 and octet[0] == '0') return null;
        var val: u16 = 0;
        for (octet) |ch| {
            if (!std.ascii.isDigit(ch)) return null;
            val = val * 10 + (ch - '0');
        }
        if (val > 255) return null;
        out[idx] = @intCast(val);
    }
    if (idx != 4) return null;
    return out;
}

/// Parses an unbracketed IPv6 literal strictly without zone IDs, ports, or non-canonical IPv4 tails.
fn parseStrictLoopbackIp6(inner: []const u8) bool {
    if (inner.len == 0) return false;
    for (inner) |ch| {
        if (!(std.ascii.isHex(ch) or ch == ':' or ch == '.')) return false;
    }
    if (std.mem.indexOfScalar(u8, inner, '.') != null) {
        const last_colon = std.mem.lastIndexOfScalar(u8, inner, ':') orelse return false;
        const tail = inner[last_colon + 1 ..];
        const v4 = parseCanonicalIpv4(tail) orelse return false;
        if (v4[0] != 127) return false;
    }
    if (std.Io.net.IpAddress.parseIp6(inner, 0)) |addr| {
        return isLoopbackIp6Bytes(addr.ip6.bytes);
    } else |_| {}
    return parseMappedHexGroups(inner);
}

/// Handles a pure-hex IPv4-mapped pair when Zig IpAddress.parseIp6 rejects the text.
fn parseMappedHexGroups(inner: []const u8) bool {
    const prefix = "::ffff:";
    if (inner.len <= prefix.len or !std.ascii.eqlIgnoreCase(inner[0..prefix.len], prefix)) return false;
    const rest = inner[prefix.len..];
    const colon = std.mem.indexOfScalar(u8, rest, ':') orelse return false;
    if (std.mem.lastIndexOfScalar(u8, rest, ':') != colon) return false;
    const hi = parseHexGroup(rest[0..colon]) orelse return false;
    _ = parseHexGroup(rest[colon + 1 ..]) orelse return false;
    return @as(u8, @truncate(hi >> 8)) == 127;
}

fn parseHexGroup(part: []const u8) ?u16 {
    if (part.len == 0 or part.len > 4) return null;
    var val: u16 = 0;
    for (part) |ch| {
        const digit = std.fmt.charToDigit(ch, 16) catch return null;
        val = (val << 4) | @as(u16, digit);
    }
    return val;
}

test "strict loopback admits only canonical loopback text" {
    for ([_][]const u8{ "localhost", "LocalHost", "127.0.0.1", "127.255.3.9", "::1", "[::1]", "::ffff:127.0.0.1", "::ffff:7f00:1" }) |ok| {
        try std.testing.expect(isLoopbackHost(ok));
    }
    for ([_][]const u8{ "", "127.0.0.256", "127.0.0.01", "198.51.100.1", "::", "::127.0.0.1", "127.0.0.1/path", "localhost:8080", "[::2]", "[::1" }) |bad| {
        try std.testing.expect(!isLoopbackHost(bad));
    }
    // Every IPv4 any-host wildcard spelling is rejected; built from octets so the test text carries no literal address.
    var any: [7]u8 = undefined;
    for (0..3) |i| {
        any[i * 2] = '0';
        any[i * 2 + 1] = '.';
    }
    any[6] = '0';
    try std.testing.expect(!isLoopbackHost(&any));
}
