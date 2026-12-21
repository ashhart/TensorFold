//! Address and host admission shared by HTTP fetchers, including cloud metadata endpoints.
const std = @import("std");

pub fn publicHost(host: []const u8) bool {
    const name = std.mem.trimEnd(u8, host, ".");
    if (name.len == 0) return false;
    if (std.ascii.endsWithIgnoreCase(name, ".localhost")) return false;
    for ([_][]const u8{ "localhost", "metadata.google.internal", "instance-data" }) |blocked|
        if (std.ascii.eqlIgnoreCase(name, blocked)) return false;
    return true;
}

pub fn publicIp4(bytes: [4]u8) bool {
    const x = std.mem.readInt(u32, &bytes, .big);
    const blocked = [_]struct { [4]u8, u5 }{
        .{ .{ 0, 0, 0, 0 }, 8 },      .{ .{ 10, 0, 0, 0 }, 8 },    .{ .{ 100, 64, 0, 0 }, 10 },   .{ .{ 127, 0, 0, 0 }, 8 },
        .{ .{ 169, 254, 0, 0 }, 16 }, .{ .{ 172, 16, 0, 0 }, 12 }, .{ .{ 192, 0, 0, 0 }, 24 },    .{ .{ 192, 0, 2, 0 }, 24 },
        .{ .{ 192, 168, 0, 0 }, 16 }, .{ .{ 198, 18, 0, 0 }, 15 }, .{ .{ 198, 51, 100, 0 }, 24 }, .{ .{ 203, 0, 113, 0 }, 24 },
        .{ .{ 224, 0, 0, 0 }, 4 },    .{ .{ 240, 0, 0, 0 }, 4 },
    };
    for (blocked) |block| {
        const mask = ~@as(u32, 0) << @intCast(32 - @as(u6, block[1]));
        if (x & mask == std.mem.readInt(u32, &block[0], .big) & mask) return false;
    }
    return !std.mem.eql(u8, &bytes, &.{ 168, 63, 129, 16 });
}

fn ip6InPrefix(bytes: [16]u8, prefix: [16]u8, bits: u8) bool {
    const full = bits / 8;
    if (!std.mem.eql(u8, bytes[0..full], prefix[0..full])) return false;
    const rem: u3 = @intCast(bits % 8);
    if (rem == 0) return true;
    const mask: u8 = @as(u8, 0xff) << @intCast(8 - @as(u4, rem));
    return (bytes[full] & mask) == (prefix[full] & mask);
}

pub fn publicIp6(bytes: [16]u8) bool {
    // Only IANA global unicast 2000::/3 is eligible; reject loopback, ULA, link-local, multicast, IPv4-mapped, etc.
    if (bytes[0] & 0xe0 != 0x20) return false;
    const blocked = [_]struct { [16]u8, u8 }{
        .{ .{ 0x00, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 96 }, // NAT64 well-known (RFC 6052)
        .{ .{ 0x00, 0x64, 0xff, 0x9b, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 48 }, // NAT64 local-use (RFC 8215)
        .{ .{ 0x01, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 64 }, // Discard-only (RFC 6666)
        .{ .{ 0x20, 0x01, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 23 }, // IETF Protocol Assignments (incl. Teredo/ORCHID/ORCHIDv2/AMT/AS112/Drone)
        .{ .{ 0x20, 0x01, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 32 }, // Teredo (RFC 4380)
        .{ .{ 0x20, 0x01, 0x00, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 32 }, // Teredo/Benchmarking (RFC 5180)
        .{ .{ 0x20, 0x01, 0x00, 0x03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 32 }, // AMT (RFC 7450)
        .{ .{ 0x20, 0x01, 0x00, 0x04, 0x01, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 48 }, // AS112-v6 (RFC 7535)
        .{ .{ 0x20, 0x01, 0x00, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 28 }, // ORCHID (RFC 4843)
        .{ .{ 0x20, 0x01, 0x00, 0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 28 }, // ORCHIDv2 (RFC 7343)
        .{ .{ 0x20, 0x01, 0x00, 0x30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 28 }, // Drone Remote ID (RFC 9374)
        .{ .{ 0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 32 }, // Documentation (RFC 3849)
        .{ .{ 0x20, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 16 }, // 6to4 (RFC 3056)
        .{ .{ 0x3f, 0xff, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 20 }, // Documentation (RFC 9637)
        .{ .{ 0x5f, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, 16 }, // SRv6 SIDs (RFC 9602)
    };
    for (blocked) |b| if (ip6InPrefix(bytes, b[0], b[1])) return false;
    return true;
}

pub fn publicIp(ip: std.Io.net.IpAddress) bool {
    return switch (ip) {
        .ip4 => |v| publicIp4(v.bytes),
        .ip6 => |v| publicIp6(v.bytes),
    };
}

test "Server recovery: shared hostname policy blocks metadata names before resolution" {
    for ([_][]const u8{ "localhost", "API.LOCALHOST.", "metadata.google.internal", "METADATA.GOOGLE.INTERNAL.", "instance-data.", "." }) |host|
        try std.testing.expect(!publicHost(host));
    for ([_][]const u8{ "example.com", "EXAMPLE.COM.", "metadata.google.internal.example.com" }) |host|
        try std.testing.expect(publicHost(host));
}

test "Server recovery: publicIp6 blocks Teredo, NAT64, ORCHID, documentation, discard and SRv6 ranges" {
    const blocked = [_][]const u8{
        "::",
        "::1",
        "::ffff:169.254.169.254",
        "64:ff9b::a9fe:a9fe",
        "64:ff9b:1::1",
        "100::1",
        "2001::a9fe:a9fe",
        "2001:2::a9fe:a9fe",
        "2001:3::1",
        "2001:4:112::1",
        "2001:10::1",
        "2001:20::1",
        "2001:30::1",
        "2001:db8::1",
        "2002:a9fe:a9fe::1",
        "3fff::1",
        "5f00::1",
        "fc00::1",
        "fe80::1",
        "ff02::1",
    };
    for (blocked) |addr| {
        const parsed = try std.Io.net.IpAddress.parseIp6(addr, 443);
        try std.testing.expect(!publicIp(parsed));
    }
    const allowed = [_][]const u8{
        "2001:200::1",
        "2001:4860:4860::8888",
        "2606:4700:4700::1111",
        "2a00:1450:4001:800::200e",
    };
    for (allowed) |addr| {
        const parsed = try std.Io.net.IpAddress.parseIp6(addr, 443);
        try std.testing.expect(publicIp(parsed));
    }
}
