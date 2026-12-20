//! Exhaustive security and policy tests for loopback-vs-network authentication defaults.
const std = @import("std");
const policy = @import("loopback_auth.zig");

test "security: loopback host parser accepts canonical IPv4, IPv6, bracketed IPv6, and localhost" {
    const allowed = [_][]const u8{
        "127.0.0.1",
        "127.0.0.0",
        "127.0.0.2",
        "127.1.2.3",
        "127.255.255.254",
        "127.255.255.255",
        "::1",
        "[::1]",
        "0:0:0:0:0:0:0:1",
        "[0:0:0:0:0:0:0:1]",
        "0000:0000:0000:0000:0000:0000:0000:0001",
        "::ffff:127.0.0.1",
        "[::ffff:127.0.0.1]",
        "::FFFF:127.42.99.7",
        "::ffff:7f00:1",
        "[::ffff:7f00:0001]",
        "0:0:0:0:0:ffff:7f00:1",
        "localhost",
        "LOCALHOST",
        "LocalHost",
    };
    for (allowed) |host| {
        if (!policy.isLoopbackHost(host)) {
            std.debug.print("expected loopback host to pass: '{s}'\n", .{host});
            return error.ExpectedLoopback;
        }
    }
}

test "security: loopback host parser rejects wildcards, LAN IPs, spoofing, and bypass tricks" {
    const rejected = [_][]const u8{
        "",
        "0.0.0.0",
        "::",
        "[::]",
        "*",
        "0:0:0:0:0:0:0:0",
        "::2",
        "[::2]",
        "192.0.2.1",
        "198.51.100.1",
        "203.0.113.1",
        "169.254.1.1",
        "126.255.255.255",
        "128.0.0.1",
        "255.255.255.255",
        "127.0.0.256",
        "127.0.0.-1",
        "127.0.0.1.evil.com",
        "127.0.0.1.nip.io",
        "localhost.evil.com",
        "evil-localhost",
        "sub.localhost",
        "localhost.",
        "127.0.0.1.",
        ".127.0.0.1",
        "127.1",
        "127.0.1",
        "2130706433",
        "0x7f000001",
        "0177.0.0.1",
        "127.0.0.01",
        "127.00.0.1",
        "127.0.0.1:8080",
        "[::1]:8080",
        "localhost:8080",
        "[127.0.0.1]",
        "[localhost]",
        "[[::1]]",
        "[::1",
        "::1]",
        "::ffff:203.0.113.1",
        "[::ffff:203.0.113.1]",
        "::ffff:0.0.0.0",
        "::ffff:192.0.2.1",
        "::ffff:c0a8:0101",
        "::ffff:0177.0.0.1",
        "::127.0.0.1",
        "fe80::1",
        "fc00::1",
        "fd00::1",
        "2001:db8::1",
        "::1%lo0",
        "[::1%25lo0]",
        "127.0.0.1/8",
        "::1/128",
        " 127.0.0.1",
        "127.0.0.1 ",
        "\tlocalhost",
        "localhost\n",
        "localhost\r",
        "127.0.0.1\x00evil",
        "local\x00host",
        "127.0.0.1?x=1",
        "127.0.0.1#frag",
        "http://127.0.0.1",
        "user@127.0.0.1",
        "127.0.0.1\\evil",
        "::ffff:07f00:0001",
        "::ffff:7f00:0001:0000",
        "::ffff:127.0.0.1.evil",
        "0:0:0:0:0:ffff:c0a8:101",
        "127.0.0.1\r\nX-Injected: 1",
        "local\u{200b}host",
        "example.com",
    };
    for (rejected) |host| {
        if (policy.isLoopbackHost(host)) {
            std.debug.print("expected non-loopback or hostile host to be rejected: '{s}'\n", .{host});
            return error.BypassAccepted;
        }
    }
}

test "security: loopback IP address helper matches IPv4 127/8, ::1, and mapped loopback only" {
    try std.testing.expect(policy.isLoopbackIp(.{ .ip4 = .loopback(8080) }));
    try std.testing.expect(policy.isLoopbackIp(.{ .ip4 = .{ .bytes = .{ 127, 9, 8, 7 }, .port = 8080 } }));
    try std.testing.expect(!policy.isLoopbackIp(.{ .ip4 = .{ .bytes = .{ 0, 0, 0, 0 }, .port = 8080 } }));
    try std.testing.expect(!policy.isLoopbackIp(.{ .ip4 = .{ .bytes = .{ 192, 168, 1, 5 }, .port = 8080 } }));
    try std.testing.expect(policy.isLoopbackIp(.{ .ip6 = .loopback(8080) }));
    const mapped_local = try std.Io.net.IpAddress.parseIp6("::ffff:127.0.0.1", 8080);
    const mapped_lan = try std.Io.net.IpAddress.parseIp6("::ffff:203.0.113.1", 8080);
    const unspecified_v6 = try std.Io.net.IpAddress.parseIp6("::", 8080);
    try std.testing.expect(policy.isLoopbackIp(mapped_local));
    try std.testing.expect(!policy.isLoopbackIp(mapped_lan));
    try std.testing.expect(!policy.isLoopbackIp(unspecified_v6));
}

test "security: policy allows keyless loopback by default and locks on --require-api-key or keys" {
    for ([_][]const u8{ "127.0.0.1", "127.0.0.42", "::1", "[::1]", "localhost", "LOCALHOST" }) |host| {
        const open = policy.evaluate(.{ .host = host });
        try std.testing.expectEqual(policy.Decision{ .allow = .loopback_open }, open);
        try std.testing.expect(!open.allow.requiresKey());
        try std.testing.expectEqualStrings("loopback-open", open.allow.label());

        const forced = policy.evaluate(.{ .host = host, .require_api_key = true });
        try std.testing.expectEqual(policy.Decision{ .refuse = .explicit_require_missing_key }, forced);

        const with_cli = policy.evaluate(.{ .host = host, .has_cli_key = true, .require_api_key = true });
        try std.testing.expectEqual(policy.Decision{ .allow = .key_protected_loopback }, with_cli);
        try std.testing.expect(with_cli.allow.requiresKey());

        const with_env = policy.evaluate(.{ .host = host, .has_env_key = true });
        try std.testing.expectEqual(policy.Decision{ .allow = .key_protected_loopback }, with_env);

        const with_file = policy.evaluate(.{ .host = host, .has_key_file = true });
        try std.testing.expectEqual(policy.Decision{ .allow = .key_protected_loopback }, with_file);
    }
}

test "security: policy strictly refuses keyless non-loopback binds and allows keyed network binds" {
    for ([_][]const u8{ "0.0.0.0", "::", "[::]", "203.0.113.10", "198.51.100.5", "127.0.0.1.evil.com", "::ffff:203.0.113.1" }) |host| {
        const refused = policy.evaluate(.{ .host = host });
        try std.testing.expectEqual(policy.Decision{ .refuse = .non_loopback_requires_key }, refused);

        const allowed = policy.evaluate(.{ .host = host, .has_env_key = true });
        try std.testing.expectEqual(policy.Decision{ .allow = .key_protected_network }, allowed);
        try std.testing.expect(allowed.allow.requiresKey());
        try std.testing.expectEqualStrings("key-protected", allowed.allow.label());
    }
}

test "security: evaluateValidated enforces resolved non-loopback IP and bracket unwrapping" {
    const lan_ip: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 10, 0, 0, 5 }, .port = 8080 } };
    const spoofed = policy.evaluateValidated(.{ .host = "localhost", .key_store_enabled = false, .resolved_ip = lan_ip });
    try std.testing.expectEqual(policy.Decision{ .refuse = .non_loopback_requires_key }, spoofed);

    const local_socket = policy.evaluateValidated(.{ .host = "0.0.0.0", .key_store_enabled = false, .local_socket = true });
    try std.testing.expectEqual(policy.Decision{ .allow = .loopback_open }, local_socket);

    try std.testing.expectEqualStrings("::1", policy.unwrapBracketedHost("[::1]"));
    try std.testing.expectEqualStrings("127.0.0.1", policy.unwrapBracketedHost("127.0.0.1"));
    try std.testing.expectEqualStrings("[127.0.0.1]", policy.unwrapBracketedHost("[127.0.0.1]"));
}

test "security: evaluateInputs ignores blank or comma-only environment keys" {
    try std.testing.expect(!policy.hasNonEmptyEnvKey(""));
    try std.testing.expect(!policy.hasNonEmptyEnvKey(" , \t , \r\n "));
    try std.testing.expect(policy.hasNonEmptyEnvKey(" , sk-live , "));

    const blank_env_lan = policy.evaluateInputs("0.0.0.0", 8080, &.{}, " ,  , ", null, false, false);
    try std.testing.expectEqual(policy.Decision{ .refuse = .non_loopback_requires_key }, blank_env_lan);

    const cli_key_lan = policy.evaluateInputs("0.0.0.0", 8080, &.{"sk-test"}, "", null, false, false);
    try std.testing.expectEqual(policy.Decision{ .allow = .key_protected_network }, cli_key_lan);

    const unix_open = policy.evaluateInputs("0.0.0.0", 8080, &.{}, "", null, false, true);
    try std.testing.expectEqual(policy.Decision{ .allow = .loopback_open }, unix_open);
}

test "security: startup banners and refusals clearly explain auth posture and format IPv6 URLs" {
    const a = std.testing.allocator;
    var buf: std.Io.Writer.Allocating = .init(a);
    defer buf.deinit();

    const local_cfg: policy.Config = .{ .host = "::1", .port = 8080 };
    try policy.writeBanner(a, &buf.writer, local_cfg, policy.evaluate(local_cfg));
    try std.testing.expect(std.mem.indexOf(u8, buf.written(), "loopback-open") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.written(), "http://[::1]:8080") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.written(), "--require-api-key") != null);

    buf.clearRetainingCapacity();
    const lan_refused_cfg: policy.Config = .{ .host = "0.0.0.0", .port = 9000 };
    try policy.writeBanner(a, &buf.writer, lan_refused_cfg, policy.evaluate(lan_refused_cfg));
    try std.testing.expect(std.mem.indexOf(u8, buf.written(), "refusing to bind non-loopback host '0.0.0.0'") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.written(), "TENSORFOLD_API_KEY") != null);

    buf.clearRetainingCapacity();
    const lan_keyed_cfg: policy.Config = .{ .host = "0.0.0.0", .port = 9000, .has_cli_key = true };
    try policy.writeBanner(a, &buf.writer, lan_keyed_cfg, policy.evaluate(lan_keyed_cfg));
    try std.testing.expect(std.mem.indexOf(u8, buf.written(), "key-protected") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.written(), "non-loopback bind") != null);

    buf.clearRetainingCapacity();
    const explicit_cfg: policy.Config = .{ .host = "127.0.0.1", .port = 8080, .require_api_key = true };
    try policy.writeBanner(a, &buf.writer, explicit_cfg, policy.evaluate(explicit_cfg));
    try std.testing.expect(std.mem.indexOf(u8, buf.written(), "--require-api-key was set") != null);
}

test "security: evaluateValidated fails closed when resolved_ip is null for non-local sockets" {
    const a = std.testing.allocator;
    const keyless_local = policy.evaluateValidated(.{ .host = "localhost", .key_store_enabled = false, .resolved_ip = null });
    try std.testing.expectEqual(policy.Decision{ .refuse = .unresolvable_host }, keyless_local);

    const keyed_lan = policy.evaluateValidated(.{ .host = "example.invalid", .key_store_enabled = true, .resolved_ip = null });
    try std.testing.expectEqual(policy.Decision{ .refuse = .unresolvable_host }, keyed_lan);

    const msg = try policy.formatRefusal(a, "example.invalid", .unresolvable_host);
    defer a.free(msg);
    try std.testing.expect(std.mem.indexOf(u8, msg, "cannot resolve --host 'example.invalid'") != null);

    // Local Unix/inherited sockets do not perform DNS resolution and still pass.
    const local_ok = policy.evaluateValidated(.{ .host = "example.invalid", .local_socket = true, .resolved_ip = null });
    try std.testing.expectEqual(policy.Decision{ .allow = .loopback_open }, local_ok);
}
