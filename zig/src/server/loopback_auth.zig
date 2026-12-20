//! Audited loopback-vs-network startup authentication policy and strict host parser.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Startup inputs that determine whether an HTTP listener may open without an API key.
pub const Config = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    has_cli_key: bool = false,
    has_env_key: bool = false,
    has_key_file: bool = false,
    require_api_key: bool = false,
    unix_socket: bool = false,

    pub fn hasConfiguredKey(self: Config) bool {
        return self.has_cli_key or self.has_env_key or self.has_key_file;
    }
};

/// Startup inputs backed by an already-initialized auth store and optional resolved socket address.
pub const ValidatedConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    key_store_enabled: bool = false,
    require_api_key: bool = false,
    local_socket: bool = false,
    resolved_ip: ?std.Io.net.IpAddress = null,
};

/// Effective authentication posture when startup is allowed.
pub const Posture = enum {
    loopback_open,
    key_protected_loopback,
    key_protected_network,

    pub fn requiresKey(self: Posture) bool {
        return self != .loopback_open;
    }

    pub fn label(self: Posture) []const u8 {
        return switch (self) {
            .loopback_open => "loopback-open",
            .key_protected_loopback, .key_protected_network => "key-protected",
        };
    }
};

/// Exact refusal reason when startup must fail closed.
pub const Refusal = enum {
    non_loopback_requires_key,
    explicit_require_missing_key,
    unresolvable_host,
};

/// Startup gate result: either allowed with an explicit auth posture or refused fail-closed.
pub const Decision = union(enum) {
    allow: Posture,
    refuse: Refusal,
};

fn decide(is_local: bool, key_store_enabled: bool, require_api_key: bool) Decision {
    if (key_store_enabled) {
        return .{ .allow = if (is_local) .key_protected_loopback else .key_protected_network };
    }
    if (require_api_key) return .{ .refuse = .explicit_require_missing_key };
    if (!is_local) return .{ .refuse = .non_loopback_requires_key };
    return .{ .allow = .loopback_open };
}

/// Evaluates whether the listener may start and under what authentication posture.
pub fn evaluate(cfg: Config) Decision {
    const is_local = cfg.unix_socket or isLoopbackHost(cfg.host);
    return decide(is_local, cfg.hasConfiguredKey(), cfg.require_api_key);
}

/// Evaluates validated auth store and resolved address state before opening a listener, failing closed if unresolved.
pub fn evaluateValidated(cfg: ValidatedConfig) Decision {
    if (cfg.local_socket) {
        return decide(true, cfg.key_store_enabled, cfg.require_api_key);
    }
    const ip = cfg.resolved_ip orelse return .{ .refuse = .unresolvable_host };
    const is_local = isLoopbackHost(cfg.host) and isLoopbackIp(ip);
    return decide(is_local, cfg.key_store_enabled, cfg.require_api_key);
}

/// Evaluates directly from raw CLI keys, environment key string, and key file path.
pub fn evaluateInputs(
    host: []const u8,
    port: u16,
    cli_keys: []const []const u8,
    env_keys: []const u8,
    api_key_file: ?[]const u8,
    require_api_key: bool,
    unix_socket: bool,
) Decision {
    return evaluate(.{
        .host = host,
        .port = port,
        .has_cli_key = cli_keys.len > 0,
        .has_env_key = hasNonEmptyEnvKey(env_keys),
        .has_key_file = api_key_file != null,
        .require_api_key = require_api_key,
        .unix_socket = unix_socket,
    });
}

/// True when a comma-separated environment key value contains at least one non-blank token.
pub fn hasNonEmptyEnvKey(raw: []const u8) bool {
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        if (std.mem.trim(u8, part, " \t\r\n\x0b\x0c").len > 0) return true;
    }
    return false;
}

/// Strips outer RFC 3986 brackets from an IPv6 literal so socket resolvers can parse it cleanly.
pub fn unwrapBracketedHost(host: []const u8) []const u8 {
    if (host.len >= 3 and host[0] == '[' and host[host.len - 1] == ']') {
        const inner = host[1 .. host.len - 1];
        if (std.mem.indexOfAny(u8, inner, "[]") == null and std.mem.indexOfScalar(u8, inner, ':') != null) {
            return inner;
        }
    }
    return host;
}

/// True only for strict canonical loopback hosts: localhost, 127.0.0.0/8, ::1, [::1], or IPv4-mapped loopback.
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

/// True when a resolved socket address is IPv4 127.0.0.0/8, IPv6 ::1, or IPv4-mapped ::ffff:127.0.0.0/8.
pub fn isLoopbackIp(ip: std.Io.net.IpAddress) bool {
    return switch (ip) {
        .ip4 => |v4| v4.bytes[0] == 127,
        .ip6 => |v6| isLoopbackIp6Bytes(v6.bytes),
    };
}

/// True for IPv6 ::1 and IPv4-mapped ::ffff:127.x.y.z; rejects deprecated ::127.0.0.1 and non-loopback ranges.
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

/// Handles ::ffff:HHHH:LLLL when Zig IpAddress.parseIp6 rejects pure-hex IPv4-mapped text.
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

/// Formats an HTTP base URL for the bound host and port, bracketing bare IPv6 literals.
pub fn formatEndpointUrl(a: Allocator, host: []const u8, port: u16) ![]u8 {
    if (host.len > 0 and host[0] != '[' and std.mem.indexOfScalar(u8, host, ':') != null) {
        return std.fmt.allocPrint(a, "http://[{s}]:{d}", .{ host, port });
    }
    return std.fmt.allocPrint(a, "http://{s}:{d}", .{ host, port });
}

/// Formats a refusal string without trailing newline for stderr or structured startup errors.
pub fn formatRefusal(a: Allocator, host: []const u8, refusal: Refusal) ![]u8 {
    return switch (refusal) {
        .non_loopback_requires_key => std.fmt.allocPrint(
            a,
            "refusing to bind non-loopback host '{s}' without an API key; pass --api-key, --api-key-file, or set TENSORFOLD_API_KEY (or bind 127.0.0.1 for local keyless access)",
            .{host},
        ),
        .explicit_require_missing_key => a.dupe(
            u8,
            "--require-api-key was set, but no API key was provided; pass --api-key, --api-key-file, or set TENSORFOLD_API_KEY",
        ),
        .unresolvable_host => std.fmt.allocPrint(
            a,
            "cannot resolve --host '{s}'; refusing to bind an unresolvable host",
            .{host},
        ),
    };
}

/// Writes the exact fail-closed refusal message for a rejected bind configuration.
pub fn writeRefusal(w: *std.Io.Writer, cfg: Config, refusal: Refusal) !void {
    switch (refusal) {
        .non_loopback_requires_key => try w.print(
            "refusing to bind non-loopback host '{s}' without an API key; pass --api-key, --api-key-file, or set TENSORFOLD_API_KEY (or bind 127.0.0.1 for local keyless access)\n",
            .{cfg.host},
        ),
        .explicit_require_missing_key => try w.writeAll(
            "--require-api-key was set, but no API key was provided; pass --api-key, --api-key-file, or set TENSORFOLD_API_KEY\n",
        ),
        .unresolvable_host => try w.print(
            "cannot resolve --host '{s}'; refusing to bind an unresolvable host\n",
            .{cfg.host},
        ),
    }
}

/// Formats a single-line startup auth banner suitable for `log.line`.
pub fn formatBannerLine(a: Allocator, host: []const u8, port: u16, local_socket: bool, posture: Posture) ![]u8 {
    const target = if (local_socket) try a.dupe(u8, "local-socket") else try formatEndpointUrl(a, host, port);
    defer a.free(target);
    return switch (posture) {
        .loopback_open => std.fmt.allocPrint(
            a,
            "Auth: loopback-open on {s} (no API key needed locally; pass --require-api-key or set TENSORFOLD_API_KEY to lock)",
            .{target},
        ),
        .key_protected_loopback => std.fmt.allocPrint(
            a,
            "Auth: key-protected on {s} (Bearer or x-api-key required)",
            .{target},
        ),
        .key_protected_network => std.fmt.allocPrint(
            a,
            "Auth: key-protected on {s} (non-loopback bind; Bearer or x-api-key required)",
            .{target},
        ),
    };
}

/// Writes a concise startup auth banner explaining whether access is loopback-open or key-protected.
pub fn writeBanner(a: Allocator, w: *std.Io.Writer, cfg: Config, decision: Decision) !void {
    switch (decision) {
        .refuse => |r| try writeRefusal(w, cfg, r),
        .allow => |posture| {
            const line = try formatBannerLine(a, cfg.host, cfg.port, cfg.unix_socket, posture);
            defer a.free(line);
            try w.print("{s}\n", .{line});
        },
    }
}
