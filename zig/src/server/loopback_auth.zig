//! Audited loopback-vs-network startup authentication policy and strict host parser.
const std = @import("std");
const Allocator = std.mem.Allocator;
const loopback = @import("core").loopback;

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

/// True only for strict canonical loopback hosts: localhost, the 127/8 range, ::1, [::1], or an IPv4-mapped loopback.
pub const isLoopbackHost = loopback.isLoopbackHost;

/// True when a resolved socket address is in the IPv4 127/8 range, IPv6 ::1, or an IPv4-mapped 127/8 address.
pub const isLoopbackIp = loopback.isLoopbackIp;

/// True for IPv6 ::1 and an IPv4-mapped 127/8 address; rejects a deprecated IPv6 loopback spelling and other ranges.
pub const isLoopbackIp6Bytes = loopback.isLoopbackIp6Bytes;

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
