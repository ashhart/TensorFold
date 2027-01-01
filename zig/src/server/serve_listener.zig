//! Validates and reserves the serving endpoint before checkpoint loading.
const std = @import("std");
const auth = @import("auth.zig");
const cli = @import("cli.zig");
const early_health = @import("early_health.zig");
const listen_fd = @import("listen_fd.zig");
const log = @import("log.zig");
const witness = @import("witness.zig");
const Allocator = std.mem.Allocator;
const IpAddress = std.Io.net.IpAddress;
const Listener = @import("listener.zig").Listener;
const Environ = std.process.Environ.Map;

pub const Authorized = struct {
    keys: auth.Store,
    local_socket: bool,
    address: ?IpAddress,
    decision: auth.loopback_policy.Decision,
};

pub fn authorize(gpa: Allocator, a: Allocator, io: std.Io, args: cli.Args, environ: ?*const Environ, held: ?Listener, fixture: bool) union(enum) { ready: Authorized, failed: u8 } {
    const env_keys = if (environ) |env| env.get("TENSORFOLD_API_KEY") orelse "" else "";
    if (listen_fd.keyRefusal(args, env_keys)) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return .{ .failed = 2 };
    }
    var problem: []const u8 = "";
    var keys = auth.Store.init(gpa, args.api_key, env_keys, args.api_key_file, args.metrics_open, &problem) catch {
        std.debug.print("tensorfold: {s}\n", .{if (problem.len > 0) problem else "API key file cannot be opened safely"});
        return .{ .failed = 1 };
    };
    var keep = false;
    defer if (!keep) keys.deinit();
    if (environ) |env| if (env.get("TENSORFOLD_ROUTER_CALLER_KEY")) |key| keys.trustRouterKey(key);
    if (witness.refusal(args, keys.enabled())) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return .{ .failed = 2 };
    }
    const local_socket = if (held) |l| l.inherited or l.unix_path != null else args.listen_fd != null or args.unix_socket != null;
    const bound = if (held) |l| l.boundAddress() else null;
    const address = if (local_socket) null else bound orelse resolveHost(io, args.host, args.port);
    const decision = auth.loopback_policy.evaluateValidated(.{
        .host = args.host,
        .port = args.port,
        .key_store_enabled = keys.enabled(),
        .require_api_key = args.require_api_key,
        .local_socket = local_socket,
        .resolved_ip = address,
    });
    if (decision == .refuse) {
        if (fixture and decision.refuse == .non_loopback_requires_key) {
            log.line("warning: non-loopback server has no API key; requests are open", .{});
        } else {
            const msg = auth.loopback_policy.formatRefusal(a, args.host, decision.refuse) catch "non-loopback server requires an API key";
            std.debug.print("tensorfold: {s}\n", .{msg});
            return .{ .failed = 2 };
        }
    }
    keep = true;
    return .{ .ready = .{ .keys = keys, .local_socket = local_socket, .address = address, .decision = decision } };
}

/// The loader borrows the startup auth store and takes the listener by clearing its slot.
pub fn withListener(gpa: Allocator, a: Allocator, io: std.Io, args: cli.Args, env: *const Environ, comptime load: anytype, context: anytype) !u8 {
    var held: ?Listener = null;
    if (!early_health.servesSocket(args, env)) return @call(.auto, load, context ++ .{ null, &held, null });
    var authorized = switch (authorize(gpa, a, io, args, env, null, false)) {
        .ready => |ready| ready,
        .failed => |code| return code,
    };
    defer authorized.keys.deinit();
    held = openFor(a, args, authorized.address, args.early_health) orelse return if (args.listen_fd != null) 2 else 1;
    defer if (held) |listener| listener.close();
    const early = if (args.early_health)
        try early_health.begin(gpa, io, args, env, held.?, authorized.address)
    else
        null;
    if (early != null) held = null;
    defer early_health.finish(gpa, early);
    return @call(.auto, load, context ++ .{ &authorized, &held, early });
}

pub fn open(a: Allocator, args: cli.Args, address: ?IpAddress) ?Listener {
    return openFor(a, args, address, true);
}

fn openFor(a: Allocator, args: cli.Args, address: ?IpAddress, listening: bool) ?Listener {
    if (args.listen_fd) |fd| return listen_fd.open(fd);
    if (args.unix_socket) |path| return openUnix(a, path, listening);
    return openTcp(args.host, address.?, listening);
}

pub fn openTcpAddress(host: []const u8, address: IpAddress) ?Listener {
    return openTcp(host, address, true);
}

fn openTcp(host: []const u8, address: IpAddress, listening: bool) ?Listener {
    return (if (listening) Listener.open(address) else Listener.reserve(address)) catch |err| {
        reportTcpError(host, address.getPort(), err);
        return null;
    };
}

pub fn activate(host: []const u8, listener: *Listener) bool {
    listener.activate() catch |err| {
        if (listener.unix_path) |path|
            std.debug.print("tensorfold: cannot listen on --unix-socket {s} ({s})\n", .{ path, @errorName(err) })
        else
            reportTcpError(host, listener.port(), err);
        return false;
    };
    return true;
}

fn reportTcpError(host: []const u8, port: u16, err: anyerror) void {
    std.debug.print("tensorfold: cannot listen on {s}:{d} ({s})\n", .{ host, port, @errorName(err) });
}

fn openUnix(a: Allocator, path: []const u8, listening: bool) ?Listener {
    const owned = a.dupeSentinel(u8, path, 0) catch return null;
    return (if (listening) Listener.openUnix(owned) else Listener.reserveUnix(owned)) catch |err| {
        switch (err) {
            error.PathExists => std.debug.print("tensorfold: --unix-socket {s} already exists; if no server is using it, remove it\n", .{path}),
            error.ParentWritableByOthers => std.debug.print("tensorfold: --unix-socket {s}: other users can write to its directory; choose one only you can write to\n", .{path}),
            else => std.debug.print("tensorfold: cannot listen on --unix-socket {s} ({s})\n", .{ path, @errorName(err) }),
        }
        a.free(owned);
        return null;
    };
}

/// Resolves TCP once so the auth decision and bind use the same address.
pub fn resolveHost(io: std.Io, host: []const u8, port: u16) ?IpAddress {
    const clean = auth.loopback_policy.unwrapBracketedHost(host);
    if (IpAddress.parse(clean, port)) |ip| return ip else |_| {}
    if (std.ascii.eqlIgnoreCase(clean, "localhost")) return .{ .ip4 = .loopback(port) };
    return IpAddress.resolve(io, clean, port) catch null;
}
