//! Production CLI wrapper for `tensorfold cluster init|join|status` with persistence and TCP handshake.
const std = @import("std");
const Allocator = std.mem.Allocator;
const cluster_state_store = @import("cluster_state_store.zig");
const cluster_wizard = @import("cluster_wizard.zig");
const transport = @import("cluster_wizard_transport.zig");
const sys = @import("sys");

pub const wrapper_usage =
    \\  wrapper flags: [--state-file PATH] [--listen] [--accept-count N]
    \\
;

/// Returns true when `cluster` argv belongs to `cluster_wizard` instead of file-based `cluster.cli`.
pub fn wantsWizard(args: []const []const u8) bool {
    if (args.len == 0 or !std.mem.eql(u8, args[0], "cluster")) return false;
    if (args.len == 1) return true;
    const sub = args[1];
    if (std.mem.eql(u8, sub, "--help") or std.mem.eql(u8, sub, "-h")) return true;
    if (std.mem.eql(u8, sub, "join")) return true;
    if (std.mem.eql(u8, sub, "init")) {
        for (args[2..]) |arg| {
            if (std.mem.eql(u8, arg, "--node") or std.mem.startsWith(u8, arg, "--node=")) return false;
        }
        return true;
    }
    if (std.mem.eql(u8, sub, "status")) {
        for (args[2..]) |arg| {
            if (std.mem.eql(u8, arg, "--cluster") or std.mem.startsWith(u8, arg, "--cluster=")) return false;
        }
        return true;
    }
    return false;
}

const WrapperOpts = struct {
    state_file: ?[]const u8 = null,
    listen: bool = false,
    accept_count: usize = 1,
    forwarded: []const []const u8,
};

fn parseWrapperFlags(a: Allocator, args: []const []const u8) !?WrapperOpts {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(a);
    var state_file: ?[]const u8 = null;
    var listen = false;
    var accept_count: usize = 1;
    var accept_explicit = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--state-file")) {
            i += 1;
            if (i >= args.len or args[i].len == 0) return null;
            state_file = args[i];
        } else if (std.mem.eql(u8, arg, "--listen")) {
            listen = true;
        } else if (std.mem.eql(u8, arg, "--accept-count")) {
            i += 1;
            if (i >= args.len) return null;
            accept_count = std.fmt.parseInt(usize, args[i], 10) catch return null;
            accept_explicit = true;
        } else {
            try out.append(a, arg);
        }
    }
    if ((listen or accept_explicit) and (out.items.len == 0 or !std.mem.eql(u8, out.items[0], "init"))) {
        out.deinit(a);
        return null;
    }
    return .{
        .state_file = state_file,
        .listen = listen,
        .accept_count = accept_count,
        .forwarded = try out.toOwnedSlice(a),
    };
}

fn findFlagValue(args: []const []const u8, name: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], name)) return args[i + 1];
    }
    return null;
}

fn findJoinUri(args: []const []const u8) ?[]const u8 {
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--iface")) {
            i += 1;
            continue;
        }
        if (std.mem.startsWith(u8, arg, "--")) continue;
        return arg;
    }
    return null;
}

fn hasFlag(args: []const []const u8, flag: []const u8) bool {
    for (args) |arg| if (std.mem.eql(u8, arg, flag)) return true;
    return false;
}

fn rewritePortArg(a: Allocator, args: []const []const u8, port_str: []const u8) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer list.deinit(a);
    var replaced = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--port") and i + 1 < args.len) {
            try list.append(a, "--port");
            try list.append(a, port_str);
            replaced = true;
            i += 1;
        } else {
            try list.append(a, args[i]);
        }
    }
    if (!replaced) {
        try list.append(a, "--port");
        try list.append(a, port_str);
    }
    return list.toOwnedSlice(a);
}

/// Runs `cluster_wizard.dispatch` with an explicit caller-provided `RunContext`.
pub fn runWithContext(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    args: []const []const u8,
    ctx: *cluster_wizard.RunContext,
) !u8 {
    if (args.len == 0 or (args.len == 1 and (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")))) {
        try out.writeAll(cluster_wizard.usage ++ wrapper_usage);
        return 0;
    }
    return cluster_wizard.dispatch(a, io, args, ctx, out, err_w);
}

/// Production entry point invoked by `cli.zig` with persistent state and live TCP handshake support.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    env: ?*const std.process.Environ.Map,
    args: []const []const u8,
) !u8 {
    if (args.len == 0 or (args.len == 1 and (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")))) {
        try out.writeAll(cluster_wizard.usage ++ wrapper_usage);
        return 0;
    }
    const wopts = (try parseWrapperFlags(a, args)) orelse {
        try err_w.writeAll(cluster_wizard.usage ++ wrapper_usage);
        return 2;
    };
    defer a.free(wopts.forwarded);
    if (wopts.forwarded.len == 0 or (wopts.forwarded.len == 1 and (std.mem.eql(u8, wopts.forwarded[0], "--help") or std.mem.eql(u8, wopts.forwarded[0], "-h")))) {
        try out.writeAll(cluster_wizard.usage ++ wrapper_usage);
        return 0;
    }

    const state_path: []const u8 = if (wopts.state_file) |p| p else try cluster_state_store.defaultPath(a, env);
    defer if (wopts.state_file == null) a.free(state_path);

    var state: cluster_wizard.ClusterState = .{};
    defer state.deinit(a);
    _ = cluster_state_store.load(a, io, state_path, &state) catch |e| {
        try err_w.print("error: failed to load cluster state '{s}': {s}\n", .{ state_path, @errorName(e) });
        return 1;
    };

    const prev_cp = io.swapCancelProtection(.blocked);
    const mc = sys.machine.detect(a, io);
    _ = io.swapCancelProtection(prev_cp);
    try io.checkCancel();
    const has_cuda = mc.backend == .cuda;
    var ctx: cluster_wizard.RunContext = .{
        .local_caps = cluster_wizard.net.TransportCaps.forMode(.auto, has_cuda, true),
        .has_nccl = has_cuda,
        .state = &state,
    };

    const sub = wopts.forwarded[0];
    if (std.mem.eql(u8, sub, "init")) {
        var server: ?std.Io.net.Server = null;
        defer if (server) |*s| s.deinit(io);
        var port_buf: [8]u8 = undefined;
        var init_args = wopts.forwarded;
        var owned_init_args: ?[]const []const u8 = null;
        defer if (owned_init_args) |sl| a.free(sl);

        if (wopts.listen) {
            const host = findFlagValue(wopts.forwarded, "--host") orelse cluster_wizard.net.default_host;
            const req_port: u16 = if (findFlagValue(wopts.forwarded, "--port")) |ps|
                std.fmt.parseInt(u16, ps, 10) catch {
                    try err_w.writeAll("error: invalid port\n" ++ cluster_wizard.usage);
                    return 2;
                }
            else
                cluster_wizard.net.default_port;
            const bind_addr = (transport.resolveHost(io, host, req_port) catch |e| {
                try err_w.print("error: cannot resolve listen host '{s}': {s}\n", .{ host, @errorName(e) });
                return 1;
            }) orelse {
                try err_w.print("error: cannot resolve listen host '{s}'\n", .{host});
                return 1;
            };
            server = bind_addr.listen(io, .{ .reuse_address = true }) catch |e| {
                try err_w.print("error: cannot bind cluster listener on {s}:{d}: {s}\n", .{ host, req_port, @errorName(e) });
                return 1;
            };
            const bound_port = server.?.socket.address.getPort();
            const port_str = std.fmt.bufPrint(&port_buf, "{d}", .{bound_port}) catch unreachable;
            owned_init_args = try rewritePortArg(a, wopts.forwarded, port_str);
            init_args = owned_init_args.?;
        }

        var staged: std.Io.Writer.Allocating = .init(a);
        defer staged.deinit();
        const code = try cluster_wizard.dispatch(a, io, init_args, &ctx, &staged.writer, err_w);
        if (code != 0) return code;
        cluster_state_store.save(a, io, state_path, &state) catch |e| {
            try err_w.print("error: failed to save cluster state '{s}': {s}\n", .{ state_path, @errorName(e) });
            return 1;
        };
        try out.writeAll(staged.written());
        try out.flush();
        if (server) |*srv| {
            _ = transport.acceptLoop(a, io, srv, &state, state_path, wopts.accept_count, transport.default_handshake_timeout_ms, ctx.now_unix_s) catch |e| {
                try err_w.print("error: coordinator accept failed: {s}\n", .{@errorName(e)});
                return 1;
            };
        }
        return 0;
    }

    if (std.mem.eql(u8, sub, "join")) {
        var parsed_tok: ?cluster_wizard.JoinToken = null;
        defer if (parsed_tok) |*t| t.deinit(a);
        var tcp_ex: ?transport.TcpPeerExchange = null;
        defer if (tcp_ex) |*ex| ex.deinit();
        const is_dry = hasFlag(wopts.forwarded, "--dry-run");
        if (!is_dry) {
            if (findJoinUri(wopts.forwarded)) |uri| {
                const now: i64 = @intCast(@divFloor(std.Io.Clock.real.now(io).toNanoseconds(), std.time.ns_per_s));
                if (cluster_wizard.verifyTokenUri(a, uri, now)) |tok_val| {
                    parsed_tok = tok_val;
                    tcp_ex = .{ .io = io, .host = parsed_tok.?.host, .port = parsed_tok.?.port };
                    ctx.peer_exchange = tcp_ex.?.exchange();
                } else |_| {}
            }
        }
        var staged: std.Io.Writer.Allocating = .init(a);
        defer staged.deinit();
        const code = try cluster_wizard.dispatch(a, io, wopts.forwarded, &ctx, &staged.writer, err_w);
        if (code != 0) return code;
        if (!is_dry) {
            cluster_state_store.save(a, io, state_path, &state) catch |e| {
                try err_w.print("error: failed to save cluster state '{s}': {s}\n", .{ state_path, @errorName(e) });
                return 1;
            };
        }
        try out.writeAll(staged.written());
        return 0;
    }

    return cluster_wizard.dispatch(a, io, wopts.forwarded, &ctx, out, err_w);
}
