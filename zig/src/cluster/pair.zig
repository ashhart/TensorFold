//! Zero-chore 2-command cluster pairing (`cluster pair`, `cluster status`, `cluster up`) with 0600 storage.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const config = @import("config.zig");
const launch = @import("launch.zig");
const node = @import("node.zig");
const store = @import("pair_store.zig");
const exchange = @import("pair_exchange.zig");

const Allocator = std.mem.Allocator;
const W = std.Io.Writer;

pub const ConfirmFn = *const fn (ctx: ?*anyopaque, fingerprint: []const u8) bool;
pub const ReadCodeFn = *const fn (ctx: ?*anyopaque, buf: []u8) ?[]const u8;

pub const IoEnv = struct {
    io: std.Io,
    a: Allocator,
    out: *W,
    err: *W,
    runner: launch.Runner,
    confirm: ?ConfirmFn = null,
    confirm_ctx: ?*anyopaque = null,
    read_code: ?ReadCodeFn = null,
    read_code_ctx: ?*anyopaque = null,
};

pub const pair_usage =
    \\usage: tensorfold cluster pair --init [--name NAME] [--cluster CLUSTER] [--host HOST] [--port PORT] [--backend cuda|metal] [--transport auto|roce|tb5|tcp] [--gpu-limit-gb N] [--library PATH] [--bin PATH] [--rdma-iface IFACE] [--config PATH] [--listen] [--json]
    \\       tensorfold cluster pair HOST [--code-stdin | --code ONE_TIME_TOKEN] [--fingerprint SHA256] [--name NAME] [--local-name NAME] [--local-host HOST] [--cluster CLUSTER] [--port PORT] [--backend cuda|metal] [--transport auto|roce|tb5|tcp] [--gpu-limit-gb N] [--library PATH] [--bin PATH] [--rdma-iface IFACE] [--connect] [--yes] [--config PATH] [--json]
    \\       tensorfold cluster status [--config PATH] [--paired] [--probe | --probes DIR] [--json]
    \\       tensorfold cluster up MODEL [--config PATH] [--leader NAME] [--tp N] [--mode auto|tp|disaggregated] [--transport auto|roce|tb5|tcp] [--mcdma-library PATH] [--rdma-iface IFACE] [--probes DIR] [--dry-run] [--json]
    \\
;

pub fn flagVal(args: []const []const u8, idx: *usize, name: []const u8) !?[]const u8 {
    const arg = args[idx.*];
    if (std.mem.eql(u8, arg, name)) {
        if (idx.* + 1 >= args.len) return error.MissingFlagValue;
        idx.* += 1;
        return args[idx.*];
    }
    if (std.mem.startsWith(u8, arg, name) and arg.len > name.len and arg[name.len] == '=') {
        return arg[name.len + 1 ..];
    }
    return null;
}

fn readCodeFromStdin(err: *W, prompt: bool, buf: []u8) ?[]const u8 {
    if (comptime platform.windows) return null;
    if (prompt) {
        if (std.c.isatty(0) != 1) return null;
        err.writeAll("Enter one-time pairing code: ") catch return null;
        err.flush() catch {};
    }
    var n: usize = 0;
    while (n < buf.len) {
        const got = std.c.read(0, buf[n..].ptr, 1);
        if (got <= 0) break;
        if (buf[n] == '\n') break;
        n += 1;
    }
    const trimmed = std.mem.trim(u8, buf[0..n], " \t\r\n");
    return if (trimmed.len > 0) trimmed else null;
}

fn promptInteractiveConfirm(io: std.Io, err: *W, fp: []const u8) bool {
    if (comptime platform.windows) return false;
    if (std.c.isatty(0) != 1) return false;
    err.print("SHA-256 fingerprint: {s}\nConfirm peer SHA-256 fingerprint matches [y/N]: ", .{fp}) catch return false;
    err.flush() catch {};
    var buf: [32]u8 = undefined;
    var n: usize = 0;
    while (n < buf.len) {
        const got = std.c.read(0, buf[n..].ptr, 1);
        if (got <= 0) break;
        if (buf[n] == '\n') break;
        n += 1;
    }
    _ = io;
    const ans = std.mem.trim(u8, buf[0..n], " \t\r\n");
    return std.ascii.eqlIgnoreCase(ans, "y") or std.ascii.eqlIgnoreCase(ans, "yes");
}

pub fn explainStoreErr(err_w: *W, path: []const u8, err: anyerror) !u8 {
    switch (err) {
        error.PermissionsTooOpen => try err_w.print("refused: {s} permissions are too open; require mode 0600 (chmod 600 {s})\n", .{ path, path }),
        error.SymlinkRefused => try err_w.print("refused: {s} is a symlink; paired config and key files must be regular 0600 files\n", .{path}),
        error.NotRegularFile => try err_w.print("refused: {s} is not a regular file\n", .{path}),
        error.InvalidHost => try err_w.writeAll("refused: invalid host (must be an IPv4/IPv6 address or RFC hostname; wildcard bind addresses and shell metacharacters are rejected)\n"),
        error.InvalidName => try err_w.writeAll("refused: invalid node or cluster name (1-20 characters of [A-Za-z0-9_-])\n"),
        error.InvalidCode => try err_w.writeAll("refused: invalid pairing code (24-128 characters of [A-Za-z0-9_-])\n"),
        error.InvalidFingerprint => try err_w.writeAll("refused: invalid SHA-256 fingerprint format\n"),
        error.InvalidModel => try err_w.writeAll("refused: invalid model argument\n"),
        error.InvalidIface => try err_w.writeAll("refused: invalid RDMA interface name (1-32 characters of [A-Za-z0-9._-])\n"),
        error.InvalidClusterFile => try err_w.print("refused: {s} is not a valid paired cluster config\n", .{path}),
        error.PairAuthFailed => try err_w.writeAll("refused: peer pairing authentication failed (wrong one-time code or tampered proof)\n"),
        error.PairTokenUsed => try err_w.writeAll("refused: one-time pairing token was already consumed\n"),
        error.PairPeerUnavailable => try err_w.writeAll("refused: pairing peer is unreachable\n"),
        error.PairBadMessage => try err_w.writeAll("refused: invalid pairing handshake message\n"),
        error.PairNameCollision => try err_w.writeAll("refused: peer node name collides with coordinator; pass a distinct --local-name\n"),
        error.PairTimeout => try err_w.writeAll("refused: pairing handshake timed out\n"),
        else => try err_w.print("refused: {s}: {s}\n", .{ path, @errorName(err) }),
    }
    return 1;
}

/// `tensorfold cluster pair --init` or `tensorfold cluster pair <host> --code <TOKEN>`.
pub fn pairCmd(env: IoEnv, args: []const []const u8) !u8 {
    if (args.len == 0 or (args.len == 1 and (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")))) {
        try env.out.writeAll(pair_usage);
        return 0;
    }
    var init_mode = false;
    var listen = false;
    var connect_live = false;
    var code_stdin = false;
    var yes = false;
    var json_out = false;
    var host_arg: ?[]const u8 = null;
    var code_arg: ?[]const u8 = null;
    var fp_arg: ?[]const u8 = null;
    var cluster_name: []const u8 = "tensorfold";
    var peer_name: ?[]const u8 = null;
    var local_name: []const u8 = "node-0";
    var local_host: []const u8 = "127.0.0.1";
    var backend: node.Backend = defaultBackend();
    var transport: store.PairTransport = .auto;
    var port: u16 = store.default_pair_port;
    var gpu_limit_gb: ?u64 = null;
    var lib_arg: ?[]const u8 = null;
    var bin_arg: ?[]const u8 = null;
    var rdma_iface_arg: ?[]const u8 = null;
    var cfg_path_opt: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--init")) {
            init_mode = true;
        } else if (std.mem.eql(u8, a, "--listen")) {
            listen = true;
        } else if (std.mem.eql(u8, a, "--connect")) {
            connect_live = true;
        } else if (std.mem.eql(u8, a, "--code-stdin")) {
            code_stdin = true;
        } else if (std.mem.eql(u8, a, "--yes")) {
            yes = true;
        } else if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
        } else if (flagVal(args, &i, "--code") catch return badUsage(env, "cluster pair: --code requires a value")) |v| {
            code_arg = v;
        } else if (flagVal(args, &i, "--fingerprint") catch return badUsage(env, "cluster pair: --fingerprint requires a value")) |v| {
            fp_arg = v;
        } else if (flagVal(args, &i, "--host") catch return badUsage(env, "cluster pair: --host requires a value")) |v| {
            host_arg = v;
        } else if (flagVal(args, &i, "--name") catch return badUsage(env, "cluster pair: --name requires a value")) |v| {
            peer_name = v;
        } else if (flagVal(args, &i, "--local-name") catch return badUsage(env, "cluster pair: --local-name requires a value")) |v| {
            local_name = v;
        } else if (flagVal(args, &i, "--local-host") catch return badUsage(env, "cluster pair: --local-host requires a value")) |v| {
            local_host = v;
        } else if (flagVal(args, &i, "--cluster") catch return badUsage(env, "cluster pair: --cluster requires a value")) |v| {
            cluster_name = v;
        } else if (flagVal(args, &i, "--config") catch return badUsage(env, "cluster pair: --config requires a value")) |v| {
            cfg_path_opt = v;
        } else if (flagVal(args, &i, "--port") catch return badUsage(env, "cluster pair: --port requires a value")) |v| {
            port = parsePort(v) orelse return badUsage(env, "cluster pair: --port must be 1..65535");
        } else if (flagVal(args, &i, "--backend") catch return badUsage(env, "cluster pair: --backend requires a value")) |v| {
            backend = parseBackend(v) orelse return badUsage(env, "cluster pair: --backend must be cuda or metal");
        } else if (flagVal(args, &i, "--transport") catch return badUsage(env, "cluster pair: --transport requires a value")) |v| {
            transport = store.PairTransport.parse(v) orelse return badUsage(env, "cluster pair: --transport must be auto|roce|tb5|tcp");
        } else if (flagVal(args, &i, "--gpu-limit-gb") catch return badUsage(env, "cluster pair: --gpu-limit-gb requires a value")) |v| {
            gpu_limit_gb = std.fmt.parseInt(u64, v, 10) catch return badUsage(env, "cluster pair: --gpu-limit-gb must be an integer");
        } else if (flagVal(args, &i, "--library") catch return badUsage(env, "cluster pair: --library requires an absolute path")) |v| {
            store.validateAbsPath(v) catch |e| return explainStoreErr(env.err, v, e);
            lib_arg = v;
        } else if (flagVal(args, &i, "--bin") catch return badUsage(env, "cluster pair: --bin requires an absolute path")) |v| {
            store.validateAbsPath(v) catch |e| return explainStoreErr(env.err, v, e);
            bin_arg = v;
        } else if (flagVal(args, &i, "--rdma-iface") catch return badUsage(env, "cluster pair: --rdma-iface requires an interface name")) |v| {
            store.validateIface(v) catch |e| return explainStoreErr(env.err, v, e);
            rdma_iface_arg = v;
        } else if (std.mem.startsWith(u8, a, "-")) {
            return badUsage(env, "cluster pair: unknown flag");
        } else if (host_arg == null) {
            host_arg = a;
        } else {
            return badUsage(env, "cluster pair: unexpected positional argument");
        }
    }

    const cfg_path = if (cfg_path_opt) |p| p else try store.defaultConfigPath(env.a);
    const key_path = try store.defaultKeyPath(env.a, env.io, cfg_path);
    if (!config.validName(cluster_name)) return explainStoreErr(env.err, cfg_path, error.InvalidName);

    if (init_mode) {
        if (connect_live) return badUsage(env, "cluster pair: --connect cannot be combined with --init");
        const bind_host = host_arg orelse local_host;
        store.validateHost(bind_host) catch |e| return explainStoreErr(env.err, cfg_path, e);
        const coord_name = peer_name orelse local_name;
        if (!config.validName(coord_name)) return explainStoreErr(env.err, cfg_path, error.InvalidName);

        var code = try store.generateCode(env.io);
        defer std.crypto.secureZero(u8, &code);
        var fp_digest = store.codeFingerprint(&code);
        defer std.crypto.secureZero(u8, &fp_digest);
        const fp_str = store.formatFingerprint(&fp_digest);
        var rank_key = store.deriveStaticRankKey(&code);
        defer std.crypto.secureZero(u8, &rank_key);

        const existing = store.loadCluster(env.a, env.io, cfg_path) catch |e| return explainStoreErr(env.err, cfg_path, e);
        const coord_peer: store.PairedPeer = .{
            .name = coord_name,
            .address = bind_host,
            .backend = backend,
            .role = .coordinator,
            .fingerprint = &fp_str,
            .transport = transport,
            .port = port,
            .gpu_limit_gb = gpu_limit_gb,
            .library = lib_arg,
            .bin = bin_arg,
            .rdma_iface = rdma_iface_arg,
        };
        var peers = try store.upsertPeer(env.a, if (existing) |c| c.peers else &.{}, coord_peer);
        store.saveRankKey(env.a, env.io, key_path, &rank_key) catch |e| return explainStoreErr(env.err, key_path, e);
        store.saveCluster(env.a, env.io, cfg_path, .{
            .name = cluster_name,
            .transport = transport,
            .rank_secret = key_path,
            .peers = peers,
        }) catch |e| return explainStoreErr(env.err, cfg_path, e);

        var srv: ?std.Io.net.Server = null;
        defer if (srv) |*s| s.deinit(env.io);
        var actual_port = port;
        if (listen) {
            srv = exchange.bindListener(env.io, bind_host, port) catch |e| return explainStoreErr(env.err, bind_host, e);
            actual_port = srv.?.socket.address.getPort();
        }
        const pair_cmd = try std.fmt.allocPrint(env.a, "tensorfold cluster pair {s} --code-stdin --fingerprint {s}", .{ bind_host, fp_str[0..] });
        if (json_out) {
            try std.json.Stringify.value(.{
                .command = "pair-init",
                .cluster = cluster_name,
                .node = coord_name,
                .host = bind_host,
                .port = actual_port,
                .backend = @tagName(backend),
                .transport = transport.label(),
                .fingerprint = fp_str[0..],
                .code = code[0..],
                .pair_command = pair_cmd,
                .config_path = cfg_path,
                .rank_secret = key_path,
                .permissions = "0600",
            }, .{}, env.out);
            try env.out.writeByte('\n');
        } else {
            try env.out.print("cluster: {s} (coordinator {s} on {s}, {s})\n", .{ cluster_name, coord_name, bind_host, @tagName(backend) });
            try env.out.print("SHA-256 fingerprint: {s}\n", .{fp_str});
            try env.out.print("one-time code: {s}\n", .{code});
            try env.out.print("config: {s} (0600)\n", .{cfg_path});
            try env.out.print("pair peer: {s}\n", .{pair_cmd});
        }
        try env.out.flush();
        if (srv) |*s| {
            var used = std.atomic.Value(bool).init(false);
            var outcome = (exchange.acceptSingleUse(env.a, env.io, s, &code, .{
                .name = coord_name,
                .host = bind_host,
                .backend = backend,
                .transport = transport,
            }, &used, exchange.default_window_ms, exchange.default_timeout_ms) catch |e| return explainStoreErr(env.err, bind_host, e)) orelse {
                try env.err.writeAll("refused: no valid peer completed authenticated pairing\n");
                return 1;
            };
            defer outcome.deinit(env.a);
            peers = try store.upsertPeer(env.a, peers, .{
                .name = outcome.peer_name,
                .address = outcome.peer_host,
                .backend = outcome.peer_backend,
                .role = .peer,
                .fingerprint = &fp_str,
                .transport = outcome.peer_transport,
                .port = actual_port,
            });
            store.saveRankKey(env.a, env.io, key_path, &outcome.session_key) catch |e| return explainStoreErr(env.err, key_path, e);
            store.saveCluster(env.a, env.io, cfg_path, .{
                .name = cluster_name,
                .transport = transport,
                .rank_secret = key_path,
                .peers = peers,
            }) catch |e| return explainStoreErr(env.err, cfg_path, e);
        }
        return 0;
    }

    if (listen) return badUsage(env, "cluster pair: --listen requires --init");
    if (code_stdin and code_arg != null) return badUsage(env, "cluster pair: pass either --code-stdin or --code, not both");
    const target_host = host_arg orelse return badUsage(env, "cluster pair: HOST is required (or pass --init)");
    var stdin_code_buf: [store.max_code_len + 8]u8 = undefined;
    defer std.crypto.secureZero(u8, &stdin_code_buf);
    const code = if (code_arg) |c| c else blk: {
        const read = if (env.read_code) |cb|
            cb(env.read_code_ctx, &stdin_code_buf)
        else
            readCodeFromStdin(env.err, !code_stdin, &stdin_code_buf);
        break :blk read orelse return badUsage(env, "cluster pair: one-time code required (pass --code-stdin or --code ONE_TIME_TOKEN)");
    };
    store.validateHost(target_host) catch |e| return explainStoreErr(env.err, cfg_path, e);
    store.validateHost(local_host) catch |e| return explainStoreErr(env.err, cfg_path, e);
    store.validateCode(code) catch |e| return explainStoreErr(env.err, cfg_path, e);
    if (!config.validName(local_name)) return explainStoreErr(env.err, cfg_path, error.InvalidName);

    var fp_digest = store.codeFingerprint(code);
    defer std.crypto.secureZero(u8, &fp_digest);
    const fp_str = store.formatFingerprint(&fp_digest);

    if (fp_arg) |expected_fp| {
        if (!store.verifyFingerprint(&fp_digest, expected_fp)) {
            try env.err.print("refused: SHA-256 fingerprint mismatch (expected {s})\n", .{fp_str});
            return 1;
        }
    } else if (!yes) {
        const confirmed = if (env.confirm) |cb| cb(env.confirm_ctx, &fp_str) else promptInteractiveConfirm(env.io, env.err, &fp_str);
        if (!confirmed) {
            try env.err.print("SHA-256 fingerprint: {s}\nrefused: fingerprint not confirmed; verify out-of-band and pass --fingerprint {s} or --yes\n", .{ fp_str, fp_str });
            return 1;
        }
    }

    const existing = store.loadCluster(env.a, env.io, cfg_path) catch |e| return explainStoreErr(env.err, cfg_path, e);
    var peers: []store.PairedPeer = if (existing) |c| c.peers else &.{};
    var rank_key = store.deriveStaticRankKey(code);
    defer std.crypto.secureZero(u8, &rank_key);
    var resolved_peer_name = peer_name orelse derivePeerName(target_host);
    var resolved_peer_backend = backend;
    var resolved_peer_transport = transport;
    if (!config.validName(resolved_peer_name)) return explainStoreErr(env.err, cfg_path, error.InvalidName);
    if (!connect_live or peer_name != null) {
        if (try checkNameCollision(env.err, peers, local_name, resolved_peer_name)) return 1;
    }

    if (connect_live) {
        var outcome = exchange.connectPair(env.a, env.io, target_host, port, code, .{
            .name = local_name,
            .host = local_host,
            .backend = backend,
            .transport = transport,
        }, exchange.default_timeout_ms) catch |e| return explainStoreErr(env.err, target_host, e);
        defer outcome.deinit(env.a);
        rank_key = outcome.session_key;
        if (peer_name == null) resolved_peer_name = try env.a.dupe(u8, outcome.peer_name);
        resolved_peer_backend = outcome.peer_backend;
        resolved_peer_transport = outcome.peer_transport;
    }
    if (try checkNameCollision(env.err, peers, local_name, resolved_peer_name)) return 1;

    if (peers.len == 0) {
        peers = try store.upsertPeer(env.a, peers, .{
            .name = local_name,
            .address = local_host,
            .backend = backend,
            .role = .coordinator,
            .fingerprint = &fp_str,
            .transport = transport,
            .port = port,
            .gpu_limit_gb = gpu_limit_gb,
            .library = lib_arg,
            .bin = bin_arg,
            .rdma_iface = rdma_iface_arg,
        });
    }
    peers = try store.upsertPeer(env.a, peers, .{
        .name = resolved_peer_name,
        .address = target_host,
        .backend = resolved_peer_backend,
        .role = .peer,
        .fingerprint = &fp_str,
        .transport = resolved_peer_transport,
        .port = port,
        .gpu_limit_gb = gpu_limit_gb,
        .library = lib_arg,
        .bin = bin_arg,
        .rdma_iface = rdma_iface_arg,
    });
    const out_cluster = if (existing) |c| c.name else cluster_name;
    const out_transport = if (transport != .auto) transport else if (existing) |c| c.transport else .auto;
    store.saveRankKey(env.a, env.io, key_path, &rank_key) catch |e| return explainStoreErr(env.err, key_path, e);
    store.saveCluster(env.a, env.io, cfg_path, .{
        .name = out_cluster,
        .transport = out_transport,
        .rank_secret = key_path,
        .peers = peers,
    }) catch |e| return explainStoreErr(env.err, cfg_path, e);

    if (json_out) {
        try std.json.Stringify.value(.{
            .command = "pair",
            .cluster = out_cluster,
            .peer = resolved_peer_name,
            .host = target_host,
            .backend = @tagName(resolved_peer_backend),
            .transport = resolved_peer_transport.label(),
            .fingerprint = fp_str[0..],
            .fingerprint_verified = true,
            .live_handshake = connect_live,
            .config_path = cfg_path,
            .rank_secret = store.redacted,
            .permissions = "0600",
            .peer_count = peers.len,
        }, .{}, env.out);
        try env.out.writeByte('\n');
    } else {
        try env.out.print("paired: {s} ({s}, {s})\n", .{ resolved_peer_name, target_host, @tagName(resolved_peer_backend) });
        try env.out.print("SHA-256 fingerprint: {s} (verified)\n", .{fp_str});
        try env.out.print("config: {s} (0600), rank_secret: {s}, peers: {d}\n", .{ cfg_path, store.redacted, peers.len });
    }
    return 0;
}

/// `tensorfold cluster status` for a 0600 paired `~/.config/tensorfold/cluster.json`.
pub fn statusCmd(env: IoEnv, args: []const []const u8) !u8 {
    var cfg_path_opt: ?[]const u8 = null;
    var json_out = false;
    var probe_live = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, a, "--paired")) {
            continue;
        } else if (std.mem.eql(u8, a, "--probe")) {
            probe_live = true;
        } else if (flagVal(args, &i, "--probes") catch return badUsage(env, "cluster status: --probes requires DIR")) |_| {
            probe_live = true;
        } else if (flagVal(args, &i, "--config") catch return badUsage(env, "cluster status: --config requires PATH")) |v| {
            cfg_path_opt = v;
        } else {
            return badUsage(env, "cluster status: unknown flag");
        }
    }
    const cfg_path = if (cfg_path_opt) |p| p else try store.defaultConfigPath(env.a);
    const loaded = (store.loadCluster(env.a, env.io, cfg_path) catch |e| return explainStoreErr(env.err, cfg_path, e)) orelse {
        try env.err.print("no paired cluster config at {s}; run `tensorfold cluster pair --init` first\n", .{cfg_path});
        return 1;
    };
    if (loaded.rank_secret.len > 0) {
        store.verifyPrivateRegularFile(env.a, loaded.rank_secret) catch |e| return explainStoreErr(env.err, loaded.rank_secret, e);
    }
    if (json_out) {
        const JPeer = struct { name: []const u8, address: []const u8, backend: []const u8, role: []const u8, transport: []const u8, fingerprint: []const u8 };
        const jpeers = try env.a.alloc(JPeer, loaded.peers.len);
        for (loaded.peers, jpeers) |p, *jp| {
            jp.* = .{ .name = p.name, .address = p.address, .backend = @tagName(p.backend), .role = @tagName(p.role), .transport = p.transport.label(), .fingerprint = p.fingerprint };
        }
        try std.json.Stringify.value(.{
            .command = "status",
            .cluster = loaded.name,
            .config_path = cfg_path,
            .permissions = "0600",
            .transport = loaded.transport.label(),
            .rank_secret = store.redacted,
            .probed = probe_live,
            .peers = jpeers,
        }, .{}, env.out);
        try env.out.writeByte('\n');
        return 0;
    }
    try env.out.print("cluster: {s} ({s}, 0600 verified)\n", .{ loaded.name, cfg_path });
    try env.out.print("transport: {s}, rank_secret: 0600 verified ({s})\n", .{ loaded.transport.label(), store.redacted });
    for (loaded.peers) |p| {
        try env.out.print("  {s} ({s}, {s}, {s}) fp={s}\n", .{ p.name, @tagName(p.role), @tagName(p.backend), p.address, p.fingerprint });
    }
    return 0;
}

fn defaultBackend() node.Backend {
    return if (comptime builtin.os.tag == .macos) .metal else .cuda;
}

fn parseBackend(text: []const u8) ?node.Backend {
    if (std.mem.eql(u8, text, "cuda")) return .cuda;
    if (std.mem.eql(u8, text, "metal")) return .metal;
    return null;
}

fn parsePort(text: []const u8) ?u16 {
    const p = std.fmt.parseInt(u16, text, 10) catch return null;
    return if (p == 0) null else p;
}

fn checkNameCollision(err_w: *W, peers: []const store.PairedPeer, local_name: []const u8, peer_name: []const u8) !bool {
    if (peers.len == 0) {
        if (std.mem.eql(u8, local_name, peer_name)) {
            try err_w.print("refused: peer node name '{s}' collides with local node '{s}'; pass distinct --local-name or --name\n", .{ peer_name, local_name });
            return true;
        }
        return false;
    }
    for (peers) |p| {
        if (p.role == .coordinator and std.mem.eql(u8, p.name, peer_name)) {
            try err_w.print("refused: peer node name '{s}' collides with existing coordinator; pass a distinct --name\n", .{peer_name});
            return true;
        }
    }
    return false;
}

fn derivePeerName(host: []const u8) []const u8 {
    const dot = std.mem.indexOfScalar(u8, host, '.') orelse host.len;
    const head = host[0..@min(dot, 20)];
    if (config.validName(head)) return head;
    return "peer-1";
}

pub fn badUsage(env: IoEnv, msg: []const u8) !u8 {
    try env.err.print("{s}\n{s}", .{ msg, pair_usage });
    return 2;
}
