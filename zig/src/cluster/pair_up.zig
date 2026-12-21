//! `tensorfold cluster up <model>`: reachability/memory checks, plan admission, and liveness-verified launch.
const std = @import("std");
const platform = @import("sys");
const config = @import("config.zig");
const launch = @import("launch.zig");
const mcdma_link = @import("mcdma_link.zig");
const node = @import("node.zig");
const plan = @import("plan.zig");
const tcp_link = @import("tcp_link.zig");
const store = @import("pair_store.zig");
const pair = @import("pair.zig");
const pair_plan = @import("pair_plan.zig");

const UpPlan = pair_plan.UpPlan;

const UpOpts = struct {
    model_id: []const u8,
    cfg_path_opt: ?[]const u8 = null,
    leader_arg: ?[]const u8 = null,
    tp_override: ?u32 = null,
    mode_arg: []const u8 = "auto",
    tr_override: ?store.PairTransport = null,
    mcdma_lib_override: ?[]const u8 = null,
    rdma_iface_override: ?[]const u8 = null,
    probes_dir: ?[]const u8 = null,
    dry_run: bool = false,
    json_out: bool = false,
};

fn parseUpOpts(env: pair.IoEnv, args: []const []const u8) !?UpOpts {
    var o: UpOpts = .{ .model_id = "" };
    var model_arg: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--dry-run")) {
            o.dry_run = true;
        } else if (std.mem.eql(u8, a, "--json")) {
            o.json_out = true;
        } else if (pair.flagVal(args, &i, "--config") catch return null) |v| {
            o.cfg_path_opt = v;
        } else if (pair.flagVal(args, &i, "--leader") catch return null) |v| {
            o.leader_arg = v;
        } else if (pair.flagVal(args, &i, "--tp") catch return null) |v| {
            const tp_n = std.fmt.parseInt(u32, v, 10) catch return null;
            if (tp_n == 0) return null;
            o.tp_override = tp_n;
        } else if (pair.flagVal(args, &i, "--mode") catch return null) |v| {
            if (!std.mem.eql(u8, v, "auto") and !std.mem.eql(u8, v, "tp") and !std.mem.eql(u8, v, "converged") and !std.mem.eql(u8, v, "disaggregated")) return null;
            o.mode_arg = v;
        } else if (pair.flagVal(args, &i, "--transport") catch return null) |v| {
            o.tr_override = store.PairTransport.parse(v) orelse return null;
        } else if (pair.flagVal(args, &i, "--mcdma-library") catch return null) |v| {
            store.validateAbsPath(v) catch {
                _ = try pair.explainStoreErr(env.err, v, error.InvalidConfigPath);
                return null;
            };
            o.mcdma_lib_override = v;
        } else if (pair.flagVal(args, &i, "--rdma-iface") catch return null) |v| {
            store.validateIface(v) catch {
                _ = try pair.explainStoreErr(env.err, v, error.InvalidIface);
                return null;
            };
            o.rdma_iface_override = v;
        } else if (pair.flagVal(args, &i, "--probes") catch return null) |v| {
            o.probes_dir = v;
        } else if (std.mem.startsWith(u8, a, "-")) {
            return null;
        } else if (model_arg == null) {
            model_arg = a;
        } else return null;
    }
    o.model_id = model_arg orelse return null;
    return o;
}

/// Probes paired nodes, resolves and validates one concrete plan, serializes it, and verifies liveness.
pub fn upCmd(env: pair.IoEnv, args: []const []const u8) !u8 {
    if (args.len == 0 or (args.len == 1 and (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")))) {
        try env.out.writeAll(pair.pair_usage);
        return 0;
    }
    const opts = (try parseUpOpts(env, args)) orelse return pair.badUsage(env, "cluster up: invalid arguments");
    store.validateModelArg(opts.model_id) catch |e| return pair.explainStoreErr(env.err, opts.model_id, e);
    const cfg_path = if (opts.cfg_path_opt) |p| p else try store.defaultConfigPath(env.a);
    const loaded = (store.loadCluster(env.a, env.io, cfg_path) catch |e| return pair.explainStoreErr(env.err, cfg_path, e)) orelse {
        try env.err.print("no paired cluster config at {s}; run `tensorfold cluster pair` first\n", .{cfg_path});
        return 1;
    };
    if (loaded.peers.len == 0) {
        try env.err.writeAll("refused: paired cluster config contains no nodes\n");
        return 1;
    }

    var any_non_loopback = false;
    for (loaded.peers) |p| if (!store.isLoopbackHost(p.address)) {
        any_non_loopback = true;
    };
    const key_path = if (loaded.rank_secret.len > 0) loaded.rank_secret else try store.defaultKeyPath(env.a, env.io, cfg_path);
    store.verifyPrivateRegularFile(env.a, key_path) catch |e| {
        if (any_non_loopback or loaded.rank_secret.len > 0) return pair.explainStoreErr(env.err, key_path, e);
    };
    const key_z = try env.a.dupeSentinel(u8, key_path, 0);
    if (platform.rank_auth.Secret.fromFile(key_z)) |s_val| {
        var secret = s_val;
        std.crypto.secureZero(u8, std.mem.asBytes(&secret));
    } else |e| {
        if (any_non_loopback or loaded.rank_secret.len > 0) {
            try env.err.print("refused: rank secret at {s} failed verification ({s})\n", .{ key_path, @errorName(e) });
            return 1;
        }
    }

    const leader = opts.leader_arg orelse blk: {
        for (loaded.peers) |p| if (p.role == .coordinator) break :blk p.name;
        break :blk loaded.peers[0].name;
    };
    var leader_idx: ?usize = null;
    for (loaded.peers, 0..) |p, idx| if (std.mem.eql(u8, p.name, leader)) {
        leader_idx = idx;
    };
    if (leader_idx == null) {
        try env.err.print("refused: --leader {s} is not a paired node\n", .{leader});
        return 1;
    }

    const cfg_nodes = try env.a.alloc(config.Node, loaded.peers.len);
    const node_names = try env.a.alloc([]const u8, loaded.peers.len);
    for (loaded.peers, cfg_nodes, node_names, 0..) |p, *cn, *nn, idx| {
        nn.* = p.name;
        cn.* = .{
            .name = p.name,
            .address = p.address,
            .backend = p.backend,
            .memory = if (p.memory_gb) |m| m * node.gib else null,
            .gpu_limit = if (p.gpu_limit_gb) |g| g * node.gib else null,
            .library = opts.mcdma_lib_override orelse p.library,
            .bin = p.bin,
            .data_port = config.default_tcp_data_port + @as(u16, @intCast(idx)),
            .kv_port = config.default_tcp_kv_port + @as(u16, @intCast(idx)),
        };
    }

    const probe_cfg: config.Config = .{ .name = loaded.name, .transport = .tcp, .rank_secret = key_path, .nodes = cfg_nodes, .models = &.{} };
    const invs = try env.a.alloc(node.Inventory, cfg_nodes.len);
    var total_usable: u64 = 0;
    var cuda_count: u32 = 0;
    var metal_count: u32 = 0;
    for (cfg_nodes, invs) |*cn, *inv| {
        const is_local = opts.probes_dir == null and (std.mem.eql(u8, cn.name, leader) or store.isLoopbackHost(cn.address));
        inv.* = launch.inventory(env.a, env.runner, probe_cfg, cn.*, is_local) catch |e| {
            try env.err.print("refused: node {s} ({s}) unreachable or probe failed ({s})\n", .{ cn.name, cn.address, @errorName(e) });
            return 1;
        };
        const usable = pair_plan.usableBytes(inv.*);
        if (usable == 0) {
            try env.err.print("refused: node {s} reported 0 usable GPU memory\n", .{cn.name});
            return 1;
        }
        cn.chip = try env.a.dupe(u8, inv.chip.str());
        if (cn.memory == null and inv.memory > 0) cn.memory = inv.memory;
        if (cn.gpu_limit == null and inv.gpu_limit > 0) cn.gpu_limit = inv.gpu_limit;
        total_usable += usable;
        if (cn.backend == .cuda) cuda_count += 1 else metal_count += 1;
    }

    const up_plan = (try buildPlan(env, loaded, cfg_nodes, node_names, invs, opts, leader, key_path, cuda_count, metal_count)) orelse return 1;
    var cfg_buf: std.Io.Writer.Allocating = .init(env.a);
    try pair_plan.writePlanJson(&cfg_buf.writer, up_plan);
    const plan_json = cfg_buf.written();

    var probs: config.Problems = .{ .a = env.a };
    const parsed_cfg = config.parse(env.a, plan_json, &probs) catch {
        for (probs.list.items) |msg| try env.err.print("refused: generated plan invalid: {s}\n", .{msg});
        return 1;
    };
    const parsed_model = parsed_cfg.model(opts.model_id) orelse {
        try env.err.print("refused: generated plan missing model \"{s}\"\n", .{opts.model_id});
        return 1;
    };
    var admit_why: []const u8 = "";
    if (parsed_cfg.transport == .mcdma) {
        mcdma_link.specAll(env.a, parsed_cfg, parsed_model, .{}, &admit_why) catch |err| {
            try env.err.print("refused: MCDMA plan admission failed: {s}\n", .{admit_why});
            return if (mcdma_link.libraryError(err)) 3 else 1;
        };
    } else {
        tcp_link.specAll(env.a, parsed_cfg, parsed_model, &admit_why) catch {
            try env.err.print("refused: TCP plan admission failed: {s}\n", .{admit_why});
            return 1;
        };
    }
    if (opts.probes_dir == null and !opts.dry_run and parsed_model.mode == .converged) {
        try env.err.writeAll("refused: converged TP rounds on real hosts require a real backend.Shard; use --mode disaggregated or --dry-run\n");
        return 1;
    }

    if (!opts.dry_run) {
        store.writePrivateFileAtomic(env.a, env.io, cfg_path, plan_json) catch |e| return pair.explainStoreErr(env.err, cfg_path, e);
    }

    const started = try launch.launchWithSecret(env.a, env.runner, up_plan.cfg, plan_json, up_plan.model, leader, opts.dry_run, key_path);
    for (started) |s| if (!s.ok) {
        try env.err.print("refused: failed to start peer {s}\n", .{s.name});
        return 1;
    };

    var coordinator_started = false;
    var coordinator_pid: i32 = 0;
    var coord_err: ?[]const u8 = null;
    if (!opts.dry_run) {
        const leader_node = cfg_nodes[leader_idx.?];
        const coord_cmd = try coordinatorCommand(env.a, cfg_path, leader_node.bin orelse "tensorfold", leader, opts.model_id, key_path);
        const res = try env.runner.run(env.runner.ptr, env.a, leader, &.{ "/bin/sh", "-c", coord_cmd });
        if (verifyCoordinatorAlive(res)) |pid| {
            coordinator_started = true;
            coordinator_pid = pid;
        } else {
            const msg = try std.fmt.allocPrint(env.a, "coordinator {s} failed liveness check during startup (exit {d})", .{ leader, res.code });
            coord_err = msg;
            try env.err.print("refused: {s}\n", .{msg});
        }
    }

    const total_gib = total_usable / node.gib;
    if (opts.json_out) {
        try writeUpJson(env.out, up_plan, cfg_nodes, invs, total_gib, opts.dry_run, coordinator_started, coordinator_pid, coord_err, started.len);
        return if (coord_err != null) 1 else 0;
    }
    if (coord_err != null) return 1;
    try env.out.print("cluster up: {s} serving {s} (mode={s}, tp={d}, pipeline={d}, interconnect={s}, transport={s})\n", .{ loaded.name, opts.model_id, @tagName(up_plan.model.mode), up_plan.tp, up_plan.pipeline, up_plan.ic.label, @tagName(up_plan.ic.transport) });
    if (up_plan.ic.fallback_reason) |reason| try env.out.print("interconnect fallback: {s}\n", .{reason});
    try env.out.print("leader: {s}, nodes: {d}, usable memory: {d} GiB, rank_secret: 0600 verified ({s})\n", .{ leader, invs.len, total_gib, store.redacted });
    for (cfg_nodes, invs) |cn, inv| {
        try env.out.print("  node {s}: {s} ({s}, {d} GiB usable, reachable)\n", .{ cn.name, inv.chip.str(), @tagName(cn.backend), pair_plan.usableBytes(inv) / node.gib });
    }
    if (opts.dry_run) {
        try env.out.print("dry run: {d} peer launch(es) planned, no remote process started\n", .{started.len});
    } else {
        try env.out.print("coordinator {s} verified and launched {d} peer(s) with 0600 rank-secret path\n", .{ leader, started.len });
    }
    return 0;
}

fn writeUpJson(
    out: *std.Io.Writer,
    up_plan: UpPlan,
    cfg_nodes: []const config.Node,
    invs: []const node.Inventory,
    total_gib: u64,
    dry_run: bool,
    coordinator_started: bool,
    coordinator_pid: i32,
    coord_err: ?[]const u8,
    peers_launched: usize,
) !void {
    const JNode = struct { name: []const u8, address: []const u8, backend: []const u8, chip: []const u8, usable_gib: u64, reachable: bool };
    var jbuf: [64]JNode = undefined;
    const n_j = @min(invs.len, jbuf.len);
    for (cfg_nodes[0..n_j], invs[0..n_j], jbuf[0..n_j]) |cn, inv, *jn| {
        jn.* = .{ .name = cn.name, .address = cn.address, .backend = @tagName(cn.backend), .chip = inv.chip.str(), .usable_gib = pair_plan.usableBytes(inv) / node.gib, .reachable = true };
    }
    try std.json.Stringify.value(.{
        .command = "up",
        .cluster = up_plan.loaded.name,
        .model = up_plan.model.id,
        .leader = up_plan.leader,
        .mode = @tagName(up_plan.model.mode),
        .tp = up_plan.tp,
        .pipeline = up_plan.pipeline,
        .transport = @tagName(up_plan.ic.transport),
        .interconnect = up_plan.ic.id,
        .interconnect_label = up_plan.ic.label,
        .fallback_reason = up_plan.ic.fallback_reason,
        .link_gbps = up_plan.ic.gbps,
        .link_count = up_plan.cfg.links.len,
        .total_usable_gib = total_gib,
        .rank_secret_verified = true,
        .rank_secret = store.redacted,
        .dry_run = dry_run,
        .coordinator_started = coordinator_started,
        .coordinator_pid = coordinator_pid,
        .@"error" = coord_err,
        .peers_launched = peers_launched,
        .prefill = up_plan.model.prefill,
        .decode = up_plan.model.decode,
        .tp_groups = up_plan.tp_groups,
        .nodes = jbuf[0..n_j],
    }, .{}, out);
    try out.writeByte('\n');
}

/// Launches the coordinator against its 0600 config and polls child liveness past startup.
fn coordinatorCommand(
    a: std.mem.Allocator,
    cfg_path: []const u8,
    bin: []const u8,
    leader: []const u8,
    model_id: []const u8,
    rank_secret: []const u8,
) ![]const u8 {
    const log_dir = std.fs.path.dirname(cfg_path) orelse ".";
    const log_path = try std.fs.path.join(a, &.{ log_dir, "coordinator.log" });
    return std.fmt.allocPrint(
        a,
        "{{ nohup {s} node --name {s} --leader {s} --model {s} --cluster {s} --rank-secret {s} >> {s} 2>&1 < /dev/null & pid=$!; i=0; while [ $i -lt 6 ]; do if ! kill -0 \"$pid\" 2>/dev/null; then wait \"$pid\"; rc=$?; echo \"exited $rc\"; [ \"$rc\" -ne 0 ] && exit \"$rc\"; exit 1; fi; sleep 0.05; i=$((i+1)); done; echo \"started $pid\"; }}",
        .{ try shellQuote(a, bin), try shellQuote(a, leader), try shellQuote(a, leader), try shellQuote(a, model_id), try shellQuote(a, cfg_path), try shellQuote(a, rank_secret), try shellQuote(a, log_path) },
    );
}

fn verifyCoordinatorAlive(res: launch.Output) ?i32 {
    if (res.code != 0) return null;
    const line = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (!std.mem.startsWith(u8, line, "started ")) return null;
    const pid = std.fmt.parseInt(i32, std.mem.trim(u8, line["started ".len..], " \t\r\n"), 10) catch return null;
    if (pid < 0) return null;
    if (pid > 0 and comptime !platform.windows) {
        if (platform.c.kill(pid, @fromBackingInt(@intCast(0))) != 0) return null;
    }
    return pid;
}

fn shellQuote(a: std.mem.Allocator, text: []const u8) ![]const u8 {
    if (std.mem.indexOfScalar(u8, text, 0) != null) return error.InvalidShellArgument;
    var safe = text.len > 0;
    for (text) |ch| if (!std.ascii.isAlphanumeric(ch) and std.mem.indexOfScalar(u8, "_./+,-", ch) == null) {
        safe = false;
        break;
    };
    if (safe) return text;
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, '\'');
    for (text) |ch| if (ch == '\'') try out.appendSlice(a, "'\\''") else try out.append(a, ch);
    try out.append(a, '\'');
    return out.items;
}

fn buildPlan(
    env: pair.IoEnv,
    loaded: store.PairedCluster,
    cfg_nodes: []config.Node,
    node_names: []const []const u8,
    invs: []const node.Inventory,
    opts: UpOpts,
    leader: []const u8,
    key_path: []const u8,
    cuda_count: u32,
    metal_count: u32,
) !?UpPlan {
    const mixed_backends = cuda_count > 0 and metal_count > 0;
    const mode: plan.Mode = if (std.mem.eql(u8, opts.mode_arg, "auto"))
        (if (mixed_backends) .disaggregated else .converged)
    else if (std.mem.eql(u8, opts.mode_arg, "disaggregated"))
        .disaggregated
    else
        .converged;
    if (mode == .converged and mixed_backends) {
        try env.err.writeAll("refused: cannot form a tensor-parallel group across mixed CUDA and Metal nodes; use --mode disaggregated\n");
        return null;
    }
    if (mode == .disaggregated and cfg_nodes.len < 2) {
        try env.err.writeAll("refused: disaggregated mode requires at least 2 paired nodes\n");
        return null;
    }

    const n_nodes: u32 = @intCast(cfg_nodes.len);
    const tp: u32 = if (mode == .disaggregated)
        1
    else if (opts.tp_override) |want| blk: {
        if (want > n_nodes or n_nodes % want != 0) {
            try env.err.print("refused: --tp {d} does not divide {d} paired nodes\n", .{ want, n_nodes });
            return null;
        }
        break :blk want;
    } else n_nodes;
    const pipeline: u32 = if (mode == .disaggregated) 1 else n_nodes / tp;

    var prefill_list: std.ArrayList([]const u8) = .empty;
    var decode_list: std.ArrayList([]const u8) = .empty;
    var tp_groups: std.ArrayList([]const []const u8) = .empty;
    if (mode == .disaggregated) {
        if (mixed_backends) {
            for (cfg_nodes) |cn| {
                if (cn.backend == .cuda) try prefill_list.append(env.a, cn.name) else try decode_list.append(env.a, cn.name);
            }
        } else {
            const split = cfg_nodes.len / 2;
            for (cfg_nodes[0..split]) |cn| try prefill_list.append(env.a, cn.name);
            for (cfg_nodes[split..]) |cn| try decode_list.append(env.a, cn.name);
        }
    } else {
        var g: u32 = 0;
        while (g < pipeline) : (g += 1) try tp_groups.append(env.a, node_names[g * tp .. (g + 1) * tp]);
    }

    const tr_pref = opts.tr_override orelse loaded.transport;
    var ic = pair_plan.detectInterconnect(tr_pref, invs, cuda_count, metal_count);
    var links_slice: []config.Link = &.{};
    var resolved_ifaces: []const ?[]const u8 = &.{};
    if (ic.transport == .mcdma) {
        var why: []const u8 = "";
        if (try pair_plan.buildMcdmaLinks(env.a, cfg_nodes, invs, loaded.peers, ic.id, opts.rdma_iface_override, &why)) |built| {
            links_slice = built.links;
            resolved_ifaces = built.ifaces;
        } else if (tr_pref == .auto) {
            ic = .{ .id = "tcp", .label = "Authenticated TCP (HMAC+AEAD)", .gbps = 10, .transport = .tcp, .fallback_reason = why };
        } else {
            try env.err.print("refused: --transport {s} requires complete RDMA/MCDMA metadata: {s}; pass --mcdma-library and --rdma-iface or use --transport tcp\n", .{ tr_pref.label(), why });
            return null;
        }
    }

    const model_def: config.Model = .{
        .id = opts.model_id,
        .path = opts.model_id,
        .nodes = node_names,
        .mode = mode,
        .layout = if (mode == .converged) .{ .tensor = tp, .pipeline = pipeline } else .{},
        .prefill = prefill_list.items,
        .decode = decode_list.items,
    };
    const models_slice = try env.a.alloc(config.Model, 1);
    models_slice[0] = model_def;
    const plan_cfg: config.Config = .{
        .name = loaded.name,
        .transport = ic.transport,
        .rank_secret = key_path,
        .nodes = cfg_nodes,
        .links = links_slice,
        .models = models_slice,
    };
    return .{ .cfg = plan_cfg, .model = model_def, .ic = ic, .leader = leader, .tp = tp, .pipeline = pipeline, .tp_groups = tp_groups.items, .loaded = loaded, .resolved_ifaces = resolved_ifaces };
}
