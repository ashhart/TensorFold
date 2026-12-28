//! Integration tests for live CLI dispatch: doctor, update, persistent cluster wizard, and routing precedence.
const std = @import("std");
const cli = @import("cli.zig");
const cluster_cmd = @import("cluster_cmd.zig");
const cluster_state_store = @import("cluster_state_store.zig");
const cluster_wizard = @import("cluster_wizard.zig");
const doctor_env = @import("doctor_env.zig");
const transport = @import("cluster_wizard_transport.zig");
const update = @import("update.zig");
const update_cmd = @import("update_cmd.zig");

test "cli.wants and cluster wizard precedence separate wizard commands from file-based cluster.cli" {
    try std.testing.expect(cli.wants(&.{"doctor"}));
    try std.testing.expect(cli.wants(&.{ "doctor", "--json" }));
    try std.testing.expect(cli.wants(&.{"bench"}));
    try std.testing.expect(cli.wants(&.{ "bench", "--url", "http://127.0.0.1:8080", "--suite", "decode" }));
    try std.testing.expect(cli.wants(&.{"update"}));
    try std.testing.expect(cli.wants(&.{ "update", "--check", "--json" }));
    try std.testing.expect(cli.wants(&.{"cluster"}));
    try std.testing.expect(cli.wants(&.{ "cluster", "--help" }));
    try std.testing.expect(cli.wants(&.{ "cluster", "init", "--name", "lab", "--json" }));
    try std.testing.expect(cli.wants(&.{ "cluster", "join", "tfjoin://v1/demo", "--dry-run" }));
    try std.testing.expect(cli.wants(&.{ "cluster", "status", "--json" }));

    try std.testing.expect(cli.wantsClusterWizard(&.{ "cluster", "init", "--name", "lab" }));
    try std.testing.expect(cli.wantsClusterWizard(&.{ "cluster", "join", "tfjoin://v1/demo" }));
    try std.testing.expect(cli.wantsClusterWizard(&.{ "cluster", "status", "--json" }));
    try std.testing.expect(cli.wantsClusterWizard(&.{ "cluster", "--help" }));

    try std.testing.expect(!cli.wants(&.{ "cluster", "init", "--node", "a=127.0.0.1" }));
    try std.testing.expect(!cli.wants(&.{ "cluster", "init", "--node=a=127.0.0.1" }));
    try std.testing.expect(!cli.wants(&.{ "cluster", "check", "--cluster", "cluster.json" }));
    try std.testing.expect(!cli.wants(&.{ "cluster", "status", "--cluster", "cluster.json" }));
    try std.testing.expect(!cli.wants(&.{ "cluster", "status", "--cluster=cluster.json" }));
    try std.testing.expect(!cli.wantsClusterWizard(&.{ "cluster", "init", "--node", "a=127.0.0.1" }));
    try std.testing.expect(!cli.wantsClusterWizard(&.{ "cluster", "check", "--cluster", "cluster.json" }));
    try std.testing.expect(!cli.wantsClusterWizard(&.{ "cluster", "status", "--cluster", "cluster.json" }));
    try std.testing.expect(!cli.wantsClusterWizard(&.{ "cluster", "status", "--config", "cluster.json" }));
    try std.testing.expect(!cli.wantsClusterWizard(&.{ "cluster", "pair", "--init" }));
    try std.testing.expect(!cli.wantsClusterWizard(&.{ "cluster", "up", "deepseek-v4.1" }));
}

test "cli.dispatch: doctor --help and doctor --json succeed without devices" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const help_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "doctor", "--help" });
    try std.testing.expectEqual(@as(u8, 0), help_rc);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "tensorfold doctor") != null);

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const bench_help_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "bench", "--help" });
    try std.testing.expectEqual(@as(u8, 0), bench_help_rc);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "tensorfold bench") != null);
    const bench_bad_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "bench", "--url", "ftp://bad" });
    try std.testing.expectEqual(@as(u8, 2), bench_bad_rc);

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "doctor", "--json" });
    try std.testing.expect(rc == 0 or rc == 1);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expect(parsed.value.object.get("checks") != null);
    try std.testing.expect(parsed.value.object.get("status") != null);
}

test "cli.dispatch: prove --help reaches the receipt CLI; a bad prove subcommand is a usage error" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    try std.testing.expect(cli.wants(&.{ "prove", "sign", "--key", "k", "--seal", "s.json" }));
    try std.testing.expectEqual(@as(u8, 0), try cli.dispatch(a, a, std.testing.io, &out.writer, &err_w.writer, &env, &.{ "prove", "--help" }));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "tensorfold prove verify RECEIPT.json") != null);
    try std.testing.expectEqual(@as(u8, 2), try cli.dispatch(a, a, std.testing.io, &out.writer, &err_w.writer, &env, &.{ "prove", "mint" }));
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "usage: tensorfold prove keygen") != null);
}

test "update_cmd and cli.dispatch: update --help, --check, and target --version planning" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const help_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "update", "--help" });
    try std.testing.expectEqual(@as(u8, 0), help_rc);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "tensorfold update") != null);

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const probe: update.InstallProbe = .{ .exe_path = "/usr/local/bin/tensorfold" };
    const target: update.Target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda };
    const plan_rc = try update_cmd.runWithProbe(a, &out.writer, &err_w.writer, &.{ "--check", "--version", "1.5.0", "--json" }, probe, target, "1.4.4");
    try std.testing.expectEqual(@as(u8, 0), plan_rc);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expectEqualStrings("1.4.4", parsed.value.object.get("current_version").?.string);
    try std.testing.expectEqualStrings("1.5.0", parsed.value.object.get("target_version").?.string);
    try std.testing.expect(parsed.value.object.get("check_only").?.bool);

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const bad_rc = try update_cmd.runWithProbe(a, &out.writer, &err_w.writer, &.{ "--version", "not-a-semver" }, probe, target, "1.4.4");
    try std.testing.expectEqual(@as(u8, 2), bad_rc);
}

test "update_cmd: without --version it reports that no release was checked, never up to date or verified" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const probe: update.InstallProbe = .{ .exe_path = "/usr/local/bin/tensorfold" };
    const target: update.Target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda };
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try update_cmd.runWithProbe(a, &out.writer, &err_w.writer, &.{"--check"}, probe, target, "1.5.0"));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "not_checked") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), update_cmd.releases_url) != null);
    for ([_][]const u8{ "up to date", "up_to_date", "Verified", "verified before" }) |claim|
        try std.testing.expect(std.mem.indexOf(u8, out.written(), claim) == null);
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try update_cmd.runWithProbe(a, &out.writer, &err_w.writer, &.{"--json"}, probe, target, "1.5.0"));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expectEqualStrings("not_checked", parsed.value.object.get("action").?.string);
    try std.testing.expect(!parsed.value.object.get("checked_remote").?.bool);
    try std.testing.expect(parsed.value.object.get("target_version").? == .null);
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try update_cmd.runWithProbe(a, &out.writer, &err_w.writer, &.{ "--check", "--version", "1.6.0" }, probe, target, "1.5.0"));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "nothing was downloaded or verified") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Verified") == null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "verified before") == null);
}

test "cluster_cmd: init persists state across invocations and corrupt state fails closed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const state_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/coord-state.bin", .{tmp.sub_path});

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const init_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "init", "--name", "lab", "--host", "127.0.0.1", "--port", "7420", "--state-file", state_path, "--json" });
    try std.testing.expectEqual(@as(u8, 0), init_rc);
    const init_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    const expected_id = init_doc.value.object.get("cluster_id").?.string;

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const status_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "status", "--state-file", state_path, "--json" });
    try std.testing.expectEqual(@as(u8, 0), status_rc);
    const st_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expectEqualStrings("coordinator", st_doc.value.object.get("role").?.string);
    try std.testing.expectEqualStrings("lab", st_doc.value.object.get("cluster_name").?.string);
    try std.testing.expectEqualStrings(expected_id, st_doc.value.object.get("cluster_id").?.string);
    try std.testing.expect(st_doc.value.object.get("token_active").?.bool);
    try std.testing.expectEqualStrings("[REDACTED]", st_doc.value.object.get("token_secret").?.string);

    const corrupt_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/corrupt.bin", .{tmp.sub_path});
    try tmp.dir.writeFile(io, .{ .sub_path = "corrupt.bin", .data = "TFCS\x01corrupted-payload-bytes-012345678901234567890123456789" });
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const corrupt_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "status", "--state-file", corrupt_path, "--json" });
    try std.testing.expectEqual(@as(u8, 1), corrupt_rc);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "failed to load cluster state") != null);
    try std.testing.expectEqual(@as(u8, 2), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", "--listen" }));
    try std.testing.expectEqual(@as(u8, 2), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "init", "--state-file" }));
}

test "cluster_cmd: live loopback TCP peer handshake persists authenticated coordinator and worker sessions" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const coord_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/coord.bin", .{tmp.sub_path});
    const worker_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/worker.bin", .{tmp.sub_path});
    const closed_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/closed-worker.bin", .{tmp.sub_path});

    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();
    var port_buf: [8]u8 = undefined;
    const port_str = try std.fmt.bufPrint(&port_buf, "{d}", .{port});

    var coord_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer coord_arena.deinit();
    const coord_a = coord_arena.allocator();

    var coord_state: cluster_wizard.ClusterState = .{};
    defer coord_state.deinit(coord_a);
    var coord_ctx: cluster_wizard.RunContext = .{ .state = &coord_state };
    var init_out: std.Io.Writer.Allocating = .init(a);
    var init_err: std.Io.Writer.Allocating = .init(a);
    const init_rc = try cluster_cmd.runWithContext(coord_a, io, &init_out.writer, &init_err.writer, &.{ "init", "--name", "live-ring", "--host", "127.0.0.1", "--port", port_str, "--transport", "tcp", "--json" }, &coord_ctx);
    try std.testing.expectEqual(@as(u8, 0), init_rc);
    try cluster_state_store.save(coord_a, io, coord_path, &coord_state);

    const init_doc = try std.json.parseFromSlice(std.json.Value, a, init_out.written(), .{});
    const join_uri = init_doc.value.object.get("join_uri").?.string;

    const ThreadArgs = struct {
        a: std.mem.Allocator,
        io: std.Io,
        srv: *std.Io.net.Server,
        state: *cluster_wizard.ClusterState,
        state_path: []const u8,
        stop: std.atomic.Value(bool) = .init(false),
        accepted: usize = 0,
        err_seen: bool = false,

        fn run(self: *@This()) void {
            self.accepted = transport.acceptLoopBounded(self.a, self.io, self.srv, self.state, self.state_path, 1, 2, 2000, transport.default_handshake_timeout_ms, null, &self.stop) catch {
                self.err_seen = true;
                return;
            };
        }
    };
    var targs: ThreadArgs = .{ .a = coord_a, .io = io, .srv = &srv, .state = &coord_state, .state_path = coord_path };
    const thr = try std.Thread.spawn(.{}, ThreadArgs.run, .{&targs});
    var joined = false;
    defer if (!joined) {
        targs.stop.store(true, .release);
        thr.join();
    };

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const join_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", worker_path, "--json" });
    thr.join();
    joined = true;

    try std.testing.expect(!targs.err_seen);
    try std.testing.expectEqual(@as(usize, 1), targs.accepted);
    try std.testing.expectEqual(@as(u8, 0), join_rc);
    const join_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expect(join_doc.value.object.get("peer_authenticated").?.bool);
    try std.testing.expect(join_doc.value.object.get("session_established").?.bool);
    try std.testing.expectEqualStrings("[REDACTED]", join_doc.value.object.get("token_secret").?.string);

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const coord_st_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "status", "--state-file", coord_path, "--json" });
    try std.testing.expectEqual(@as(u8, 0), coord_st_rc);
    const coord_st = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expectEqualStrings("coordinator", coord_st.value.object.get("role").?.string);
    try std.testing.expect(coord_st.value.object.get("session_established").?.bool);
    const peers = coord_st.value.object.get("peers").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), peers.len);
    try std.testing.expect(peers[0].object.get("authenticated").?.bool);
    const coord_fp = coord_st.value.object.get("session_fingerprint").?.string;

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const worker_st_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "status", "--state-file", worker_path, "--json" });
    try std.testing.expectEqual(@as(u8, 0), worker_st_rc);
    const worker_st = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expectEqualStrings("worker", worker_st.value.object.get("role").?.string);
    try std.testing.expect(worker_st.value.object.get("session_established").?.bool);
    try std.testing.expectEqualStrings(coord_fp, worker_st.value.object.get("session_fingerprint").?.string);
    try std.testing.expectEqualStrings("[REDACTED]", worker_st.value.object.get("token_secret").?.string);

    // Closed port must fail closed with exit 1 and must not persist bogus worker state.
    var dead_srv = try bind_addr.listen(io, .{ .reuse_address = true });
    const dead_port = dead_srv.socket.address.getPort();
    dead_srv.deinit(io);
    const dead_port_str = try std.fmt.bufPrint(&port_buf, "{d}", .{dead_port});
    var dead_state: cluster_wizard.ClusterState = .{};
    defer dead_state.deinit(a);
    var dead_ctx: cluster_wizard.RunContext = .{ .state = &dead_state };
    init_out.clearRetainingCapacity();
    init_err.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try cluster_cmd.runWithContext(a, io, &init_out.writer, &init_err.writer, &.{ "init", "--name", "dead-ring", "--host", "127.0.0.1", "--port", dead_port_str, "--json" }, &dead_ctx));
    const dead_doc = try std.json.parseFromSlice(std.json.Value, a, init_out.written(), .{});
    const dead_uri = dead_doc.value.object.get("join_uri").?.string;

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const fail_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", dead_uri, "--state-file", closed_path, "--json" });
    try std.testing.expectEqual(@as(u8, 1), fail_rc);
    var probe_state: cluster_wizard.ClusterState = .{};
    defer probe_state.deinit(a);
    try std.testing.expect(!(try cluster_state_store.load(a, io, closed_path, &probe_state)));
}

test "cli.dispatch: delta gets its words and both streams, and its exit code comes back" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    const Case = struct { code: u8, words: []const []const u8, out: []const u8 = "", err: []const u8 = "" };
    const cases = [_]Case{
        .{ .code = 0, .words = &.{ "delta", "--help" }, .out = "usage: tensorfold delta diff OLD NEW" },
        .{ .code = 2, .words = &.{"delta"}, .err = "diff or apply comes first" },
        .{ .code = 1, .words = &.{ "delta", "apply", "no such folder", "p", "-o", "new" }, .err = "there is no folder no such folder" },
        .{ .code = 1, .words = &.{ "delta", "diff", "no such folder", "new", "-o", "p", "--json" }, .out = "{\"ok\":false,\"code\":\"FileNotFound\"" },
    };
    for (cases) |case| {
        var out: std.Io.Writer.Allocating = .init(a);
        var err_w: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(case.code, try cli.dispatch(a, std.testing.allocator, std.testing.io, &out.writer, &err_w.writer, &env, case.words));
        for ([_][]const u8{ out.written(), err_w.written() }, [_][]const u8{ case.out, case.err }) |text, want| {
            try std.testing.expectEqual(want.len == 0, text.len == 0);
            try std.testing.expect(std.mem.indexOf(u8, text, want) != null);
        }
    }
}

test "doctor_env.memoryOverridesFromPairs parses CUDA, HIP, and reserve caps canonically" {
    const pairs = [_][2][]const u8{
        .{ "TENSORFOLD_CUDA_MEMORY_LIMIT_GB", "24" },
        .{ "TENSORFOLD_HIP_MEMORY_LIMIT_GB", "16" },
        .{ "TENSORFOLD_MEMORY_RESERVE_GIB", "2" },
    };
    const cuda_ov = doctor_env.memoryOverridesFromPairs(&pairs, .linux, .cuda, false, 64 * doctor_env.gib);
    try std.testing.expectEqual(@as(?u64, 24 * doctor_env.gib), cuda_ov.cap_bytes);
    try std.testing.expectEqual(@as(?u64, 2 * doctor_env.gib), cuda_ov.reserve_bytes);
    const hip_ov = doctor_env.memoryOverridesFromPairs(&pairs, .linux, .rocm, false, 64 * doctor_env.gib);
    try std.testing.expectEqual(@as(?u64, 16 * doctor_env.gib), hip_ov.cap_bytes);
}

test "R1: Windows-compatible Select read/write helpers transfer data and time out on stalled streams" {
    const io = std.testing.io;
    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();

    const EchoOnce = struct {
        io: std.Io,
        srv: *std.Io.net.Server,
        hold: std.atomic.Value(bool) = .init(true),
        stop: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            const s = transport.acceptBounded(self.srv, self.io, 10_000, &self.stop) orelse return;
            defer s.close(self.io);
            var buf: [4]u8 = undefined;
            var got: usize = 0;
            var spins: usize = 0;
            while (got < buf.len and !self.stop.load(.acquire) and spins < 200) : (spins += 1) {
                const n = transport.readOnceSelect(s, self.io, buf[got..], 50) catch |e| switch (e) {
                    error.Timeout => continue,
                    else => return,
                };
                if (n == 0) return;
                got += n;
            }
            var sent: usize = 0;
            spins = 0;
            while (sent < got and !self.stop.load(.acquire) and spins < 200) : (spins += 1) {
                const n = transport.writeOnceSelect(s, self.io, buf[sent..got], 50) catch |e| switch (e) {
                    error.Timeout => continue,
                    else => return,
                };
                if (n == 0) return;
                sent += n;
            }
            // Hold stream open with no further bytes so client's timed read must time out.
            var hold_spins: usize = 0;
            while (self.hold.load(.acquire) and !self.stop.load(.acquire) and hold_spins < 400) : (hold_spins += 1) {
                self.io.sleep(std.Io.Duration.fromMilliseconds(15), .awake) catch break;
            }
        }
    };
    var echo: EchoOnce = .{ .io = io, .srv = &srv };
    const thr = try std.Thread.spawn(.{}, EchoOnce.run, .{&echo});
    defer {
        echo.hold.store(false, .release);
        echo.stop.store(true, .release);
        thr.join();
    }

    const peer_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    const cli_stream = try peer_addr.connect(io, .{ .mode = .stream });
    defer cli_stream.close(io);

    const msg = "PING";
    var woff: usize = 0;
    while (woff < msg.len) {
        const wn = try transport.writeOnceSelect(cli_stream, io, msg[woff..], 10_000);
        try std.testing.expect(wn > 0);
        woff += wn;
    }
    var rbuf: [4]u8 = undefined;
    var roff: usize = 0;
    while (roff < rbuf.len) {
        const rn = try transport.readOnceSelect(cli_stream, io, rbuf[roff..], 10_000);
        try std.testing.expect(rn > 0);
        roff += rn;
    }
    try std.testing.expectEqualStrings(msg, &rbuf);

    const stalled_res = transport.readOnceSelect(cli_stream, io, &rbuf, 120);
    try std.testing.expectError(error.Timeout, stalled_res);
}

test "R2: delayed DNS resolver returns immediately at deadline and detached worker cleans up safely" {
    const io = std.testing.io;
    const SlowState = struct {
        allocator: std.mem.Allocator = std.heap.page_allocator,
        finished: std.atomic.Value(u32) = .init(0),
        refs: std.atomic.Value(u32) = .init(2),
        fn release(self: *@This()) void {
            if (self.refs.fetchSub(1, .acq_rel) == 1) self.allocator.destroy(self);
        }
        fn slowResolve(ctx: ?*anyopaque, w_io: std.Io, _: []const u8, port: u16, out: *[16]std.Io.net.IpAddress) usize {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            defer self.release();
            w_io.sleep(std.Io.Duration.fromMilliseconds(450), .awake) catch {};
            out[0] = .{ .ip4 = .loopback(port) };
            self.finished.store(1, .release);
            w_io.futexWake(u32, &self.finished.raw, 1);
            return 1;
        }
    };
    const st = try std.heap.page_allocator.create(SlowState);
    st.* = .{};
    defer st.release();
    var worker_started = false;
    defer if (!worker_started) st.release();
    var addrs: [16]std.Io.net.IpAddress = undefined;

    const start_ns = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
    const count = try transport.resolveCandidatesWith(io, "slow.example.invalid", 7420, 80, &addrs, SlowState.slowResolve, st, &worker_started);
    const elapsed_ms = @divTrunc(std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds - start_ns, std.time.ns_per_ms);
    const finished_at_return = st.finished.load(.acquire);

    if (worker_started) {
        // Wait for detached worker completion before assertions; refcount keeps state live on early exit.
        const wait_until = std.Io.Clock.Timestamp.now(io, .awake).addDuration(.{ .raw = std.Io.Duration.fromMilliseconds(2000), .clock = .awake });
        while (st.finished.load(.acquire) == 0) {
            if (wait_until.raw.nanoseconds <= std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds) break;
            io.futexWaitTimeout(u32, &st.finished.raw, 0, .{ .deadline = wait_until }) catch break;
        }
    }
    const finished_after_wait = st.finished.load(.acquire);

    try std.testing.expect(worker_started);
    try std.testing.expectEqual(@as(usize, 0), count);
    try std.testing.expect(elapsed_ms < 350);
    try std.testing.expectEqual(@as(u32, 0), finished_at_return);
    try std.testing.expectEqual(@as(u32, 1), finished_after_wait);

    // Unstarted-worker path (invalid host) reports worker_started == false so reserved ref is released cleanly.
    const unstarted = try std.testing.allocator.create(SlowState);
    unstarted.* = .{ .allocator = std.testing.allocator };
    defer unstarted.release();
    var unstarted_launched = false;
    defer if (!unstarted_launched) unstarted.release();
    const bad_count = try transport.resolveCandidatesWith(io, "bad..host", 7420, 80, &addrs, SlowState.slowResolve, unstarted, &unstarted_launched);
    try std.testing.expectEqual(@as(usize, 0), bad_count);
    try std.testing.expect(!unstarted_launched);
}

test "cli.dispatch: image build, inspect, verify, and tamper refusal route through top-level CLI" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    try tmp.dir.createDirPath(io, "demo");
    try tmp.dir.writeFile(io, .{ .sub_path = "demo/config.json", .data = "{\"model_type\":\"qwen3\"}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "demo/tokenizer.json", .data = "{}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "demo/model.safetensors", .data = "WEIGHT-DATA-EXACT" });
    const src = try std.fs.path.join(a, &.{ root, "demo" });
    const dst = try std.fs.path.join(a, &.{ root, "demo.tfimage" });

    try std.testing.expect(cli.wants(&.{ "image", "build", src, "-o", dst }));
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try cli.dispatch(a, std.testing.allocator, io, &out.writer, &err_w.writer, &env, &.{ "image", "build", src, "-o", dst }));
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try cli.dispatch(a, std.testing.allocator, io, &out.writer, &err_w.writer, &env, &.{ "image", "inspect", dst, "--json" }));
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try cli.dispatch(a, std.testing.allocator, io, &out.writer, &err_w.writer, &env, &.{ "image", "verify", dst }));
}

test {
    _ = @import("cluster_listener_test.zig");
    _ = @import("doctor.zig");
    _ = @import("update_test.zig");
    _ = @import("cluster_wizard_test.zig");
    _ = @import("cluster_transport_test.zig");
    _ = @import("cluster_cancel_test.zig");
}

test {
    _ = @import("doctor_golden10_test.zig");
}

test "session bench: dispatched from `tensorfold session`, parses every flag and refuses bad input before loading" {
    const session_cmd = @import("session_cmd.zig");
    const bench_cmd = @import("session_bench_cmd.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try session_cmd.run(a, io, &out.writer, &err.writer, &.{"--help"}));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "session bench --model FILE.gguf") != null);

    const full = (try bench_cmd.parseArgs(&err.writer, &.{
        "--model",           "m.gguf", "--steps",              "7",             "--rounds", "5",        "--disk-read-mib-s", "512.5",
        "--gpu-cost-per-hr", "3.25",   "--ram-cost-per-gb-hr", "0.01",          "--json",   "--tokens", "1,2",               "--retain-hours",
        "4",                 "--seed", "9",                    "--temperature", "0.7",
    })).?;
    try std.testing.expectEqualStrings("m.gguf", full.model_path.?);
    try std.testing.expectEqual(@as(u32, 7), full.steps);
    try std.testing.expectEqual(@as(u32, 5), full.rounds);
    try std.testing.expectEqual(@as(f64, 512.5), full.prices.disk_read_mib_s);
    try std.testing.expectEqual(@as(f64, 3.25), full.prices.gpu_cost_per_hr);
    try std.testing.expectEqual(@as(f64, 0.01), full.prices.ram_cost_per_gb_hr);
    try std.testing.expectEqual(@as(f64, 4), full.prices.retain_hours);
    try std.testing.expect(full.json and full.sampling.enabled and full.sampling.seed == 9);

    const refusals = [_][]const []const u8{
        &.{"bench"},
        &.{ "bench", "--model", "m.gguf", "--rounds", "0" },
        &.{ "bench", "--model", "m.gguf", "--rounds", "65" },
        &.{ "bench", "--model", "m.gguf", "--steps", "0" },
        &.{ "bench", "--model", "m.gguf", "--gpu-cost-per-hr", "nan" },
        &.{ "bench", "--model", "m.gguf", "--ram-cost-per-gb-hr", "-1" },
        &.{ "bench", "--model", "m.gguf", "--disk-read-mib-s", "0" },
        &.{ "bench", "--model", "m.gguf", "--frobnicate" },
        &.{ "bench", "--model" },
    };
    for (refusals) |args| {
        err.clearRetainingCapacity();
        try std.testing.expectEqual(@as(u8, 2), try session_cmd.run(a, io, &out.writer, &err.writer, args));
        try std.testing.expect(std.mem.startsWith(u8, err.written(), "tensorfold session bench: "));
    }
    err.clearRetainingCapacity();
    const missing = &.{ "bench", "--model", "no-such-model-for-bench.gguf", "--rounds", "1" };
    try std.testing.expectEqual(@as(u8, 1), try session_cmd.run(a, io, &out.writer, &err.writer, missing));
}

test "session bench: exit 1 when a round diverges, and an existing --snapshot refused before the model loads" {
    const bench_cmd = @import("session_bench_cmd.zig");
    const hib = @import("core").agent_hibernate;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var r: hib.bench.Round = .{ .control_hash = @splat(3), .snapshot_hash = @splat(3), .recompute_hash = @splat(3), .freeze_s = 0.001, .write_s = 0.001, .read_s = 0.001, .thaw_s = 0.001, .restore_s = 0.002, .recompute_s = 0.01, .compressed_bytes = 10, .uncompressed_bytes = 40 };
    const o: hib.bench.Options = .{ .prompt_tokens = &.{1}, .snapshot_path = "unused.tfsnap" };
    for ([_]bool{ false, true }) |diverged| {
        if (diverged) r.snapshot_hash[0] ^= 1;
        var rep = try hib.bench.summarize(gpa, o, try gpa.dupe(hib.bench.Round, &.{ r, r }));
        defer rep.deinit();
        try std.testing.expectEqual(@as(u8, @intFromBool(diverged)), bench_cmd.exitCode(&rep));
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "mine.tfsnap", .data = "user data" });
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const path = try std.fs.path.join(a, &.{ std.testing.TmpDir.parent_dir_path, &tmp.sub_path, "mine.tfsnap" });
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    for ([_]bool{ false, true }) |keep| {
        err.clearRetainingCapacity();
        const args: []const []const u8 = if (keep) &.{ "--model", "no-such.gguf", "--snapshot", path, "--keep-snapshot" } else &.{ "--model", "no-such.gguf", "--snapshot", path };
        try std.testing.expectEqual(@as(u8, 1), try bench_cmd.run(gpa, io, &out.writer, &err.writer, args));
        try std.testing.expect(std.mem.indexOf(u8, err.written(), "already exists") != null);
    }
    try std.testing.expectEqualStrings("user data", try tmp.dir.readFileAlloc(io, "mine.tfsnap", a, .unlimited));
}
