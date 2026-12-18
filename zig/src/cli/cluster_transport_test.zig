//! Tests for cluster wizard deadlines, DNS resolution, persist-before-ack, resets, auto-port, and proofs.
const std = @import("std");
const cli = @import("cli.zig");
const cluster_cmd = @import("cluster_cmd.zig");
const cluster_state_store = @import("cluster_state_store.zig");
const cluster_wizard = @import("cluster_wizard.zig");
const transport = @import("cluster_wizard_transport.zig");

const ServeOnceCtx = struct {
    a: std.mem.Allocator,
    io: std.Io,
    srv: *std.Io.net.Server,
    state: *cluster_wizard.ClusterState,
    path: ?[]const u8,
    stop: std.atomic.Value(bool) = .init(false),
    ok: bool = false,
    fn run(self: *@This()) void {
        self.ok = transport.serveOneBounded(self.a, self.io, self.srv, self.state, self.path, 2000, 2000, null, &self.stop) catch false;
    }
};

const ServeOnceGuard = struct {
    ctx: *ServeOnceCtx,
    thr: std.Thread,
    joined: bool = false,
    fn spawn(ctx: *ServeOnceCtx) !ServeOnceGuard {
        return .{ .ctx = ctx, .thr = try std.Thread.spawn(.{}, ServeOnceCtx.run, .{ctx}) };
    }
    fn join(self: *@This()) void {
        if (self.joined) return;
        self.thr.join();
        self.joined = true;
    }
    fn stopAndJoin(self: *@This()) void {
        if (self.joined) return;
        self.ctx.stop.store(true, .release);
        self.join();
    }
};

fn sliceRemMs(io: std.Io, until_ns: i96, stop: *const std.atomic.Value(bool)) ?u32 {
    if (stop.load(.acquire)) return null;
    const rem_ns = until_ns - std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
    if (rem_ns <= 0) return null;
    return @intCast(@min(@divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms), 50));
}

fn proxyConnectBounded(io: std.Io, addr: std.Io.net.IpAddress, until_ns: i96, stop: *const std.atomic.Value(bool)) ?std.Io.net.Stream {
    const Outcome = union(enum) { connected: std.Io.net.IpAddress.ConnectError!std.Io.net.Stream, timed_out: std.Io.Cancelable!void };
    const H = struct {
        fn dial(a: std.Io.net.IpAddress, i: std.Io) std.Io.net.IpAddress.ConnectError!std.Io.net.Stream {
            return a.connect(i, .{ .mode = .stream });
        }
        fn wait(i: std.Io, d_ms: u32) std.Io.Cancelable!void {
            return i.sleep(std.Io.Duration.fromMilliseconds(@intCast(d_ms)), .awake);
        }
    };
    while (sliceRemMs(io, until_ns, stop)) |ms| {
        var buf: [2]Outcome = undefined;
        var sel = std.Io.Select(Outcome).init(io, &buf);
        defer while (sel.cancel()) |rem| {
            if (rem == .connected) if (rem.connected) |s| s.close(io) else |_| {};
        };
        sel.concurrent(.connected, H.dial, .{ addr, io }) catch return null;
        sel.concurrent(.timed_out, H.wait, .{ io, ms }) catch return null;
        switch (sel.await() catch return null) {
            .connected => |res| return res catch null,
            .timed_out => continue,
        }
    }
    return null;
}

fn proxyReadExact(s: std.Io.net.Stream, io: std.Io, dst: []u8, until_ns: i96, stop: *const std.atomic.Value(bool)) bool {
    var off: usize = 0;
    while (off < dst.len) {
        const ms = sliceRemMs(io, until_ns, stop) orelse return false;
        const n = transport.readOnceSelect(s, io, dst[off..], ms) catch |e| if (e == error.Timeout) continue else return false;
        if (n == 0) return false;
        off += n;
    }
    return true;
}

fn proxyWriteAll(s: std.Io.net.Stream, io: std.Io, src: []const u8, until_ns: i96, stop: *const std.atomic.Value(bool)) bool {
    var off: usize = 0;
    while (off < src.len) {
        const ms = sliceRemMs(io, until_ns, stop) orelse return false;
        const n = transport.writeOnceSelect(s, io, src[off..], ms) catch |e| if (e == error.Timeout) continue else return false;
        if (n == 0) return false;
        off += n;
    }
    return true;
}

fn initCoordinatorOnPort(a: std.mem.Allocator, io: std.Io, state: *cluster_wizard.ClusterState, host: []const u8, port: u16, name: []const u8) ![]const u8 {
    var port_buf: [8]u8 = undefined;
    const port_str = try std.fmt.bufPrint(&port_buf, "{d}", .{port});
    var ctx: cluster_wizard.RunContext = .{ .state = state };
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc = try cluster_cmd.runWithContext(a, io, &out.writer, &err_w.writer, &.{ "init", "--name", name, "--host", host, "--port", port_str, "--transport", "tcp", "--json" }, &ctx);
    try std.testing.expectEqual(@as(u8, 0), rc);
    const doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    return doc.value.object.get("join_uri").?.string;
}

test "R1: stalled client times out without wedging coordinator, and stalled server times out worker" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const coord_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/r1-coord.bin", .{tmp.sub_path});
    const worker_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/r1-worker.bin", .{tmp.sub_path});

    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();

    var coord_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer coord_arena.deinit();
    const coord_a = coord_arena.allocator();
    var coord_state: cluster_wizard.ClusterState = .{};
    defer coord_state.deinit(coord_a);
    const join_uri = try initCoordinatorOnPort(coord_a, io, &coord_state, "127.0.0.1", port, "r1-ring");
    try cluster_state_store.save(coord_a, io, coord_path, &coord_state);

    const CoordThread = struct {
        a: std.mem.Allocator,
        io: std.Io,
        srv: *std.Io.net.Server,
        state: *cluster_wizard.ClusterState,
        path: []const u8,
        stop: std.atomic.Value(bool) = .init(false),
        accepted: usize = 0,
        failed: bool = false,
        fn run(self: *@This()) void {
            self.accepted = transport.acceptLoopBounded(self.a, self.io, self.srv, self.state, self.path, 1, 2, 2000, 150, null, &self.stop) catch {
                self.failed = true;
                return;
            };
        }
    };
    var ct: CoordThread = .{ .a = coord_a, .io = io, .srv = &srv, .state = &coord_state, .path = coord_path };
    const thr = try std.Thread.spawn(.{}, CoordThread.run, .{&ct});
    var thr_joined = false;
    defer if (!thr_joined) {
        ct.stop.store(true, .release);
        thr.join();
    };

    // Stalled peer sends 3 incomplete bytes and stays open; coordinator must time out and accept next peer.
    const stalled_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    const stalled = try stalled_addr.connect(io, .{ .mode = .stream });
    defer stalled.close(io);
    var sw_buf: [16]u8 = undefined;
    var sw = std.Io.net.Stream.Writer.init(stalled, io, &sw_buf);
    try sw.interface.writeAll("TFJ");
    try sw.interface.flush();

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const join_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", worker_path, "--json" });
    thr.join();
    thr_joined = true;

    try std.testing.expect(!ct.failed);
    try std.testing.expectEqual(@as(usize, 1), ct.accepted);
    try std.testing.expectEqual(@as(u8, 0), join_rc);

    // Worker connecting to a silent/stalled server must time out cleanly with PeerUnavailable.
    var silent_srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer silent_srv.deinit(io);
    const silent_port = silent_srv.socket.address.getPort();
    const SilentServer = struct {
        io: std.Io,
        srv: *std.Io.net.Server,
        done: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            const s = transport.acceptBounded(self.srv, self.io, 2000, &self.done) orelse return;
            defer s.close(self.io);
            var spins: usize = 0;
            while (!self.done.load(.acquire) and spins < 200) : (spins += 1) {
                self.io.sleep(std.Io.Duration.fromMilliseconds(20), .awake) catch break;
            }
        }
    };
    var ss: SilentServer = .{ .io = io, .srv = &silent_srv };
    const sthr = try std.Thread.spawn(.{}, SilentServer.run, .{&ss});
    defer {
        ss.done.store(true, .release);
        sthr.join();
    }

    var tcp_ex: transport.TcpPeerExchange = .{ .io = io, .host = "127.0.0.1", .port = silent_port, .timeout_ms = 150 };
    defer tcp_ex.deinit();
    const ex = tcp_ex.exchange();
    const nonce: cluster_wizard.Nonce = @splat(0x42);
    const res = ex.begin(ex.ctx, .{
        .cluster_id = @splat(0x11),
        .requested_transport = .tcp,
        .joiner_nonce = nonce,
        .joiner_name = "worker",
        .joiner_endpoint = "127.0.0.1:7421",
    });
    try std.testing.expectError(error.PeerUnavailable, res);
}

test "R2: resolveHost uses HostName DNS lookup and live localhost hostname join succeeds" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    try std.testing.expect((try transport.resolveHost(io, "127.0.0.1", 7420)) != null);
    try std.testing.expect((try transport.resolveHost(io, "::1", 7420)) != null);
    const resolved_local = try transport.resolveHost(io, "localhost", 7420);
    try std.testing.expect(resolved_local != null);
    try std.testing.expectEqual(@as(u16, 7420), resolved_local.?.getPort());
    try std.testing.expect((try transport.resolveHost(io, "bad..host", 7420)) == null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const coord_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/r2-coord.bin", .{tmp.sub_path});
    const worker_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/r2-worker.bin", .{tmp.sub_path});

    const bind_addr = (try transport.resolveHost(io, "localhost", 0)).?;
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();

    var coord_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer coord_arena.deinit();
    const coord_a = coord_arena.allocator();
    var coord_state: cluster_wizard.ClusterState = .{};
    defer coord_state.deinit(coord_a);
    const join_uri = try initCoordinatorOnPort(coord_a, io, &coord_state, "localhost", port, "dns-ring");
    try cluster_state_store.save(coord_a, io, coord_path, &coord_state);

    var t: ServeOnceCtx = .{ .a = coord_a, .io = io, .srv = &srv, .state = &coord_state, .path = coord_path };
    var tg = try ServeOnceGuard.spawn(&t);
    defer tg.stopAndJoin();

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", worker_path, "--json" });
    tg.join();

    try std.testing.expect(t.ok);
    try std.testing.expectEqual(@as(u8, 0), rc);
    const doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expect(doc.value.object.get("session_established").?.bool);
}

test "R3: coordinator save failure sends no false ack, worker save failure emits no stdout, and 64-peer cap holds" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "dir-blocker");
    const dir_blocker = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/dir-blocker", .{tmp.sub_path});
    const worker_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/r3-worker.bin", .{tmp.sub_path});

    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();

    var coord_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer coord_arena.deinit();
    const coord_a = coord_arena.allocator();
    var coord_state: cluster_wizard.ClusterState = .{};
    defer coord_state.deinit(coord_a);
    const join_uri = try initCoordinatorOnPort(coord_a, io, &coord_state, "127.0.0.1", port, "r3-ring");

    // Case 1: coordinator state_path is a directory -> save fails -> rolls back and sends non-OK to worker.
    var s1: ServeOnceCtx = .{ .a = coord_a, .io = io, .srv = &srv, .state = &coord_state, .path = dir_blocker, .ok = true };
    var g1 = try ServeOnceGuard.spawn(&s1);
    defer g1.stopAndJoin();
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc1 = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", worker_path, "--json" });
    g1.join();
    try std.testing.expect(!s1.ok);
    try std.testing.expectEqual(@as(u8, 1), rc1);
    try std.testing.expectEqual(@as(usize, 0), out.written().len);
    try std.testing.expectEqual(@as(usize, 0), coord_state.peers.items.len);
    try std.testing.expect(!coord_state.hasSessionKey());
    var check_st: cluster_wizard.ClusterState = .{};
    defer check_st.deinit(a);
    try std.testing.expect(!(try cluster_state_store.load(a, io, worker_path, &check_st)));

    // Case 2: worker local save fails (temp name exceeds NAME_MAX) -> exit 1 with zero stdout.
    const valid_coord_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/r3-valid-coord.bin", .{tmp.sub_path});
    const long_name: [245]u8 = @splat('w');
    const bad_worker_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/{s}.bin", .{ tmp.sub_path, long_name });
    var s2: ServeOnceCtx = .{ .a = coord_a, .io = io, .srv = &srv, .state = &coord_state, .path = valid_coord_path, .ok = true };
    var g2 = try ServeOnceGuard.spawn(&s2);
    defer g2.stopAndJoin();
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const rc2 = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", bad_worker_path, "--json" });
    g2.join();
    try std.testing.expectEqual(@as(u8, 1), rc2);
    try std.testing.expectEqual(@as(usize, 0), out.written().len);
    try std.testing.expect(std.mem.indexOf(u8, err_w.written(), "failed to save cluster state") != null);

    // Case 3: pre-fill coordinator to max_peers (64); 65th join is rejected cleanly before ack.
    while (coord_state.peers.items.len < cluster_state_store.max_peers) {
        try coord_state.addPeer(coord_a, "peer", "127.0.0.1:7421", .tcp, true, 1);
    }
    var s3: ServeOnceCtx = .{ .a = coord_a, .io = io, .srv = &srv, .state = &coord_state, .path = valid_coord_path, .ok = true };
    var g3 = try ServeOnceGuard.spawn(&s3);
    defer g3.stopAndJoin();
    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const rc3 = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", worker_path, "--json" });
    g3.join();
    try std.testing.expect(!s3.ok);
    try std.testing.expectEqual(@as(u8, 1), rc3);
    try std.testing.expectEqual(cluster_state_store.max_peers, coord_state.peers.items.len);
}

test "R4: re-initializing or joining a new cluster clears stale peers from the prior state file" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const shared_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/shared.bin", .{tmp.sub_path});
    const other_coord_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/other-coord.bin", .{tmp.sub_path});

    var seed: cluster_wizard.ClusterState = .{};
    defer seed.deinit(a);
    _ = try initCoordinatorOnPort(a, io, &seed, "127.0.0.1", 7420, "old-cluster");
    try seed.addPeer(a, "stale-worker", "127.0.0.1:7429", .tcp, true, 100);
    try cluster_state_store.save(a, io, shared_path, &seed);

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const reinit_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "init", "--name", "fresh-cluster", "--host", "127.0.0.1", "--port", "7422", "--state-file", shared_path, "--json" });
    try std.testing.expectEqual(@as(u8, 0), reinit_rc);

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "status", "--state-file", shared_path, "--json" }));
    const st1 = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expectEqualStrings("fresh-cluster", st1.value.object.get("cluster_name").?.string);
    try std.testing.expectEqual(@as(usize, 0), st1.value.object.get("peers").?.array.items.len);

    // Re-seed stale peer on shared_path, then reuse it as worker state joining a different coordinator.
    try cluster_state_store.save(a, io, shared_path, &seed);
    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();

    var coord_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer coord_arena.deinit();
    const coord_a = coord_arena.allocator();
    var coord_state: cluster_wizard.ClusterState = .{};
    defer coord_state.deinit(coord_a);
    const join_uri = try initCoordinatorOnPort(coord_a, io, &coord_state, "127.0.0.1", port, "new-cluster");
    try cluster_state_store.save(coord_a, io, other_coord_path, &coord_state);

    var t: ServeOnceCtx = .{ .a = coord_a, .io = io, .srv = &srv, .state = &coord_state, .path = other_coord_path };
    var tg = try ServeOnceGuard.spawn(&t);
    defer tg.stopAndJoin();

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    const join_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", shared_path, "--json" });
    tg.join();
    try std.testing.expectEqual(@as(u8, 0), join_rc);
    try std.testing.expect(t.ok);

    out.clearRetainingCapacity();
    err_w.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "status", "--state-file", shared_path, "--json" }));
    const st2 = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expectEqualStrings("worker", st2.value.object.get("role").?.string);
    try std.testing.expectEqualStrings("new-cluster", st2.value.object.get("cluster_name").?.string);
    try std.testing.expectEqual(@as(usize, 0), st2.value.object.get("peers").?.array.items.len);
}

test "R5: production cluster_cmd.run --port 0 --listen rewrites bound port safely across scope" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const coord_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/r5-coord.bin", .{tmp.sub_path});
    const worker_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/r5-worker.bin", .{tmp.sub_path});

    const SignalWriter = struct {
        buf: [4096]u8 = undefined,
        len: usize = 0,
        ready: std.atomic.Value(bool) = .init(false),
        io_buf: [256]u8 = undefined,
        writer: std.Io.Writer = undefined,

        fn init(self: *@This()) void {
            self.writer = .{
                .vtable = &.{ .drain = drain, .flush = flush },
                .buffer = &self.io_buf,
            };
        }

        fn append(self: *@This(), bytes: []const u8) void {
            const n = @min(bytes.len, self.buf.len - self.len);
            @memcpy(self.buf[self.len .. self.len + n], bytes[0..n]);
            self.len += n;
        }
        fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
            const self: *@This() = @alignCast(@fieldParentPtr("writer", w));
            self.append(w.buffered());
            w.end = 0;
            var total: usize = 0;
            for (data[0 .. data.len - 1]) |chunk| {
                self.append(chunk);
                total += chunk.len;
            }
            for (0..splat) |_| {
                self.append(data[data.len - 1]);
                total += data[data.len - 1].len;
            }
            return total;
        }

        fn flush(w: *std.Io.Writer) std.Io.Writer.Error!void {
            const self: *@This() = @alignCast(@fieldParentPtr("writer", w));
            if (w.end > 0) _ = try drain(w, &.{""}, 1);
            if (self.len > 0) self.ready.store(true, .release);
        }
    };

    const CoordProd = struct {
        io: std.Io,
        coord_path: []const u8,
        sig: *SignalWriter,
        rc: u8 = 255,

        fn run(self: *@This()) void {
            var thr_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer thr_arena.deinit();
            const ta = thr_arena.allocator();
            var tenv: std.process.Environ.Map = .init(ta);
            var err_w: std.Io.Writer.Allocating = .init(ta);
            self.rc = cli.dispatch(ta, ta, self.io, &self.sig.writer, &err_w.writer, &tenv, &.{ "cluster", "init", "--name", "auto-port", "--host", "127.0.0.1", "--port", "0", "--listen", "--accept-count", "1", "--state-file", self.coord_path, "--json" }) catch 254;
            self.sig.ready.store(true, .release);
        }
    };

    var sig: SignalWriter = .{};
    sig.init();
    var cp: CoordProd = .{ .io = io, .coord_path = coord_path, .sig = &sig };
    var fut = try io.concurrent(CoordProd.run, .{&cp});
    defer fut.cancel(io);

    var ready_spins: usize = 0;
    while (!sig.ready.load(.acquire) and ready_spins < 400) : (ready_spins += 1) {
        io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch break;
    }
    // Read sig.buf only after acquire-observing sig.ready; otherwise defer cancels and drains the listener.
    try std.testing.expect(sig.ready.load(.acquire));
    const init_doc = try std.json.parseFromSlice(std.json.Value, a, sig.buf[0..sig.len], .{});
    const ep = init_doc.value.object.get("endpoint").?.string;
    const join_uri = init_doc.value.object.get("join_uri").?.string;
    try std.testing.expect(!std.mem.endsWith(u8, ep, ":0"));

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const join_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", worker_path, "--json" });
    if (join_rc == 0) fut.await(io) else fut.cancel(io);

    try std.testing.expectEqual(@as(u8, 0), cp.rc);
    try std.testing.expectEqual(@as(u8, 0), join_rc);
    var c_st: cluster_wizard.ClusterState = .{};
    defer c_st.deinit(a);
    var w_st: cluster_wizard.ClusterState = .{};
    defer w_st.deinit(a);
    try std.testing.expect(try cluster_state_store.load(a, io, coord_path, &c_st));
    try std.testing.expect(try cluster_state_store.load(a, io, worker_path, &w_st));
    try std.testing.expectEqual(@as(usize, 1), c_st.peers.items.len);
    try std.testing.expectEqualStrings(&c_st.sessionFingerprintHex().?, &w_st.sessionFingerprintHex().?);
}

test "R6: handshake proof binds peer name and endpoint and rejects tampered wire metadata" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    const secret: cluster_wizard.Secret = @splat(0x5A);
    const cid: cluster_wizard.ClusterId = @splat(0x33);
    const n1: cluster_wizard.Nonce = @splat(0x12);
    const n2: cluster_wizard.Nonce = @splat(0x34);
    const proof = cluster_wizard.handshakeProof(&secret, .joiner, cid, .tcp, &n1, &n2, "worker", "127.0.0.1:7421");
    try std.testing.expect(cluster_wizard.verifyHandshakeProof(&secret, .joiner, cid, .tcp, &n1, &n2, "worker", "127.0.0.1:7421", &proof));
    try std.testing.expect(!cluster_wizard.verifyHandshakeProof(&secret, .joiner, cid, .tcp, &n1, &n2, "spoofd", "127.0.0.1:7421", &proof));
    try std.testing.expect(!cluster_wizard.verifyHandshakeProof(&secret, .joiner, cid, .tcp, &n1, &n2, "worker", "127.0.0.1:9999", &proof));
    try std.testing.expect(!cluster_wizard.verifyHandshakeProof(&secret, .joiner, cid, .tcp, &n1, &n2, "worke", "r127.0.0.1:7421", &proof));

    // Live TCP tampering proxy mutates joiner_name on the wire before forwarding to coordinator.
    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var real_srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer real_srv.deinit(io);
    const real_port = real_srv.socket.address.getPort();

    var proxy_srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer proxy_srv.deinit(io);
    const proxy_port = proxy_srv.socket.address.getPort();

    var coord_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer coord_arena.deinit();
    const coord_a = coord_arena.allocator();
    var coord_state: cluster_wizard.ClusterState = .{};
    defer coord_state.deinit(coord_a);
    const join_uri = try initCoordinatorOnPort(coord_a, io, &coord_state, "127.0.0.1", proxy_port, "mitm-ring");

    const TamperProxy = struct {
        io: std.Io,
        proxy_srv: *std.Io.net.Server,
        real_port: u16,
        stop: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            const until_ns = std.Io.Clock.Timestamp.now(self.io, .awake).addDuration(.{ .raw = std.Io.Duration.fromMilliseconds(2000), .clock = .awake }).raw.nanoseconds;
            const client = transport.acceptBounded(self.proxy_srv, self.io, 2000, &self.stop) orelse return;
            defer client.close(self.io);
            const target: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.real_port) };
            const upstream = proxyConnectBounded(self.io, target, until_ns, &self.stop) orelse return;
            defer upstream.close(self.io);

            // Read fixed header + joiner_name ("worker", len 6) + endpoint, tamper name -> "spoofd".
            var prefix: [5 + 8 + 1 + 32 + 2]u8 = undefined;
            if (!proxyReadExact(client, self.io, &prefix, until_ns, &self.stop)) return;
            const nlen = std.mem.readInt(u16, prefix[46..48], .little);
            var name_b: [64]u8 = undefined;
            if (nlen > name_b.len or !proxyReadExact(client, self.io, name_b[0..nlen], until_ns, &self.stop)) return;
            if (nlen == 6) @memcpy(name_b[0..6], "spoofd");
            var elen_b: [2]u8 = undefined;
            if (!proxyReadExact(client, self.io, &elen_b, until_ns, &self.stop)) return;
            const elen = std.mem.readInt(u16, &elen_b, .little);
            var ep_b: [300]u8 = undefined;
            if (elen > ep_b.len or !proxyReadExact(client, self.io, ep_b[0..elen], until_ns, &self.stop)) return;

            if (!proxyWriteAll(upstream, self.io, &prefix, until_ns, &self.stop)) return;
            if (!proxyWriteAll(upstream, self.io, name_b[0..nlen], until_ns, &self.stop)) return;
            if (!proxyWriteAll(upstream, self.io, &elen_b, until_ns, &self.stop)) return;
            if (!proxyWriteAll(upstream, self.io, ep_b[0..elen], until_ns, &self.stop)) return;

            var challenge: [65]u8 = undefined;
            if (!proxyReadExact(upstream, self.io, &challenge, until_ns, &self.stop)) return;
            _ = proxyWriteAll(client, self.io, &challenge, until_ns, &self.stop);
        }
    };

    var ct: ServeOnceCtx = .{ .a = coord_a, .io = io, .srv = &real_srv, .state = &coord_state, .path = null, .ok = true };
    var tp: TamperProxy = .{ .io = io, .proxy_srv = &proxy_srv, .real_port = real_port };
    var cg = try ServeOnceGuard.spawn(&ct);
    defer cg.stopAndJoin();
    var fut_proxy = try io.concurrent(TamperProxy.run, .{&tp});
    defer {
        tp.stop.store(true, .release);
        fut_proxy.cancel(io);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const wpath = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/mitm-worker.bin", .{tmp.sub_path});
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", wpath, "--json" });
    tp.stop.store(true, .release);
    fut_proxy.cancel(io);
    cg.join();

    try std.testing.expectEqual(@as(u8, 1), rc);
    try std.testing.expect(!ct.ok);
    try std.testing.expectEqual(@as(usize, 0), coord_state.peers.items.len);
}
