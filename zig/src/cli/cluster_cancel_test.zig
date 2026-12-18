//! Regression tests for listener cancellation propagation across challenge, cleanup, and DNS paths.
const std = @import("std");
const cli = @import("cli.zig");
const cluster_cmd = @import("cluster_cmd.zig");
const cluster_wizard = @import("cluster_wizard.zig");
const transport = @import("cluster_wizard_transport.zig");

test "challenge-generation cancellation unwinds production acceptLoop and finishes future" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();

    var coord_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer coord_arena.deinit();
    const coord_a = coord_arena.allocator();
    var coord_state: cluster_wizard.ClusterState = .{};
    defer coord_state.deinit(coord_a);
    var coord_ctx: cluster_wizard.RunContext = .{ .state = &coord_state };
    var init_out: std.Io.Writer.Allocating = .init(a);
    var init_err: std.Io.Writer.Allocating = .init(a);
    var port_buf: [8]u8 = undefined;
    const port_str = try std.fmt.bufPrint(&port_buf, "{d}", .{port});
    const init_rc = try cluster_cmd.runWithContext(coord_a, io, &init_out.writer, &init_err.writer, &.{ "init", "--name", "cancel-ring", "--host", "127.0.0.1", "--port", port_str, "--transport", "tcp", "--json" }, &coord_ctx);
    try std.testing.expectEqual(@as(u8, 0), init_rc);

    const Hook = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        fn cancelRandom(_: ?*anyopaque, _: []u8) std.Io.RandomSecureError!void {
            _ = calls.fetchAdd(1, .acq_rel);
            return error.Canceled;
        }
    };
    Hook.calls.store(0, .release);
    var cancel_vtable = io.vtable.*;
    cancel_vtable.randomSecure = Hook.cancelRandom;
    const cancel_io: std.Io = .{ .userdata = io.userdata, .vtable = &cancel_vtable };

    const CoordCancel = struct {
        a: std.mem.Allocator,
        io: std.Io,
        srv: *std.Io.net.Server,
        state: *cluster_wizard.ClusterState,
        fn run(self: *@This()) anyerror!usize {
            return transport.acceptLoop(self.a, self.io, self.srv, self.state, null, 1, 2000, null);
        }
    };
    const cid = coord_state.cluster_id;
    var cc: CoordCancel = .{ .a = coord_a, .io = cancel_io, .srv = &srv, .state = &coord_state };
    var fut = try io.concurrent(CoordCancel.run, .{&cc});
    defer _ = fut.cancel(io) catch {};

    var tcp_ex: transport.TcpPeerExchange = .{ .io = io, .host = "127.0.0.1", .port = port, .timeout_ms = 2000 };
    defer tcp_ex.deinit();
    const ex = tcp_ex.exchange();
    const begin_res = ex.begin(ex.ctx, .{
        .cluster_id = cid,
        .requested_transport = .tcp,
        .joiner_nonce = @splat(0x2A),
        .joiner_name = "worker",
        .joiner_endpoint = "127.0.0.1:7421",
    });

    const loop_res = if (Hook.calls.load(.acquire) > 0) fut.await(io) else fut.cancel(io);
    try std.testing.expectError(error.Canceled, loop_res);
    try std.testing.expectEqual(@as(u32, 1), Hook.calls.load(.acquire));
    try std.testing.expectError(error.PeerUnavailable, begin_res);
    try std.testing.expectEqual(@as(usize, 0), coord_state.peers.items.len);
}

test "save failure with cleanup cancellation deletes temp file, rolls back, and unwinds acceptLoop" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "dir-blocker");
    const dir_blocker = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/dir-blocker", .{tmp.sub_path});
    const worker_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/c1-worker.bin", .{tmp.sub_path});

    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var srv = try bind_addr.listen(io, .{ .reuse_address = true });
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();

    var coord_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer coord_arena.deinit();
    const coord_a = coord_arena.allocator();
    var coord_state: cluster_wizard.ClusterState = .{};
    defer coord_state.deinit(coord_a);
    var coord_ctx: cluster_wizard.RunContext = .{ .state = &coord_state };
    var init_out: std.Io.Writer.Allocating = .init(a);
    var init_err: std.Io.Writer.Allocating = .init(a);
    var port_buf: [8]u8 = undefined;
    const port_str = try std.fmt.bufPrint(&port_buf, "{d}", .{port});
    const init_rc = try cluster_cmd.runWithContext(coord_a, io, &init_out.writer, &init_err.writer, &.{ "init", "--name", "c1-ring", "--host", "127.0.0.1", "--port", port_str, "--transport", "tcp", "--json" }, &coord_ctx);
    try std.testing.expectEqual(@as(u8, 0), init_rc);
    const init_doc = try std.json.parseFromSlice(std.json.Value, a, init_out.written(), .{});
    const join_uri = init_doc.value.object.get("join_uri").?.string;

    const Hook = struct {
        var orig: *const std.Io.VTable = undefined;
        var protected: std.atomic.Value(bool) = .init(false);
        var pending: std.atomic.Value(bool) = .init(false);
        var rename_failed: std.atomic.Value(bool) = .init(false);
        var delete_ok: std.atomic.Value(u32) = .init(0);
        var tmp_buf: [256]u8 = undefined;
        var tmp_len: std.atomic.Value(usize) = .init(0);

        fn swapCp(ud: ?*anyopaque, new: std.Io.CancelProtection) std.Io.CancelProtection {
            protected.store(new == .blocked, .release);
            return orig.swapCancelProtection(ud, new);
        }
        fn dirRename(ud: ?*anyopaque, od: std.Io.Dir, op: []const u8, nd: std.Io.Dir, np: []const u8) std.Io.Dir.RenameError!void {
            orig.dirRename(ud, od, op, nd, np) catch |e| {
                const n = @min(op.len, tmp_buf.len);
                @memcpy(tmp_buf[0..n], op[0..n]);
                tmp_len.store(n, .release);
                pending.store(true, .release);
                rename_failed.store(true, .release);
                return e;
            };
        }
        fn dirDelete(ud: ?*anyopaque, d: std.Io.Dir, p: []const u8) std.Io.Dir.DeleteFileError!void {
            if (!protected.load(.acquire) and pending.swap(false, .acq_rel)) return error.Canceled;
            try orig.dirDeleteFile(ud, d, p);
            _ = delete_ok.fetchAdd(1, .acq_rel);
        }
        fn checkC(ud: ?*anyopaque) std.Io.Cancelable!void {
            if (!protected.load(.acquire) and pending.swap(false, .acq_rel)) return error.Canceled;
            return orig.checkCancel(ud);
        }
    };
    Hook.orig = io.vtable;
    Hook.protected.store(false, .release);
    Hook.pending.store(false, .release);
    Hook.rename_failed.store(false, .release);
    Hook.delete_ok.store(0, .release);
    Hook.tmp_len.store(0, .release);
    var vtab = io.vtable.*;
    vtab.swapCancelProtection = Hook.swapCp;
    vtab.dirRename = Hook.dirRename;
    vtab.dirDeleteFile = Hook.dirDelete;
    vtab.checkCancel = Hook.checkC;
    const cancel_io: std.Io = .{ .userdata = io.userdata, .vtable = &vtab };

    const CoordC1 = struct {
        a: std.mem.Allocator,
        io: std.Io,
        srv: *std.Io.net.Server,
        state: *cluster_wizard.ClusterState,
        path: []const u8,
        fn run(self: *@This()) anyerror!usize {
            return transport.acceptLoop(self.a, self.io, self.srv, self.state, self.path, 1, 2000, null);
        }
    };
    var cc: CoordC1 = .{ .a = coord_a, .io = cancel_io, .srv = &srv, .state = &coord_state, .path = dir_blocker };
    var fut = try io.concurrent(CoordC1.run, .{&cc});
    defer _ = fut.cancel(io) catch {};

    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const join_rc = try cli.dispatch(a, a, io, &out.writer, &err_w.writer, &env, &.{ "cluster", "join", join_uri, "--state-file", worker_path, "--json" });
    const loop_res = if (Hook.rename_failed.load(.acquire)) fut.await(io) else fut.cancel(io);

    try std.testing.expectError(error.Canceled, loop_res);
    try std.testing.expectEqual(@as(u32, 1), Hook.delete_ok.load(.acquire));
    try std.testing.expectEqual(@as(u8, 1), join_rc);
    try std.testing.expectEqual(@as(usize, 0), coord_state.peers.items.len);
    try std.testing.expect(!coord_state.hasSessionKey());
    const tlen = Hook.tmp_len.load(.acquire);
    try std.testing.expect(tlen > 0);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, Hook.tmp_buf[0..tlen], .{}));
}

test "resolveCandidatesWith and resolveHost return error.Canceled on cancellation/completion race" {
    const io = std.testing.io;
    const RaceState = struct {
        allocator: std.mem.Allocator,
        finished: std.atomic.Value(u32) = .init(0),
        refs: std.atomic.Value(u32) = .init(2),
        fn release(self: *@This()) void {
            if (self.refs.fetchSub(1, .acq_rel) == 1) self.allocator.destroy(self);
        }
        fn resolve(ctx: ?*anyopaque, w_io: std.Io, _: []const u8, port: u16, out: *[16]std.Io.net.IpAddress) usize {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            defer self.release();
            w_io.sleep(std.Io.Duration.fromMilliseconds(25), .awake) catch {};
            out[0] = .{ .ip4 = .loopback(port) };
            self.finished.store(1, .release);
            w_io.futexWake(u32, &self.finished.raw, 1);
            return 1;
        }
    };
    const Hook = struct {
        var orig: *const std.Io.VTable = undefined;
        var checks: std.atomic.Value(u32) = .init(0);
        fn fwait(ud: ?*anyopaque, ptr: *const u32, expected: u32, _: std.Io.Timeout) std.Io.Cancelable!void {
            var spins: usize = 0;
            while (@atomicLoad(u32, ptr, .acquire) == expected and spins < 400) : (spins += 1) {
                try orig.futexWait(ud, ptr, expected, .{ .duration = .{ .raw = std.Io.Duration.fromMilliseconds(10), .clock = .awake } });
            }
            return error.Canceled;
        }
        fn checkC(ud: ?*anyopaque) std.Io.Cancelable!void {
            if (checks.fetchAdd(1, .acq_rel) >= 1) return error.Canceled;
            return orig.checkCancel(ud);
        }
        fn alwaysCancel(_: ?*anyopaque) std.Io.Cancelable!void {
            return error.Canceled;
        }
    };
    Hook.orig = io.vtable;
    Hook.checks.store(0, .release);
    var vtab = io.vtable.*;
    vtab.futexWait = Hook.fwait;
    vtab.checkCancel = Hook.checkC;
    const cancel_io: std.Io = .{ .userdata = io.userdata, .vtable = &vtab };

    const st = try std.heap.page_allocator.create(RaceState);
    st.* = .{ .allocator = std.heap.page_allocator };
    defer st.release();
    var worker_started = false;
    defer if (!worker_started) st.release();
    var addrs: [16]std.Io.net.IpAddress = undefined;

    const race_res = transport.resolveCandidatesWith(cancel_io, "race.example.invalid", 7420, 2000, &addrs, RaceState.resolve, st, &worker_started);
    if (worker_started) {
        const wait_until = std.Io.Clock.Timestamp.now(io, .awake).addDuration(.{ .raw = std.Io.Duration.fromMilliseconds(2000), .clock = .awake });
        while (st.finished.load(.acquire) == 0) {
            if (wait_until.raw.nanoseconds <= std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds) break;
            io.futexWaitTimeout(u32, &st.finished.raw, 0, .{ .deadline = wait_until }) catch break;
        }
    }
    try std.testing.expectError(error.Canceled, race_res);
    try std.testing.expect(worker_started);
    try std.testing.expectEqual(@as(u32, 1), st.finished.load(.acquire));

    // Pre-canceled entry releases both reserved references without starting a worker (leak-checked).
    var pre_vtab = io.vtable.*;
    pre_vtab.checkCancel = Hook.alwaysCancel;
    const pre_io: std.Io = .{ .userdata = io.userdata, .vtable = &pre_vtab };
    const pre_st = try std.testing.allocator.create(RaceState);
    pre_st.* = .{ .allocator = std.testing.allocator };
    defer pre_st.release();
    var pre_started = false;
    defer if (!pre_started) pre_st.release();
    try std.testing.expectError(error.Canceled, transport.resolveCandidatesWith(pre_io, "race.example.invalid", 7420, 2000, &addrs, RaceState.resolve, pre_st, &pre_started));
    try std.testing.expect(!pre_started);

    Hook.checks.store(0, .release);
    try std.testing.expectError(error.Canceled, transport.resolveHost(cancel_io, "localhost", 7420));
}
