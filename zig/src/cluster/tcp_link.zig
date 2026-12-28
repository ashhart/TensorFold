//! Authenticated TCP cluster control plane: rank specs, plan digest, and Transport over rank-secret streams.
const std = @import("std");
const platform = @import("sys");
const auth = platform.rank_auth;
const config = @import("config.zig");
const mcdma_link = @import("mcdma_link.zig");
const tcp_frame = @import("tcp_frame.zig");
const pipelined_wire = @import("pipelined_wire.zig");
const tr = @import("transport.zig");

const Allocator = std.mem.Allocator;

pub const control_frame_kind: u16 = 1;
const max_inbox_messages: usize = 256;

pub const Role = enum { prefill, decode };

pub const Peer = struct {
    rank: u32,
    name: []const u8,
    host: []const u8,
    data_port: u16,
    kv_port: u16,
    role: Role,
};

pub const Spec = struct {
    names: []const []const u8,
    rank: u32,
    model_id: []const u8,
    role: Role,
    listen_host: []const u8,
    listen_port: u16,
    kv_port: u16,
    peers: []const Peer,
    max_message_bytes: usize = 64 << 10,
    connect_timeout_ms: u64 = 30_000,
    io_timeout_ms: u64 = 10_000,
    pipelined_offer: pipelined_wire.Offer = .{},

    pub fn hasNonLoopback(s: Spec) bool {
        if (!tcp_frame.isLoopbackHost(s.listen_host)) return true;
        for (s.peers) |p| if (!tcp_frame.isLoopbackHost(p.host)) return true;
        return false;
    }

    /// Negotiate ack-free pipelined TCP and 1..4 multi-wire KV striping against a peer offer.
    pub fn negotiateWire(s: Spec, remote: pipelined_wire.Offer) pipelined_wire.Error!pipelined_wire.Negotiated {
        return pipelined_wire.negotiate(s.pipelined_offer, remote);
    }
};

pub const Options = struct {
    max_message_bytes: usize = 64 << 10,
    connect_timeout_ms: u64 = 30_000,
    io_timeout_ms: u64 = 10_000,
    pipelined_offer: pipelined_wire.Offer = .{},
};

pub const SpecError = error{ NotARank, ListedTwice, TooManyRanks, UnknownNode, PortCollision } || Allocator.Error;

/// Derives `name`'s authenticated TCP cluster spec from `c` and `m`; refuses invalid ranks or colliding ports.
pub fn spec(a: Allocator, c: config.Config, m: config.Model, name: []const u8, opts: Options, why: *[]const u8) SpecError!Spec {
    const names = try mcdma_link.ranks(a, m);
    const n: u32 = @intCast(names.len);
    if (n > tr.max_links) {
        why.* = try std.fmt.allocPrint(a, "model {s} has {d} ranks; authenticated TCP membership takes at most {d}", .{ m.id, n, tr.max_links });
        return error.TooManyRanks;
    }
    for (names, 0..) |x, i| if (mcdma_link.rankOf(names[0..i], x) != null) {
        why.* = try std.fmt.allocPrint(a, "model {s}: {s} is listed twice; each node takes one rank", .{ m.id, x });
        return error.ListedTwice;
    };
    const rank = mcdma_link.rankOf(names, name) orelse {
        why.* = try std.fmt.allocPrint(a, "{s} is not one of model {s}'s {s}", .{ name, m.id, if (m.mode == .disaggregated) "prefill or decode nodes" else "nodes" });
        return error.NotARank;
    };
    const me_idx = c.find(name) orelse {
        why.* = try std.fmt.allocPrint(a, "no node \"{s}\" in the cluster file", .{name});
        return error.UnknownNode;
    };
    const me = c.nodes[me_idx];
    const my_data = me.data_port orelse config.default_tcp_data_port;
    const my_kv = me.kv_port orelse config.default_tcp_kv_port;
    if (my_data == my_kv) {
        why.* = try std.fmt.allocPrint(a, "{s}: data_port and kv_port must differ ({d})", .{ name, my_data });
        return error.PortCollision;
    }
    const peers = try a.alloc(Peer, n - 1);
    var k: usize = 0;
    for (names, 0..) |peer_name, p| {
        if (p == rank) continue;
        const idx = c.find(peer_name) orelse {
            why.* = try std.fmt.allocPrint(a, "no node \"{s}\" in the cluster file", .{peer_name});
            return error.UnknownNode;
        };
        const pn = c.nodes[idx];
        const p_data = pn.data_port orelse config.default_tcp_data_port;
        const p_kv = pn.kv_port orelse config.default_tcp_kv_port;
        if (p_data == p_kv) {
            why.* = try std.fmt.allocPrint(a, "{s}: data_port and kv_port must differ ({d})", .{ peer_name, p_data });
            return error.PortCollision;
        }
        peers[k] = .{
            .rank = @intCast(p),
            .name = peer_name,
            .host = pn.address,
            .data_port = p_data,
            .kv_port = p_kv,
            .role = roleOf(m, p),
        };
        k += 1;
    }
    return .{
        .names = names,
        .rank = rank,
        .model_id = m.id,
        .role = roleOf(m, rank),
        .listen_host = me.address,
        .listen_port = my_data,
        .kv_port = my_kv,
        .peers = peers,
        .max_message_bytes = opts.max_message_bytes,
        .connect_timeout_ms = opts.connect_timeout_ms,
        .io_timeout_ms = opts.io_timeout_ms,
        .pipelined_offer = opts.pipelined_offer,
    };
}

/// Validates every rank's TCP spec up front so a leader refuses broken topologies before launching remote nodes.
pub fn specAll(a: Allocator, c: config.Config, m: config.Model, why: *[]const u8) SpecError!void {
    for (try mcdma_link.ranks(a, m)) |name| _ = try spec(a, c, m, name, .{}, why);
}

fn roleOf(m: config.Model, rank: usize) Role {
    return if (rank < m.prefill.len) .prefill else .decode;
}

/// Resolves the rank secret from CLI flag, cluster file, or TF_RANK_SECRET_FILE; fails closed off loopback.
pub fn resolveSecret(a: Allocator, c: config.Config, cli_secret: ?[]const u8, any_remote: bool, why: *[]const u8) !auth.Secret {
    const env = platform.environment;
    const path = cli_secret orelse c.rank_secret orelse (env.path(auth.env_name, env.Process.get(.{}, auth.env_name)) catch {
        why.* = auth.explain(error.SecretUnreadable) orelse "TF_RANK_SECRET_FILE is unreadable";
        return error.SecretUnreadable;
    });
    if (path) |p| {
        const z = try a.dupeSentinel(u8, p, 0);
        return auth.Secret.fromFile(z) catch |err| {
            why.* = auth.explain(err) orelse @errorName(err);
            return err;
        };
    }
    if (any_remote) {
        why.* = auth.explain(error.RankAuthKeyRequired).?;
        return error.RankAuthKeyRequired;
    }
    return auth.Secret.hostLocal() catch |err| {
        why.* = auth.explain(err) orelse @errorName(err);
        return err;
    };
}

/// Deterministic plan digest across all nodes in a TCP cluster: model, roles, backends, addresses, and TCP ports.
pub fn planDigest(c: config.Config, m: config.Model, names: []const []const u8) u64 {
    var h = std.hash.Wyhash.init(0x5443_5044_4953_4147);
    h.update("tcp");
    h.update(m.id);
    h.update(@tagName(m.mode));
    for ([_]u64{ m.context, m.streams, m.rows, m.chunk, m.layout.tensor, m.layout.pipeline, m.layout.expert, names.len, m.prefill.len }) |v|
        h.update(std.mem.asBytes(&v));
    for (names) |x| {
        h.update(x);
        h.update("\x00");
        if (c.find(x)) |i| {
            const n = c.nodes[i];
            h.update(@tagName(n.backend));
            h.update("\x00");
            h.update(n.address);
            h.update("\x00");
            const dp = n.data_port orelse config.default_tcp_data_port;
            const kp = n.kv_port orelse config.default_tcp_kv_port;
            h.update(std.mem.asBytes(&dp));
            h.update(std.mem.asBytes(&kp));
        }
    }
    return h.final();
}

const QueuedMsg = struct { link: tr.LinkId, bytes: []u8 };

const AcceptState = struct {
    listener: *tcp_frame.Listener,
    secret: *const auth.Secret,
    rank: u32,
    world: u32,
    expected: usize,
    timeout_ms: u64,
    streams: []?tcp_frame.Stream,
    err: ?anyerror = null,

    fn run(st: *AcceptState) void {
        const until = auth.nowMs() +| st.timeout_ms;
        // unproven connections prove side by side: one that stalls holds no rank out of bring-up
        var gate: auth.gate.Gate = .{ .listen = st.listener.fd, .secret = st.secret, .allowed = &.{.disagg_control}, .name = "tcp cluster: bring-up" };
        defer gate.deinit();
        var accepted: usize = 0;
        while (accepted < st.expected) {
            const proven = gate.next(until) catch |e| {
                st.err = switch (e) {
                    error.RankAuthTimeout => error.Timeout,
                    error.AcceptFailed => error.Closed,
                };
                return;
            };
            var got = tcp_frame.Listener.adopt(proven);
            if (got.proven.world != st.world or got.proven.rank <= st.rank or got.proven.rank >= st.world) {
                got.stream.close();
                if (!@import("builtin").is_test) std.log.warn("tcp cluster: rejected peer claiming rank {d} of {d} during bring-up", .{ got.proven.rank, got.proven.world });
                continue;
            }
            if (st.streams[got.proven.rank] != null) {
                got.stream.close();
                if (!@import("builtin").is_test) std.log.warn("tcp cluster: ignored duplicate connection from rank {d} during bring-up", .{got.proven.rank});
                continue;
            }
            st.streams[got.proven.rank] = got.stream;
            accepted += 1;
        }
    }
};

/// Live pairwise authenticated TCP mesh for `bringup.Live` implementing `transport.Transport`.
pub const Open = struct {
    gpa: Allocator,
    spec: Spec,
    listener: ?tcp_frame.Listener = null,
    streams: []?tcp_frame.Stream,
    peer_up: []std.atomic.Value(bool),
    readers: []?std.Thread,
    stopping: std.atomic.Value(bool) = .init(false),
    inbox_lock: std.atomic.Mutex = .unlocked,
    inbox: std.ArrayList(QueuedMsg) = .empty,

    /// Connects pairwise to peers in `s` with mutual HMAC-SHA256 rank-secret auth and AEAD sealing.
    pub fn init(gpa: Allocator, io: std.Io, s: Spec, secret: *const auth.Secret) !*Open {
        if (s.hasNonLoopback() and !secret.keyed) return error.RankAuthKeyRequired;
        const n = s.names.len;
        const o = try gpa.create(Open);
        errdefer gpa.destroy(o);
        const streams = try gpa.alloc(?tcp_frame.Stream, n);
        errdefer gpa.free(streams);
        @memset(streams, null);
        const peer_up = try gpa.alloc(std.atomic.Value(bool), n);
        errdefer gpa.free(peer_up);
        for (peer_up) |*u| u.* = .init(false);
        const readers = try gpa.alloc(?std.Thread, n);
        errdefer gpa.free(readers);
        @memset(readers, null);
        o.* = .{ .gpa = gpa, .spec = s, .streams = streams, .peer_up = peer_up, .readers = readers };
        errdefer o.cleanupPartial();

        var accept_count: usize = 0;
        for (s.peers) |p| if (p.rank > s.rank) {
            accept_count += 1;
        };
        var accept_state: AcceptState = undefined;
        var accept_thread: ?std.Thread = null;
        if (accept_count > 0) {
            o.listener = try tcp_frame.Listener.open(io, s.listen_host, s.listen_port, secret);
            accept_state = .{
                .listener = &o.listener.?,
                .secret = secret,
                .rank = s.rank,
                .world = @intCast(n),
                .expected = accept_count,
                .timeout_ms = s.connect_timeout_ms,
                .streams = o.streams,
            };
            accept_thread = try std.Thread.spawn(.{}, AcceptState.run, .{&accept_state});
        }
        var connect_err: ?anyerror = null;
        for (s.peers) |p| {
            if (p.rank >= s.rank) continue;
            const st = tcp_frame.Stream.connect(io, p.host, p.data_port, secret, .disagg_control, s.rank, @intCast(n), s.connect_timeout_ms) catch |e| {
                connect_err = e;
                break;
            };
            o.streams[p.rank] = st;
        }
        if (accept_thread) |t| {
            if (connect_err != null) if (o.listener) |*l| l.close();
            t.join();
        }
        if (connect_err) |e| return e;
        if (accept_count > 0) if (accept_state.err) |e| return e;

        for (s.peers) |p| {
            o.peer_up[p.rank].store(true, .release);
            o.readers[p.rank] = try std.Thread.spawn(.{}, readerLoop, .{ o, p.rank });
        }
        return o;
    }

    pub fn transport(o: *Open) tr.Transport {
        return .{ .ptr = o, .vtable = &.{ .send = sendFn, .recv = recvFn, .links = linksFn, .limit = limitFn } };
    }

    pub fn deinit(o: *Open) void {
        o.cleanupPartial();
        o.gpa.free(o.streams);
        o.gpa.free(o.peer_up);
        o.gpa.free(o.readers);
        o.gpa.destroy(o);
    }

    fn cleanupPartial(o: *Open) void {
        o.stopping.store(true, .release);
        if (o.listener) |*l| l.close();
        for (o.streams) |*maybe| if (maybe.*) |*st| st.abort();
        for (o.readers) |*maybe| if (maybe.*) |t| {
            t.join();
            maybe.* = null;
        };
        for (o.streams) |*maybe| if (maybe.*) |*st| {
            st.close();
            maybe.* = null;
        };
        while (!o.inbox_lock.tryLock()) std.atomic.spinLoopHint();
        for (o.inbox.items) |m| o.gpa.free(m.bytes);
        o.inbox.deinit(o.gpa);
        o.inbox_lock.unlock();
    }

    fn readerLoop(o: *Open, peer: u32) void {
        const st = if (o.streams[peer]) |*stream| stream else return;
        while (!o.stopping.load(.acquire)) {
            if (!st.waitReadable(100)) continue;
            const frame = st.recvFrameAlloc(o.gpa, o.spec.max_message_bytes, o.spec.io_timeout_ms) catch {
                o.peer_up[peer].store(false, .release);
                return;
            };
            if (frame.kind != control_frame_kind) {
                o.gpa.free(frame.payload);
                o.peer_up[peer].store(false, .release);
                return;
            }
            while (!o.inbox_lock.tryLock()) std.atomic.spinLoopHint();
            if (o.inbox.items.len >= max_inbox_messages) {
                const dropped = o.inbox.orderedRemove(0);
                o.gpa.free(dropped.bytes);
            }
            o.inbox.append(o.gpa, .{ .link = @intCast(peer), .bytes = frame.payload }) catch o.gpa.free(frame.payload);
            o.inbox_lock.unlock();
        }
    }

    fn self(ptr: *anyopaque) *Open {
        return @ptrCast(@alignCast(ptr));
    }

    fn sendFn(ptr: *anyopaque, link: tr.LinkId, bytes: []const u8) tr.Error!void {
        const o = self(ptr);
        if (link >= o.streams.len or link == o.spec.rank) return error.LinkDown;
        if (bytes.len > o.spec.max_message_bytes) return error.TooLarge;
        if (!o.peer_up[link].load(.acquire)) return error.LinkDown;
        const st = &(o.streams[link] orelse return error.LinkDown);
        st.sendFrame(control_frame_kind, bytes, o.spec.max_message_bytes, o.spec.io_timeout_ms) catch {
            o.peer_up[link].store(false, .release);
            return error.LinkDown;
        };
    }

    fn recvFn(ptr: *anyopaque, buf: []u8) ?tr.Received {
        const o = self(ptr);
        while (!o.inbox_lock.tryLock()) std.atomic.spinLoopHint();
        defer o.inbox_lock.unlock();
        while (o.inbox.items.len > 0) {
            const msg = o.inbox.orderedRemove(0);
            defer o.gpa.free(msg.bytes);
            if (msg.bytes.len > buf.len) continue;
            @memcpy(buf[0..msg.bytes.len], msg.bytes);
            return .{ .link = msg.link, .len = msg.bytes.len };
        }
        return null;
    }

    fn linksFn(ptr: *anyopaque, out: []tr.Link) usize {
        const o = self(ptr);
        var k: usize = 0;
        for (o.spec.peers) |p| {
            if (k == out.len) break;
            out[k] = .{ .id = @intCast(p.rank), .up = o.peer_up[p.rank].load(.acquire), .kind = .tcp, .gbps = 10 };
            k += 1;
        }
        return k;
    }

    fn limitFn(ptr: *anyopaque) usize {
        return self(ptr).spec.max_message_bytes;
    }
};

test "tcp live revision: control reader uses the configured deadline across fragmented headers" {
    const secret = try auth.Secret.fromBytes("tensorfold-control-fragment-fixture-key-2026");
    var listener = try tcp_frame.Listener.open(std.testing.io, "127.0.0.1", 0, &secret);
    defer listener.close();
    const Sender = struct {
        port: u16,
        secret: *const auth.Secret,
        fn write(stream: *tcp_frame.Stream, plain: []const u8) !void {
            var wire: [auth.seal.max_record]u8 = undefined;
            const len = stream.seal.seal(plain, &wire);
            var at: usize = 0;
            while (at < len) {
                const n = std.c.send(stream.fd, wire[at..len].ptr, len - at, 0);
                if (n <= 0) return error.Closed;
                at += @intCast(n);
            }
        }
        fn run(ctx: *@This()) void {
            var stream = tcp_frame.Stream.connect(std.testing.io, "127.0.0.1", ctx.port, ctx.secret, .disagg_control, 1, 2, 2000) catch return;
            defer stream.close();
            const header = tcp_frame.packHeader(control_frame_kind, 0, "hello");
            write(&stream, header[0..7]) catch return;
            std.Io.sleep(std.testing.io, .fromMilliseconds(250), .awake) catch return;
            write(&stream, header[7..]) catch return;
            write(&stream, "hello") catch return;
        }
    };
    var sender: Sender = .{ .port = listener.port, .secret = &secret };
    const sending = try std.Thread.spawn(.{}, Sender.run, .{&sender});
    defer sending.join();
    const accepted = try listener.accept(&secret, &.{.disagg_control}, 2000);
    var streams = [_]?tcp_frame.Stream{ null, accepted.stream };
    defer streams[1].?.close();
    var peers = [_]std.atomic.Value(bool){ .init(false), .init(true) };
    var readers = [_]?std.Thread{ null, null };
    var opened: Open = .{
        .gpa = std.testing.allocator,
        .spec = .{ .names = &.{ "p", "d" }, .rank = 0, .model_id = "m", .role = .prefill, .listen_host = "127.0.0.1", .listen_port = listener.port, .kv_port = 0, .peers = &.{}, .io_timeout_ms = 1500 },
        .streams = &streams,
        .peer_up = &peers,
        .readers = &readers,
    };
    defer {
        for (opened.inbox.items) |message| std.testing.allocator.free(message.bytes);
        opened.inbox.deinit(std.testing.allocator);
    }
    const reading = try std.Thread.spawn(.{}, Open.readerLoop, .{ &opened, @as(u32, 1) });
    const until = auth.nowMs() + 2000;
    var got = false;
    while (auth.nowMs() < until) {
        while (!opened.inbox_lock.tryLock()) std.atomic.spinLoopHint();
        got = opened.inbox.items.len > 0;
        opened.inbox_lock.unlock();
        if (got) break;
        try std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake);
    }
    opened.stopping.store(true, .release);
    streams[1].?.abort();
    reading.join();
    try std.testing.expect(got);
    try std.testing.expectEqualSlices(u8, "hello", opened.inbox.items[0].bytes);
}

test "tcp_link: Spec.negotiateWire intersects ack-free pipelined and multi-wire capabilities" {
    const s: Spec = .{
        .names = &.{ "p", "d" },
        .rank = 0,
        .model_id = "m",
        .role = .prefill,
        .listen_host = "127.0.0.1",
        .listen_port = 7490,
        .kv_port = 7495,
        .peers = &.{},
        .pipelined_offer = .{ .max_wires = 4, .max_in_flight = 32 },
    };
    const fast = try s.negotiateWire(.{ .max_wires = 3, .max_in_flight = 16 });
    try std.testing.expect(fast.ack_free_pipelined);
    try std.testing.expectEqual(@as(u8, 3), fast.wires);
    const lockstep = try s.negotiateWire(.{
        .caps = .{ .pipelined_ack_free = false, .multi_wire_kv = false },
        .max_wires = 1,
        .max_in_flight = 1,
    });
    try std.testing.expect(!lockstep.ack_free_pipelined);
    try std.testing.expectEqual(@as(u8, 1), lockstep.wires);
}

test "tcp_link: AcceptState tolerates unauthenticated probes and wrong keys until valid peer joins" {
    if (comptime platform.windows) return error.SkipZigTest;
    const secret = try auth.Secret.fromBytes("tensorfold-accept-probe-tolerance-key-2026");
    const wrong = try auth.Secret.fromBytes("tensorfold-accept-probe-wrong-secret-2026");
    var listener = try tcp_frame.Listener.open(std.testing.io, "127.0.0.1", 0, &secret);
    defer listener.close();
    var streams = [_]?tcp_frame.Stream{ null, null };
    defer for (&streams) |*s| if (s.*) |*st| st.close();
    var accept_state: AcceptState = .{
        .listener = &listener,
        .secret = &secret,
        .rank = 0,
        .world = 2,
        .expected = 1,
        .timeout_ms = 5_000,
        .streams = &streams,
    };
    const accepting = try std.Thread.spawn(.{}, AcceptState.run, .{&accept_state});
    // 1. Raw HTTP/garbage probe (RankAuthNotARank)
    const addr = try tcp_frame.resolveAddress(std.testing.io, "127.0.0.1", listener.port);
    var storage: std.Io.Threaded.PosixAddress = undefined;
    const slen = std.Io.Threaded.addressToPosix(&addr, &storage);
    const probe_rc = platform.posix.system.socket(platform.posix.AF.INET, platform.posix.SOCK.STREAM, 0);
    try std.testing.expect(platform.posix.errno(probe_rc) == .SUCCESS);
    const probe_fd: platform.posix.socket_t = @intCast(probe_rc);
    try std.testing.expect(platform.posix.errno(platform.posix.system.connect(probe_fd, &storage.any, slen)) == .SUCCESS);
    _ = std.c.send(probe_fd, "GET / HTTP/1.1\r\n\r\n", 18, 0);
    _ = platform.posix.system.close(probe_fd);
    // 2. Wrong shared key (RankAuthWrongKey)
    try std.testing.expectError(error.RankAuthWrongKey, tcp_frame.Stream.connect(std.testing.io, "127.0.0.1", listener.port, &wrong, .disagg_control, 1, 2, 2_000));
    // 3. Legitimate rank 1 peer succeeds after both rejected probes
    var peer = try tcp_frame.Stream.connect(std.testing.io, "127.0.0.1", listener.port, &secret, .disagg_control, 1, 2, 2_000);
    defer peer.close();
    accepting.join();
    try std.testing.expectEqual(@as(?anyerror, null), accept_state.err);
    try std.testing.expect(streams[1] != null);
}

test "tcp_link: silent probes that connect first do not delay a valid peer's bring-up" {
    if (comptime platform.windows) return error.SkipZigTest;
    const secret = try auth.Secret.fromBytes("tensorfold-accept-silent-probe-key-2026");
    var listener = try tcp_frame.Listener.open(std.testing.io, "127.0.0.1", 0, &secret);
    defer listener.close();
    var streams = [_]?tcp_frame.Stream{ null, null };
    defer for (&streams) |*s| if (s.*) |*st| st.close();
    var accept_state: AcceptState = .{ .listener = &listener, .secret = &secret, .rank = 0, .world = 2, .expected = 1, .timeout_ms = 5_000, .streams = &streams };
    const accepting = try std.Thread.spawn(.{}, AcceptState.run, .{&accept_state});
    const addr = try tcp_frame.resolveAddress(std.testing.io, "127.0.0.1", listener.port);
    var storage: std.Io.Threaded.PosixAddress = undefined;
    const slen = std.Io.Threaded.addressToPosix(&addr, &storage);
    var silent: [3]platform.posix.socket_t = undefined;
    for (&silent) |*fd| {
        fd.* = @intCast(platform.posix.system.socket(platform.posix.AF.INET, platform.posix.SOCK.STREAM, 0));
        try std.testing.expect(platform.posix.errno(platform.posix.system.connect(fd.*, &storage.any, slen)) == .SUCCESS);
    }
    defer for (silent) |fd| {
        _ = platform.posix.system.close(fd);
    };
    const t0 = auth.nowMs();
    var peer = try tcp_frame.Stream.connect(std.testing.io, "127.0.0.1", listener.port, &secret, .disagg_control, 1, 2, 2_000);
    defer peer.close();
    accepting.join();
    // each silent probe's hello window is first_ms: an acceptor serving them in turn would still be waiting
    try std.testing.expect(auth.nowMs() - t0 < auth.first_ms / 2);
    try std.testing.expectEqual(@as(?anyerror, null), accept_state.err);
    try std.testing.expect(streams[1] != null);
}

test "tcp_link: resolveSecret enforces hostLocal account key on loopback and fails closed when unreadable" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    const home_z = try a.dupeSentinel(u8, home, 0);
    const saved_home = if (std.c.getenv("HOME")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    const saved_key = if (std.c.getenv(auth.env_name)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        _ = if (saved_home) |v| platform.env.setenv("HOME", v, 1) else platform.env.unsetenv("HOME");
        _ = if (saved_key) |v| platform.env.setenv(auth.env_name, v, 1) else platform.env.unsetenv(auth.env_name);
    }
    _ = platform.env.setenv("HOME", home_z, 1);
    _ = platform.env.unsetenv(auth.env_name);
    const empty_cfg: config.Config = .{ .name = "local", .ssh = .{ .user = "u", .key = "k" }, .nodes = &.{}, .models = &.{} };
    var why: []const u8 = "";
    const local = try resolveSecret(a, empty_cfg, null, false, &why);
    try std.testing.expect(!local.keyed);
    try std.testing.expect(!std.mem.eql(u8, &local.key, &auth.Secret.none.key));
    const expected = try auth.Secret.hostLocal();
    try std.testing.expectEqualSlices(u8, &expected.key, &local.key);
    try std.testing.expectError(error.RankAuthKeyRequired, resolveSecret(a, empty_cfg, null, true, &why));
    // Non-owner-only host key must fail closed with RankAuthNoHostKey rather than falling back to Secret.none.
    const key_path = try std.fs.path.joinZ(a, &.{ home, auth.host_key.folder, auth.host_key.file });
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(key_path, 0o644));
    try std.testing.expectError(error.RankAuthNoHostKey, resolveSecret(a, empty_cfg, null, false, &why));
    try std.testing.expect(why.len > 0);
}
