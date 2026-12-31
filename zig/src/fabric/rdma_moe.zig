//! Shared two-Mac Thunderbolt 5 RDMA remote MoE transport over Apple librdma (verbs_link).
const std = @import("std");
const posix = std.posix;
const auth = @import("sys").rank_auth;
const Verbs = @import("verbs").Verbs;
const vqp = @import("verbs_qp.zig");
const vl = @import("verbs_link.zig");
const nowNs = @import("words.zig").nowNs;

pub const flag_ep: u32 = 1 << 0;

const ready_bytes: [4]u8 = .{ 0x52, 0x44, 0x59, 0x21 };
const handshake_timeout_ms: u64 = 15_000;

const rx_ring_bytes: usize = 14 << 20;
const stage_bytes: usize = 7 << 20;
const tx_bytes: usize = 7 << 20;
const total_rdma_mem: usize = rx_ring_bytes + stage_bytes + tx_bytes;

pub const ReqHdr = extern struct {
    magic: u32,
    seq: u32,
    layer: u32,
    rows: u32,
    topk: u32,
    hidden: u32,
    flags: u32 = 0,
    pad: u32 = 0,
};

pub const RespHdr = extern struct {
    magic: u32,
    seq: u32,
    layer: u32,
    rows: u32,
};

pub const BaseConfig = struct {
    device: []const u8 = "rdma_en3",
    peer_ip: []const u8 = "127.0.0.1",
    secret_file: ?[]const u8 = null,
    port: u16,
    ep_mode: bool,
    gid: u8 = 1,
    kind: vqp.Kind = .uc,
};

/// Parse shared RDMA transport fields from a speed-up JSON object, owning duped strings on success.
pub fn parseBaseFields(gpa: std.mem.Allocator, o: std.json.ObjectMap, defaults: BaseConfig) !BaseConfig {
    var cfg = defaults;
    cfg.device = try gpa.dupe(u8, if (o.get("device")) |v| (if (v == .string) v.string else return error.BadRdmaConfig) else defaults.device);
    errdefer gpa.free(cfg.device);
    cfg.peer_ip = try gpa.dupe(u8, if (o.get("peer_ip")) |v| (if (v == .string) v.string else return error.BadRdmaConfig) else defaults.peer_ip);
    errdefer gpa.free(cfg.peer_ip);
    cfg.secret_file = null;
    if (o.get("secret_file")) |v| {
        if (v != .string) return error.BadRdmaConfig;
        cfg.secret_file = try gpa.dupe(u8, v.string);
    }
    errdefer if (cfg.secret_file) |sf| gpa.free(sf);
    if (o.get("port")) |v| {
        if (v != .integer or v.integer <= 0 or v.integer >= 65536) return error.BadRdmaConfig;
        cfg.port = @intCast(v.integer);
    }
    if (o.get("gid")) |v| {
        if (v != .integer or v.integer < 0 or v.integer >= 256) return error.BadRdmaConfig;
        cfg.gid = @intCast(v.integer);
    }
    if (o.get("ep")) |v| {
        if (v != .bool) return error.BadRdmaConfig;
        cfg.ep_mode = v.bool;
    }
    return cfg;
}

/// Free owned strings returned by `parseBaseFields`.
pub fn freeBaseFields(gpa: std.mem.Allocator, cfg: BaseConfig) void {
    gpa.free(cfg.device);
    gpa.free(cfg.peer_ip);
    if (cfg.secret_file) |sf| gpa.free(sf);
}

/// Load rank-auth secret from an explicit file path or TF_RANK_SECRET_FILE / host-local key.
pub fn loadSecret(path: ?[]const u8) !auth.Secret {
    if (path) |p| {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const z = std.fmt.bufPrintSentinel(&buf, "{s}", .{p}, 0) catch return error.SecretUnreadable;
        return auth.Secret.fromFile(z);
    }
    return auth.Secret.fromEnv();
}

/// Authenticate Rank-0 connector to Rank-1 worker via repository rank_auth key proof.
pub fn authClient(fd: posix.socket_t, secret: *const auth.Secret) auth.Error!auth.Key {
    return auth.connect(fd, secret, .tp_control, 1, 2, auth.budget_ms);
}

/// Authenticate incoming Rank-0 peer on Rank-1 worker before exposing RDMA handshake.
pub fn authServer(fd: posix.socket_t, secret: *const auth.Secret) auth.Error!auth.Key {
    const proven = try auth.accept(fd, secret, &.{.tp_control}, auth.budget_ms);
    if (proven.rank != 1 or proven.world != 2) return error.RankAuthBadClaim;
    return proven.session;
}

pub fn sendSealed(fd: posix.fd_t, seal: *auth.seal.Seal, src: []const u8) !void {
    var wire: [auth.seal.max_record]u8 = undefined;
    const n = seal.seal(src, &wire);
    try writeExactFd(fd, wire[0..n]);
}

pub fn recvSealed(fd: posix.fd_t, seal: *auth.seal.Seal, dst: []u8) !void {
    var head: [auth.seal.head_len]u8 = undefined;
    try readExactFd(fd, &head);
    const body_len = try auth.seal.Seal.bodyLen(&head);
    var body: [auth.seal.max_record]u8 = undefined;
    try readExactFd(fd, body[0..body_len]);
    try seal.open(&head, body[0..body_len]);
    if (seal.waiting() != dst.len) return error.RankSealBroken;
    _ = seal.take(dst);
}

fn waitFd(fd: posix.fd_t, events: i16, deadline_ns: u64) !void {
    while (true) {
        const now = nowNs();
        if (now >= deadline_ns) return error.TcpTimeout;
        const rem_ms: c_int = @intCast(@min(@as(u64, std.math.maxInt(c_int)), (deadline_ns - now + std.time.ns_per_ms - 1) / std.time.ns_per_ms));
        var pfd = [1]posix.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        const rc = std.c.poll(&pfd, 1, rem_ms);
        if (rc == 0) return error.TcpTimeout;
        if (rc < 0) {
            if (posix.errno(rc) == .INTR) continue;
            return error.TcpClosed;
        }
        if ((pfd[0].revents & (posix.POLL.ERR | posix.POLL.NVAL)) != 0) return error.TcpClosed;
        if ((pfd[0].revents & (events | posix.POLL.HUP)) != 0) return;
    }
}

fn readExactFd(fd: posix.fd_t, dst: []u8) !void {
    const deadline = nowNs() + handshake_timeout_ms * std.time.ns_per_ms;
    var off: usize = 0;
    while (off < dst.len) {
        try waitFd(fd, posix.POLL.IN, deadline);
        const n = std.c.read(fd, dst.ptr + off, dst.len - off);
        if (n < 0) {
            const e = posix.errno(n);
            if (e == .INTR or e == .AGAIN) continue;
            return error.TcpClosed;
        }
        if (n == 0) return error.TcpClosed;
        off += @intCast(n);
    }
}

fn writeExactFd(fd: posix.fd_t, src: []const u8) !void {
    const deadline = nowNs() + handshake_timeout_ms * std.time.ns_per_ms;
    var off: usize = 0;
    while (off < src.len) {
        try waitFd(fd, posix.POLL.OUT, deadline);
        const n = std.c.write(fd, src.ptr + off, src.len - off);
        if (n < 0) {
            const e = posix.errno(n);
            if (e == .INTR or e == .AGAIN) continue;
            return error.TcpClosed;
        }
        if (n == 0) return error.TcpClosed;
        off += @intCast(n);
    }
}

fn parseIpv4(ip: []const u8) ![4]u8 {
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, ip, '.');
    for (0..4) |i| {
        const tok = it.next() orelse return error.BadIp;
        out[i] = std.fmt.parseInt(u8, tok, 10) catch return error.BadIp;
    }
    if (it.next() != null) return error.BadIp;
    return out;
}

fn makeSockaddr(ip: [4]u8, port: u16) posix.sockaddr.in {
    return .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast(ip),
    };
}

pub fn connectTcp(ip: []const u8, port: u16) !posix.fd_t {
    const addr_bytes = try parseIpv4(ip);
    const fd = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = std.c.close(fd);
    const flags = std.c.fcntl(fd, posix.F.GETFL);
    if (flags < 0) return error.ConnectFailed;
    const nonblock: c_int = @intCast(@as(@typeInfo(posix.O).@"struct".backing_integer.?, @bitCast(posix.O{ .NONBLOCK = true })));
    if (std.c.fcntl(fd, posix.F.SETFL, flags | nonblock) < 0) return error.ConnectFailed;
    defer _ = std.c.fcntl(fd, posix.F.SETFL, flags);
    var sa = makeSockaddr(addr_bytes, port);
    const rc = std.c.connect(fd, @ptrCast(&sa), @sizeOf(posix.sockaddr.in));
    if (rc != 0) {
        if (posix.errno(rc) != .INPROGRESS) return error.ConnectFailed;
        const deadline = nowNs() + handshake_timeout_ms * std.time.ns_per_ms;
        waitFd(fd, posix.POLL.OUT, deadline) catch return error.ConnectFailed;
        var err_code: c_int = 0;
        var size: posix.socklen_t = @sizeOf(c_int);
        if (std.c.getsockopt(fd, posix.SOL.SOCKET, posix.SO.ERROR, @ptrCast(&err_code), &size) != 0 or err_code != 0) {
            return error.ConnectFailed;
        }
    }
    return fd;
}

pub fn listenTcp(bind_ip: []const u8, port: u16) !posix.fd_t {
    const addr_bytes = try parseIpv4(bind_ip);
    const fd = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = std.c.close(fd);
    var one: c_int = 1;
    _ = std.c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, &one, @sizeOf(c_int));
    var sa = makeSockaddr(addr_bytes, port);
    if (std.c.bind(fd, @ptrCast(&sa), @sizeOf(posix.sockaddr.in)) != 0) return error.BindFailed;
    if (std.c.listen(fd, 4) != 0) return error.ListenFailed;
    return fd;
}

fn mappedMem() ![]align(vl.page) u8 {
    return posix.mmap(null, total_rdma_mem, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
}

pub const Spec = struct {
    magic_req: u32,
    magic_resp: u32,
    magic_bye: u32,
    magic_wire: u32,
    recv_timeout_s: u64 = 60,
};

pub fn Transport(comptime spec: Spec) type {
    return struct {
        const WireInfo = extern struct {
            magic: u32 = spec.magic_wire,
            qpn: u32 = 0,
            psn: u32 = 0,
            lid: u16 = 0,
            gid_index: u8 = 1,
            pad: u8 = 0,
            gid: [16]u8 = @splat(0),
        };

        pub fn handshakeRdma(
            fd: posix.fd_t,
            seal: *auth.seal.Seal,
            v: *const Verbs,
            dev: []const u8,
            kind: vqp.Kind,
            gid: u8,
            mem: []align(vl.page) u8,
            peer: *vl.Peer,
            comptime Meta: type,
            my_meta: Meta,
            is_rank0: bool,
            comptime validateMeta: anytype,
        ) !void {
            if (Meta != void) {
                try sendSealed(fd, seal, std.mem.asBytes(&my_meta));
                var peer_meta: Meta = undefined;
                try recvSealed(fd, seal, std.mem.asBytes(&peer_meta));
                try validateMeta(if (is_rank0) my_meta else peer_meta, if (is_rank0) peer_meta else my_meta);
            }

            peer.* = .{ .ep = try vqp.Endpoint.open(v, dev, kind, 4095, gid) };
            errdefer peer.ep.close();

            const rx_slice: []align(vl.page) u8 = @alignCast(mem[0..rx_ring_bytes]);
            const stage_slice: []u8 = mem[rx_ring_bytes .. rx_ring_bytes + stage_bytes];
            const tx_slice: []align(vl.page) u8 = @alignCast(mem[rx_ring_bytes + stage_bytes .. total_rdma_mem]);

            peer.rx = try vl.Region.register(&peer.ep, rx_slice);
            errdefer peer.rx.deregister(&peer.ep);
            peer.tx = try vl.Region.register(&peer.ep, tx_slice);
            errdefer peer.tx.deregister(&peer.ep);

            const mine_i = try peer.ep.info();
            const mine_w: WireInfo = .{ .qpn = mine_i.qpn, .psn = mine_i.psn, .lid = mine_i.lid, .gid_index = mine_i.gid_index, .gid = mine_i.gid };
            try sendSealed(fd, seal, std.mem.asBytes(&mine_w));
            var peer_w: WireInfo = undefined;
            try recvSealed(fd, seal, std.mem.asBytes(&peer_w));
            if (peer_w.magic != spec.magic_wire) return error.BadRdmaHandshake;

            const peer_i: vqp.Info = .{ .qpn = peer_w.qpn, .psn = peer_w.psn, .lid = peer_w.lid, .gid = peer_w.gid, .gid_index = peer_w.gid_index };
            try peer.ep.connect(peer_i, peer.ep.port.active_mtu, .{ .global = true });
            peer.ring = try vl.Ring.init(&peer.ep, peer.rx.mem, peer.rx.mr.lkey, stage_slice);

            try sendSealed(fd, seal, &ready_bytes);
            var ack: [4]u8 = undefined;
            try recvSealed(fd, seal, &ack);
            if (!std.mem.eql(u8, &ack, &ready_bytes)) return error.BadRdmaHandshake;
        }

        pub const ClientLink = struct {
            gpa: std.mem.Allocator,
            v: Verbs,
            mem: []align(vl.page) u8,
            peer: vl.Peer,
            send_buf: []u8,
            tcp_fd: posix.fd_t,
            hidden: u32,
            topk: u32,
            seq: u32 = 0,
            calls: u64 = 0,

            /// Initialize in place so `Endpoint.v` and `Ring.ep` keep stable pointers to `c.v` and `c.peer.ep`.
            pub fn init(
                c: *ClientLink,
                gpa: std.mem.Allocator,
                base: BaseConfig,
                hidden: u32,
                topk: u32,
                comptime Meta: type,
                my_meta: Meta,
                comptime validateMeta: anytype,
            ) !void {
                const secret = try loadSecret(base.secret_file);
                c.gpa = gpa;
                c.v = try Verbs.open(null);
                errdefer c.v.close();
                c.mem = try mappedMem();
                errdefer posix.munmap(c.mem);
                c.send_buf = try gpa.alloc(u8, tx_bytes - 64);
                errdefer gpa.free(c.send_buf);
                c.hidden = hidden;
                c.topk = topk;
                c.seq = 0;
                c.calls = 0;

                const fd = try connectTcp(base.peer_ip, base.port);
                errdefer _ = std.c.close(fd);
                const session = try authClient(fd, &secret);
                var seal = auth.seal.Seal.init(&session, true);
                try handshakeRdma(fd, &seal, &c.v, base.device, base.kind, base.gid, c.mem, &c.peer, Meta, my_meta, true, validateMeta);
                c.tcp_fd = fd;
            }

            pub fn deinit(c: *ClientLink) void {
                const bye: ReqHdr = .{ .magic = spec.magic_bye, .seq = c.seq, .layer = 0, .rows = 0, .topk = 0, .hidden = 0 };
                c.peer.send(std.mem.asBytes(&bye)) catch {};
                c.peer.ep.drain() catch {};
                c.peer.tx.deregister(&c.peer.ep);
                c.peer.rx.deregister(&c.peer.ep);
                c.peer.ep.close();
                _ = std.c.close(c.tcp_fd);
                c.gpa.free(c.send_buf);
                posix.munmap(c.mem);
                c.v.close();
            }

            pub fn sendReq(c: *ClientLink, layer: u32, rows: u32, flags: u32, pick: []const u32, wts: []const f32, x_norm_bytes: []const u8) !u32 {
                c.seq +%= 1;
                const seq = c.seq;
                const hdr: ReqHdr = .{ .magic = spec.magic_req, .seq = seq, .layer = layer, .rows = rows, .topk = c.topk, .hidden = c.hidden, .flags = flags };
                const pick_b = std.mem.sliceAsBytes(pick);
                const wts_b = std.mem.sliceAsBytes(wts);
                const total = @sizeOf(ReqHdr) + pick_b.len + wts_b.len + x_norm_bytes.len;
                if (total > c.send_buf.len) return error.RdmaMsgTooLarge;

                var off: usize = 0;
                @memcpy(c.send_buf[off..][0..@sizeOf(ReqHdr)], std.mem.asBytes(&hdr));
                off += @sizeOf(ReqHdr);
                @memcpy(c.send_buf[off..][0..pick_b.len], pick_b);
                off += pick_b.len;
                @memcpy(c.send_buf[off..][0..wts_b.len], wts_b);
                off += wts_b.len;
                @memcpy(c.send_buf[off..][0..x_norm_bytes.len], x_norm_bytes);
                try c.peer.send(c.send_buf[0..total]);
                return seq;
            }

            pub fn recvRespVar(c: *ClientLink, want_seq: u32, layer: u32, rows: u32, out_buf: []u8) ![]u8 {
                const deadline = nowNs() + spec.recv_timeout_s * std.time.ns_per_s;
                while (true) {
                    if (try c.peer.ring.next()) |raw| {
                        defer c.peer.ring.release() catch {};
                        if (raw.len < 1 + @sizeOf(RespHdr)) return error.RdmaBadResp;
                        const msg = raw[0 .. raw.len - 1];
                        const hdr: *align(1) const RespHdr = @ptrCast(msg.ptr);
                        if (hdr.magic != spec.magic_resp or hdr.seq != want_seq or hdr.layer != layer or hdr.rows != rows) {
                            return error.RdmaSeqMismatch;
                        }
                        const payload = msg[@sizeOf(RespHdr)..];
                        if (payload.len > out_buf.len) return error.RdmaBadResp;
                        @memcpy(out_buf[0..payload.len], payload);
                        c.calls += 1;
                        return out_buf[0..payload.len];
                    }
                    if (nowNs() > deadline) return error.RdmaTimeout;
                    std.atomic.spinLoopHint();
                }
            }

            pub fn recvResp(c: *ClientLink, want_seq: u32, layer: u32, rows: u32, out_bytes: []u8) !void {
                const got = try c.recvRespVar(want_seq, layer, rows, out_bytes);
                if (got.len != out_bytes.len) return error.RdmaBadResp;
            }
        };

        pub fn WorkerConnType(comptime Meta: type, comptime validateMeta: anytype) type {
            return struct {
                const Self = @This();
                mem: []align(vl.page) u8,
                peer: vl.Peer,
                send_buf: []u8,
                tcp_fd: posix.fd_t,
                gpa: std.mem.Allocator,

                fn acceptWithMeta(gpa: std.mem.Allocator, listen_fd: posix.fd_t, secret: *const auth.Secret, v: *const Verbs, dev: []const u8, kind: vqp.Kind, gid: u8, my_meta: Meta) !*Self {
                    const fd = std.c.accept(listen_fd, null, null);
                    if (fd < 0) return error.AcceptFailed;
                    errdefer _ = std.c.close(fd);
                    const session = try authServer(fd, secret);
                    var seal = auth.seal.Seal.init(&session, false);
                    const w = try gpa.create(Self);
                    errdefer gpa.destroy(w);
                    w.gpa = gpa;
                    w.mem = try mappedMem();
                    errdefer posix.munmap(w.mem);
                    w.send_buf = try gpa.alloc(u8, tx_bytes - 64);
                    errdefer gpa.free(w.send_buf);
                    try handshakeRdma(fd, &seal, v, dev, kind, gid, w.mem, &w.peer, Meta, my_meta, false, validateMeta);
                    w.tcp_fd = fd;
                    return w;
                }

                pub const accept = if (Meta == void)
                    struct {
                        fn run(gpa: std.mem.Allocator, listen_fd: posix.fd_t, secret: *const auth.Secret, v: *const Verbs, dev: []const u8, kind: vqp.Kind, gid: u8) !*Self {
                            return acceptWithMeta(gpa, listen_fd, secret, v, dev, kind, gid, {});
                        }
                    }.run
                else
                    acceptWithMeta;

                pub fn deinit(w: *Self) void {
                    w.peer.ep.drain() catch {};
                    w.peer.tx.deregister(&w.peer.ep);
                    w.peer.rx.deregister(&w.peer.ep);
                    w.peer.ep.close();
                    _ = std.c.close(w.tcp_fd);
                    w.gpa.free(w.send_buf);
                    posix.munmap(w.mem);
                    w.gpa.destroy(w);
                }

                pub fn peerClosed(w: *const Self) bool {
                    var pfd = [1]posix.pollfd{.{ .fd = w.tcp_fd, .events = posix.POLL.IN | posix.POLL.HUP | posix.POLL.ERR, .revents = 0 }};
                    return std.c.poll(&pfd, 1, 0) > 0;
                }

                pub fn sendResp(w: *Self, seq: u32, layer: u32, rows: u32, out_bytes: []const u8) !void {
                    const hdr: RespHdr = .{ .magic = spec.magic_resp, .seq = seq, .layer = layer, .rows = rows };
                    const total = @sizeOf(RespHdr) + out_bytes.len;
                    if (total > w.send_buf.len) return error.RdmaMsgTooLarge;
                    @memcpy(w.send_buf[0..@sizeOf(RespHdr)], std.mem.asBytes(&hdr));
                    @memcpy(w.send_buf[@sizeOf(RespHdr)..][0..out_bytes.len], out_bytes);
                    try w.peer.send(w.send_buf[0..total]);
                }
            };
        }
    };
}

test "parseBaseFields applies defaults, overrides, and rejects invalid bounds" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const defaults: BaseConfig = .{ .port = 29540, .ep_mode = false };

    const empty = try std.json.parseFromSliceLeaky(std.json.Value, arena_state.allocator(), "{}", .{});
    const d = try parseBaseFields(gpa, empty.object, defaults);
    defer freeBaseFields(gpa, d);
    try std.testing.expectEqualStrings("rdma_en3", d.device);
    try std.testing.expectEqualStrings("127.0.0.1", d.peer_ip);
    try std.testing.expectEqual(@as(?[]const u8, null), d.secret_file);
    try std.testing.expectEqual(@as(u16, 29540), d.port);
    try std.testing.expectEqual(@as(u8, 1), d.gid);
    try std.testing.expectEqual(false, d.ep_mode);

    const valid = try std.json.parseFromSliceLeaky(std.json.Value, arena_state.allocator(),
        \\{"device":"rdma_en4","peer_ip":"127.0.0.2","secret_file":"/tmp/k","port":29550,"gid":2,"ep":true}
    , .{});
    const v = try parseBaseFields(gpa, valid.object, defaults);
    defer freeBaseFields(gpa, v);
    try std.testing.expectEqualStrings("rdma_en4", v.device);
    try std.testing.expectEqualStrings("127.0.0.2", v.peer_ip);
    try std.testing.expectEqualStrings("/tmp/k", v.secret_file.?);
    try std.testing.expectEqual(@as(u16, 29550), v.port);
    try std.testing.expectEqual(@as(u8, 2), v.gid);
    try std.testing.expectEqual(true, v.ep_mode);

    for ([_][]const u8{
        "{\"port\":0}",
        "{\"port\":65536}",
        "{\"gid\":256}",
        "{\"device\":42}",
        "{\"peer_ip\":false}",
        "{\"secret_file\":1}",
        "{\"ep\":\"yes\"}",
    }) |bad_json| {
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena_state.allocator(), bad_json, .{});
        try std.testing.expectError(error.BadRdmaConfig, parseBaseFields(gpa, doc.object, defaults));
    }
}

test "connectTcp and listenTcp reject malformed IPv4 literals" {
    for ([_][]const u8{ "", "127.0.0", "127.0.0.1.5", "256.0.0.1", "abc.0.0.1" }) |bad_ip| {
        try std.testing.expectError(error.BadIp, connectTcp(bad_ip, 29540));
        try std.testing.expectError(error.BadIp, listenTcp(bad_ip, 29540));
    }
}
