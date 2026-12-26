//! Two-Mac Thunderbolt 5 RDMA EP=2 remote MoE transport for Ling-3.3 over Apple librdma (fabric.verbs_link).
const std = @import("std");
const posix = std.posix;
const fabric = @import("fabric");
const auth = @import("sys").rank_auth;
const Verbs = fabric.verbs.Verbs;
const vqp = fabric.verbs_qp;
const vl = fabric.verbs_link;
const nowNs = fabric.words.nowNs;

pub const magic_req: u32 = 0x4C475230;
pub const magic_resp: u32 = 0x4C475231;
pub const magic_bye: u32 = 0x4C475246;
const magic_wire: u32 = 0x4C475150;
const magic_meta: u32 = 0x4C474D54;
const ready_bytes: [4]u8 = .{ 0x52, 0x44, 0x59, 0x21 };
const handshake_timeout_ms: u64 = 15_000;

pub const flag_ep: u32 = 1 << 0;
pub const rdma_chunk_rows: u32 = 256;

// 256x4096x4B FP32 payload = 4 MiB < 7 MiB; rx_ring_bytes / 4096 = 3584 <= 4095 QP receive slots.
const rx_ring_bytes: usize = 14 << 20;
const stage_bytes: usize = 7 << 20;
const tx_bytes: usize = 7 << 20;
const total_rdma_mem: usize = rx_ring_bytes + stage_bytes + tx_bytes;

pub const fp8_path_simd: u32 = 0;
pub const fp8_path_nax: u32 = 1;

pub const EpMeta = extern struct {
    magic: u32 = magic_meta,
    version: u32 = 2,
    layers: u32,
    dense_layers: u32,
    hidden: u32,
    moe_inter: u32,
    experts: u32,
    topk: u32,
    expert_lo: u32,
    expert_hi: u32,
    fp8_path: u32,
    config_hash: [32]u8,

    comptime {
        if (@sizeOf(EpMeta) != 76) @compileError("EpMeta ABI size mismatch");
    }
};

/// Verify Rank 0 and Rank 1 agree on geometry, config hash, FP8 path, and exact half expert split.
pub fn validateEpPair(rank0: EpMeta, rank1: EpMeta) !void {
    if (rank0.magic != magic_meta or rank1.magic != magic_meta) return error.BadRdmaHandshake;
    if (rank0.version != 2 or rank1.version != 2) return error.BadRdmaHandshake;
    if (rank0.layers != rank1.layers or rank0.dense_layers != rank1.dense_layers) return error.BadRdmaHandshake;
    if (rank0.hidden != rank1.hidden or rank0.moe_inter != rank1.moe_inter) return error.BadRdmaHandshake;
    if (rank0.experts != rank1.experts or rank0.topk != rank1.topk) return error.BadRdmaHandshake;
    if (rank0.fp8_path != fp8_path_simd and rank0.fp8_path != fp8_path_nax) return error.BadRdmaHandshake;
    if (rank0.fp8_path != rank1.fp8_path) return error.BadRdmaHandshake;
    if (!std.mem.eql(u8, &rank0.config_hash, &rank1.config_hash)) return error.BadRdmaHandshake;
    if (rank0.experts < 2 or rank0.expert_lo != 0 or rank0.expert_hi != rank0.experts / 2) return error.BadRdmaHandshake;
    if (rank1.expert_lo != rank0.expert_hi or rank1.expert_hi != rank0.experts) return error.BadRdmaHandshake;
    if (rank0.expert_hi > 512 or (rank1.expert_hi - rank1.expert_lo) > 512) return error.BadRdmaHandshake;
}

pub const RdmaConfig = struct {
    device: []const u8 = "rdma_en3",
    peer_ip: []const u8 = "127.0.0.1",
    secret_file: ?[]const u8 = null,
    port: u16 = 29541,
    expert_split: u32 = 256,
    ep_mode: bool = true,
    gid: u8 = 1,
    kind: vqp.Kind = .uc,
};

const WireInfo = extern struct {
    magic: u32 = magic_wire,
    qpn: u32 = 0,
    psn: u32 = 0,
    lid: u16 = 0,
    gid_index: u8 = 1,
    pad: u8 = 0,
    gid: [16]u8 = @splat(0),
};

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

pub fn parseSpeedUpJson(gpa: std.mem.Allocator, bytes: []const u8) !RdmaConfig {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena_state.allocator(), bytes, .{}) catch return error.BadRdmaConfig;
    if (doc != .object) return error.BadRdmaConfig;
    const o = doc.object;
    var cfg: RdmaConfig = .{};
    cfg.device = try gpa.dupe(u8, if (o.get("device")) |v| (if (v == .string) v.string else return error.BadRdmaConfig) else cfg.device);
    errdefer gpa.free(cfg.device);
    cfg.peer_ip = try gpa.dupe(u8, if (o.get("peer_ip")) |v| (if (v == .string) v.string else return error.BadRdmaConfig) else cfg.peer_ip);
    errdefer gpa.free(cfg.peer_ip);
    if (o.get("secret_file")) |v| {
        if (v != .string) return error.BadRdmaConfig;
        cfg.secret_file = try gpa.dupe(u8, v.string);
    }
    errdefer if (cfg.secret_file) |sf| gpa.free(sf);
    if (o.get("port")) |v| {
        if (v != .integer or v.integer <= 0 or v.integer >= 65536) return error.BadRdmaConfig;
        cfg.port = @intCast(v.integer);
    }
    if (o.get("expert_split")) |v| {
        if (v != .integer or v.integer < 1 or v.integer > std.math.maxInt(u32)) return error.BadRdmaConfig;
        cfg.expert_split = @intCast(v.integer);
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

pub fn loadSecret(path: ?[]const u8) !auth.Secret {
    if (path) |p| {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const z = std.fmt.bufPrintSentinel(&buf, "{s}", .{p}, 0) catch return error.SecretUnreadable;
        return auth.Secret.fromFile(z);
    }
    return auth.Secret.fromEnv();
}

pub fn authClient(fd: posix.socket_t, secret: *const auth.Secret) auth.Error!auth.Key {
    return auth.connect(fd, secret, .tp_control, 1, 2, auth.budget_ms);
}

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
    const nonblock: c_int = @bitCast(@as(u32, @bitCast(posix.O{ .NONBLOCK = true })));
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

fn handshakeRdma(fd: posix.fd_t, seal: *auth.seal.Seal, v: *const Verbs, dev: []const u8, kind: vqp.Kind, gid: u8, mem: []align(vl.page) u8, peer: *vl.Peer, my_meta: EpMeta, is_rank0: bool) !void {
    try sendSealed(fd, seal, std.mem.asBytes(&my_meta));
    var peer_meta: EpMeta = undefined;
    try recvSealed(fd, seal, std.mem.asBytes(&peer_meta));
    try validateEpPair(if (is_rank0) my_meta else peer_meta, if (is_rank0) peer_meta else my_meta);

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
    if (peer_w.magic != magic_wire) return error.BadRdmaHandshake;

    const peer_i: vqp.Info = .{ .qpn = peer_w.qpn, .psn = peer_w.psn, .lid = peer_w.lid, .gid = peer_w.gid, .gid_index = peer_w.gid_index };
    try peer.ep.connect(peer_i, peer.ep.port.active_mtu, .{ .global = true });
    peer.ring = try vl.Ring.init(&peer.ep, peer.rx.mem, peer.rx.mr.lkey, stage_slice);

    try sendSealed(fd, seal, &ready_bytes);
    var ack: [4]u8 = undefined;
    try recvSealed(fd, seal, &ack);
    if (!std.mem.eql(u8, &ack, &ready_bytes)) return error.BadRdmaHandshake;
}

pub const Client = struct {
    gpa: std.mem.Allocator,
    v: Verbs,
    mem: []align(vl.page) u8,
    peer: vl.Peer,
    send_buf: []u8,
    tcp_fd: posix.fd_t,
    expert_split: u32,
    ep_mode: bool,
    hidden: u32,
    topk: u32,
    seq: u32 = 0,
    calls: u64 = 0,

    pub fn connect(gpa: std.mem.Allocator, cfg: RdmaConfig, my_meta: EpMeta) !*Client {
        const secret = try loadSecret(cfg.secret_file);
        const c = try gpa.create(Client);
        errdefer gpa.destroy(c);
        c.gpa = gpa;
        c.v = try Verbs.open(null);
        errdefer c.v.close();
        c.mem = try mappedMem();
        errdefer posix.munmap(c.mem);
        c.send_buf = try gpa.alloc(u8, tx_bytes - 64);
        errdefer gpa.free(c.send_buf);
        c.expert_split = cfg.expert_split;
        c.ep_mode = cfg.ep_mode;
        c.hidden = my_meta.hidden;
        c.topk = my_meta.topk;
        c.seq = 0;
        c.calls = 0;

        const fd = try connectTcp(cfg.peer_ip, cfg.port);
        errdefer _ = std.c.close(fd);
        const session = try authClient(fd, &secret);
        var seal = auth.seal.Seal.init(&session, true);
        try handshakeRdma(fd, &seal, &c.v, cfg.device, cfg.kind, cfg.gid, c.mem, &c.peer, my_meta, true);
        c.tcp_fd = fd;
        return c;
    }

    pub fn deinit(c: *Client) void {
        const bye: ReqHdr = .{ .magic = magic_bye, .seq = c.seq, .layer = 0, .rows = 0, .topk = 0, .hidden = 0 };
        c.peer.send(std.mem.asBytes(&bye)) catch {};
        c.peer.ep.drain() catch {};
        c.peer.tx.deregister(&c.peer.ep);
        c.peer.rx.deregister(&c.peer.ep);
        c.peer.ep.close();
        _ = std.c.close(c.tcp_fd);
        c.gpa.free(c.send_buf);
        posix.munmap(c.mem);
        c.v.close();
        c.gpa.destroy(c);
    }

    pub fn sendReq(c: *Client, layer: u32, rows: u32, flags: u32, pick: []const u32, wts: []const f32, x_norm_bytes: []const u8) !u32 {
        c.seq +%= 1;
        const seq = c.seq;
        const hdr: ReqHdr = .{ .magic = magic_req, .seq = seq, .layer = layer, .rows = rows, .topk = c.topk, .hidden = c.hidden, .flags = flags };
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

    pub fn recvResp(c: *Client, want_seq: u32, layer: u32, rows: u32, out_bytes: []u8) !void {
        const deadline = nowNs() + 120 * std.time.ns_per_s;
        while (true) {
            if (try c.peer.ring.next()) |raw| {
                defer c.peer.ring.release() catch {};
                if (raw.len < 1 + @sizeOf(RespHdr)) return error.RdmaBadResp;
                const msg = raw[0 .. raw.len - 1];
                const hdr: *align(1) const RespHdr = @ptrCast(msg.ptr);
                if (hdr.magic != magic_resp or hdr.seq != want_seq or hdr.layer != layer or hdr.rows != rows) {
                    return error.RdmaSeqMismatch;
                }
                const payload = msg[@sizeOf(RespHdr)..];
                if (payload.len != out_bytes.len) return error.RdmaBadResp;
                @memcpy(out_bytes, payload);
                c.calls += 1;
                return;
            }
            if (nowNs() > deadline) return error.RdmaTimeout;
            std.atomic.spinLoopHint();
        }
    }
};

pub const WorkerConn = struct {
    mem: []align(vl.page) u8,
    peer: vl.Peer,
    send_buf: []u8,
    tcp_fd: posix.fd_t,
    gpa: std.mem.Allocator,

    pub fn accept(gpa: std.mem.Allocator, listen_fd: posix.fd_t, secret: *const auth.Secret, v: *const Verbs, dev: []const u8, kind: vqp.Kind, gid: u8, my_meta: EpMeta) !*WorkerConn {
        const fd = std.c.accept(listen_fd, null, null);
        if (fd < 0) return error.AcceptFailed;
        errdefer _ = std.c.close(fd);
        const session = try authServer(fd, secret);
        var seal = auth.seal.Seal.init(&session, false);
        const w = try gpa.create(WorkerConn);
        errdefer gpa.destroy(w);
        w.gpa = gpa;
        w.mem = try mappedMem();
        errdefer posix.munmap(w.mem);
        w.send_buf = try gpa.alloc(u8, tx_bytes - 64);
        errdefer gpa.free(w.send_buf);
        try handshakeRdma(fd, &seal, v, dev, kind, gid, w.mem, &w.peer, my_meta, false);
        w.tcp_fd = fd;
        return w;
    }

    pub fn deinit(w: *WorkerConn) void {
        w.peer.ep.drain() catch {};
        w.peer.tx.deregister(&w.peer.ep);
        w.peer.rx.deregister(&w.peer.ep);
        w.peer.ep.close();
        _ = std.c.close(w.tcp_fd);
        w.gpa.free(w.send_buf);
        posix.munmap(w.mem);
        w.gpa.destroy(w);
    }

    pub fn peerClosed(w: *const WorkerConn) bool {
        var pfd = [1]posix.pollfd{.{ .fd = w.tcp_fd, .events = posix.POLL.IN | posix.POLL.HUP | posix.POLL.ERR, .revents = 0 }};
        return std.c.poll(&pfd, 1, 0) > 0;
    }

    pub fn sendResp(w: *WorkerConn, seq: u32, layer: u32, rows: u32, out_bytes: []const u8) !void {
        const hdr: RespHdr = .{ .magic = magic_resp, .seq = seq, .layer = layer, .rows = rows };
        const total = @sizeOf(RespHdr) + out_bytes.len;
        if (total > w.send_buf.len) return error.RdmaMsgTooLarge;
        @memcpy(w.send_buf[0..@sizeOf(RespHdr)], std.mem.asBytes(&hdr));
        @memcpy(w.send_buf[@sizeOf(RespHdr)..][0..out_bytes.len], out_bytes);
        try w.peer.send(w.send_buf[0..total]);
    }
};

test "validateEpPair accepts matching half split and FP8 path and rejects mismatches" {
    const h0: [32]u8 = @splat(0x5A);
    const r0: EpMeta = .{
        .layers = 80,
        .dense_layers = 4,
        .hidden = 4096,
        .moe_inter = 1280,
        .experts = 512,
        .topk = 8,
        .expert_lo = 0,
        .expert_hi = 256,
        .fp8_path = fp8_path_nax,
        .config_hash = h0,
    };
    const r1: EpMeta = .{
        .layers = 80,
        .dense_layers = 4,
        .hidden = 4096,
        .moe_inter = 1280,
        .experts = 512,
        .topk = 8,
        .expert_lo = 256,
        .expert_hi = 512,
        .fp8_path = fp8_path_nax,
        .config_hash = h0,
    };
    try validateEpPair(r0, r1);

    var r0_simd = r0;
    var r1_simd = r1;
    r0_simd.fp8_path = fp8_path_simd;
    r1_simd.fp8_path = fp8_path_simd;
    try validateEpPair(r0_simd, r1_simd);

    // Reject Metal 4 NAX + Metal 3 SIMD mismatch and unknown path values.
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, r1_simd));
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0_simd, r1));
    var bad_path0 = r0;
    var bad_path1 = r1;
    bad_path0.fp8_path = 2;
    bad_path1.fp8_path = 2;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(bad_path0, bad_path1));

    // Reject complementary but non-half split ([0..200) + [200..512)).
    var non_half0 = r0;
    var non_half1 = r1;
    non_half0.expert_hi = 200;
    non_half1.expert_lo = 200;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(non_half0, non_half1));

    var bad_ver = r1;
    bad_ver.version = 1;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, bad_ver));

    var bad_hash = r1;
    bad_hash.config_hash[0] ^= 1;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, bad_hash));

    var gap = r1;
    gap.expert_lo = 257;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, gap));

    var overlap = r1;
    overlap.expert_lo = 255;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, overlap));

    var bad_geom = r1;
    bad_geom.layers = 72;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, bad_geom));
}
