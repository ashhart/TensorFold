//! Authenticated, deadline-bounded, single-use mutual HMAC-SHA256 pairing exchange over TCP.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const config = @import("config.zig");
const node = @import("node.zig");
const store = @import("pair_store.zig");

const Allocator = std.mem.Allocator;
const Hmac = std.crypto.auth.hmac.sha2.HmacSha256;

pub const default_timeout_ms: u32 = 5_000;
/// How long a coordinator takes pairing peers: time to run `cluster pair` on the other node.
pub const default_window_ms: u32 = 10 * 60 * 1000;
/// The pause after a connection that did not pair: junk is slowed, and never closes the listener early.
const failed_pause_ms: u32 = 100;
const wire_magic = "TFPR";
/// 2: both proofs cover the coordinator's name, backend and transport as well as the peer's.
const wire_version: u8 = 2;
const max_host_len: usize = 253;
const max_name_len: usize = 20;

const Status = enum(u8) {
    ok = 0,
    auth_failed = 1,
    token_used = 2,
    bad_request = 3,
    name_collision = 4,
};

pub const ExchangeError = error{
    PairAuthFailed,
    PairTokenUsed,
    PairPeerUnavailable,
    PairBadMessage,
    PairNameCollision,
    PairTimeout,
};

pub const LocalIdentity = struct {
    name: []const u8,
    host: []const u8,
    backend: node.Backend,
    transport: store.PairTransport,
};

pub const PeerOutcome = struct {
    peer_name: []u8,
    peer_host: []u8,
    peer_backend: node.Backend,
    peer_transport: store.PairTransport,
    session_key: [32]u8,

    pub fn deinit(self: *PeerOutcome, a: Allocator) void {
        std.crypto.secureZero(u8, &self.session_key);
        a.free(self.peer_name);
        a.free(self.peer_host);
    }
};

fn backendByte(b: node.Backend) u8 {
    return switch (b) {
        .metal => 1,
        .cuda => 2,
    };
}

fn byteToBackend(v: u8) ExchangeError!node.Backend {
    return switch (v) {
        1 => .metal,
        2 => .cuda,
        else => error.PairBadMessage,
    };
}

fn transportByte(t: store.PairTransport) u8 {
    return switch (t) {
        .auto => 0,
        .roce => 1,
        .tb5 => 2,
        .tcp => 3,
    };
}

fn byteToTransport(v: u8) ExchangeError!store.PairTransport {
    return switch (v) {
        0 => .auto,
        1 => .roce,
        2 => .tb5,
        3 => .tcp,
        else => error.PairBadMessage,
    };
}

/// What both proofs cover: the peer's identity as it asked, and the coordinator's as it answered.
const Transcript = struct {
    peer_name: []const u8,
    peer_host: []const u8,
    peer_backend: node.Backend,
    peer_transport: store.PairTransport,
    coord_name: []const u8,
    coord_backend: node.Backend,
    coord_transport: store.PairTransport,
};

fn computeProof(code: []const u8, label: []const u8, nonce_a: *const [32]u8, nonce_b: *const [32]u8, t: Transcript) [32]u8 {
    var h = Hmac.init(code);
    defer std.crypto.secureZero(u8, std.mem.asBytes(&h));
    h.update(label);
    h.update(nonce_a);
    h.update(nonce_b);
    for ([_][]const u8{ t.peer_name, t.peer_host }) |field| {
        var len: [2]u8 = undefined;
        std.mem.writeInt(u16, &len, @intCast(field.len), .little);
        h.update(&len);
        h.update(field);
    }
    h.update(&[_]u8{ backendByte(t.peer_backend), transportByte(t.peer_transport) });
    var clen: [2]u8 = undefined;
    std.mem.writeInt(u16, &clen, @intCast(t.coord_name.len), .little);
    h.update(&clen);
    h.update(t.coord_name);
    h.update(&[_]u8{ backendByte(t.coord_backend), transportByte(t.coord_transport) });
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn applySocketTimeouts(stream: std.Io.net.Stream, ms: u32) void {
    if (comptime platform.windows) return;
    const c = std.c;
    const tv: c.timeval = .{ .sec = @intCast(ms / 1000), .usec = @intCast((ms % 1000) * 1000) };
    _ = c.setsockopt(stream.socket.handle, c.SOL.SOCKET, c.SO.RCVTIMEO, &tv, @sizeOf(c.timeval));
    _ = c.setsockopt(stream.socket.handle, c.SOL.SOCKET, c.SO.SNDTIMEO, &tv, @sizeOf(c.timeval));
}

fn makeDeadline(io: std.Io, timeout_ms: u32) std.Io.Timeout {
    const ms: i64 = @intCast(@max(@as(u32, 1), timeout_ms));
    const now = std.Io.Clock.Timestamp.now(io, .awake);
    return .{ .deadline = now.addDuration(.{ .raw = std.Io.Duration.fromMilliseconds(ms), .clock = .awake }) };
}

fn readExact(stream: std.Io.net.Stream, io: std.Io, dst: []u8, deadline: std.Io.Timeout) ExchangeError!void {
    var off: usize = 0;
    while (off < dst.len) {
        var slices = [_][]u8{dst[off..]};
        const res = io.operateTimeout(.{ .net_read = .{ .socket_handle = stream.socket.handle, .data = &slices } }, deadline) catch return error.PairTimeout;
        const got = res.net_read catch return error.PairPeerUnavailable;
        if (got.data_len == 0) return error.PairPeerUnavailable;
        off += got.data_len;
    }
}

fn writeAll(stream: std.Io.net.Stream, io: std.Io, src: []const u8, deadline: std.Io.Timeout) ExchangeError!void {
    var off: usize = 0;
    while (off < src.len) {
        const slices = [_][]const u8{src[off..]};
        const res = io.operateTimeout(.{ .net_write = .{ .socket_handle = stream.socket.handle, .data = &slices } }, deadline) catch return error.PairTimeout;
        const n = res.net_write catch return error.PairPeerUnavailable;
        if (n == 0) return error.PairPeerUnavailable;
        off += n;
    }
}

fn writeStatus(stream: std.Io.net.Stream, io: std.Io, st: Status, deadline: std.Io.Timeout) void {
    const b = [_]u8{@backingInt(st)};
    writeAll(stream, io, &b, deadline) catch {};
}

fn parseBindAddr(host: []const u8, port: u16) ExchangeError!std.Io.net.IpAddress {
    const stripped = if (host.len >= 2 and host[0] == '[' and host[host.len - 1] == ']') host[1 .. host.len - 1] else host;
    if (std.ascii.eqlIgnoreCase(stripped, "localhost")) return .{ .ip4 = .loopback(port) };
    if (std.Io.net.IpAddress.parse(stripped, port)) |ip| return ip else |_| {}
    return error.PairPeerUnavailable;
}

/// Resolves numeric literal or hostname and dials `host:port` under `timeout_ms`.
fn dialPeer(io: std.Io, host: []const u8, port: u16, timeout_ms: u32) ExchangeError!std.Io.net.Stream {
    const stripped = if (host.len >= 2 and host[0] == '[' and host[host.len - 1] == ']') host[1 .. host.len - 1] else host;
    const addr = if (std.ascii.eqlIgnoreCase(stripped, "localhost"))
        std.Io.net.IpAddress{ .ip4 = .loopback(port) }
    else
        std.Io.net.IpAddress.parse(stripped, port) catch (std.Io.net.IpAddress.resolve(io, stripped, port) catch return error.PairPeerUnavailable);
    const stream = addr.connect(io, .{ .mode = .stream }) catch return error.PairPeerUnavailable;
    applySocketTimeouts(stream, timeout_ms);
    return stream;
}

/// Opens a listener on an explicit non-unspecified host and port (never a wildcard address).
pub fn bindListener(io: std.Io, host: []const u8, port: u16) !std.Io.net.Server {
    try store.validateHost(host);
    const addr = try parseBindAddr(host, port);
    return addr.listen(io, .{ .reuse_address = true });
}

/// Client side of the mutual HMAC-SHA256 pairing handshake against `host:port`.
pub fn connectPair(
    a: Allocator,
    io: std.Io,
    host: []const u8,
    port: u16,
    code: []const u8,
    local: LocalIdentity,
    timeout_ms: u32,
) !PeerOutcome {
    try store.validateHost(host);
    try store.validateCode(code);
    if (!config.validName(local.name)) return error.InvalidName;
    try store.validateHost(local.host);
    const deadline = makeDeadline(io, timeout_ms);
    const stream = try dialPeer(io, host, port, timeout_ms);
    defer stream.close(io);

    var cli_nonce: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &cli_nonce);
    try io.randomSecure(&cli_nonce);

    var req: [5 + 32 + 2 + max_name_len + 2 + max_host_len + 2]u8 = undefined;
    defer std.crypto.secureZero(u8, &req);
    var pos: usize = 0;
    @memcpy(req[pos .. pos + 4], wire_magic);
    pos += 4;
    req[pos] = wire_version;
    pos += 1;
    @memcpy(req[pos .. pos + 32], &cli_nonce);
    pos += 32;
    std.mem.writeInt(u16, req[pos..][0..2], @intCast(local.name.len), .little);
    pos += 2;
    @memcpy(req[pos .. pos + local.name.len], local.name);
    pos += local.name.len;
    std.mem.writeInt(u16, req[pos..][0..2], @intCast(local.host.len), .little);
    pos += 2;
    @memcpy(req[pos .. pos + local.host.len], local.host);
    pos += local.host.len;
    req[pos] = backendByte(local.backend);
    pos += 1;
    req[pos] = transportByte(local.transport);
    pos += 1;
    try writeAll(stream, io, req[0..pos], deadline);

    var st_b: [1]u8 = undefined;
    try readExact(stream, io, &st_b, deadline);
    if (st_b[0] != @backingInt(Status.ok)) return statusToError(st_b[0]);

    var srv_nonce: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &srv_nonce);
    var srv_proof: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &srv_proof);
    var len_b: [2]u8 = undefined;
    var srv_name_buf: [max_name_len]u8 = undefined;
    var srv_bt: [2]u8 = undefined;

    try readExact(stream, io, &srv_nonce, deadline);
    try readExact(stream, io, &srv_proof, deadline);
    try readExact(stream, io, &len_b, deadline);
    const srv_name_len = std.mem.readInt(u16, &len_b, .little);
    if (srv_name_len == 0 or srv_name_len > max_name_len) return error.PairBadMessage;
    try readExact(stream, io, srv_name_buf[0..srv_name_len], deadline);
    try readExact(stream, io, &srv_bt, deadline);

    const srv_name = srv_name_buf[0..srv_name_len];
    if (!config.validName(srv_name)) return error.PairBadMessage;
    const srv_backend = try byteToBackend(srv_bt[0]);
    const srv_transport = try byteToTransport(srv_bt[1]);
    const zeros: [32]u8 = @splat(0);
    if (std.crypto.timing_safe.eql([32]u8, srv_nonce, zeros) or std.crypto.timing_safe.eql([32]u8, srv_nonce, cli_nonce)) {
        return error.PairAuthFailed;
    }

    // the coordinator's name, backend and transport are in its proof: one changed on the way fails it
    const t: Transcript = .{ .peer_name = local.name, .peer_host = local.host, .peer_backend = local.backend, .peer_transport = local.transport, .coord_name = srv_name, .coord_backend = srv_backend, .coord_transport = srv_transport };
    var want_srv = computeProof(code, "TFPAIR-srv-v2\x00", &cli_nonce, &srv_nonce, t);
    defer std.crypto.secureZero(u8, &want_srv);
    if (!std.crypto.timing_safe.eql([32]u8, srv_proof, want_srv)) return error.PairAuthFailed;

    var cli_proof = computeProof(code, "TFPAIR-cli-v2\x00", &srv_nonce, &cli_nonce, t);
    defer std.crypto.secureZero(u8, &cli_proof);
    try writeAll(stream, io, &cli_proof, deadline);

    var ack: [1]u8 = undefined;
    try readExact(stream, io, &ack, deadline);
    if (ack[0] != @backingInt(Status.ok)) return statusToError(ack[0]);

    return .{
        .peer_name = try a.dupe(u8, srv_name),
        .peer_host = try a.dupe(u8, host),
        .peer_backend = srv_backend,
        .peer_transport = srv_transport,
        .session_key = store.deriveSessionRankKey(code, &srv_nonce, &cli_nonce),
    };
}

/// Handles one incoming TCP pairing connection; consumes `token_used` atomically on success.
pub fn serveStream(
    a: Allocator,
    io: std.Io,
    stream: std.Io.net.Stream,
    code: []const u8,
    coord: LocalIdentity,
    token_used: *std.atomic.Value(bool),
    timeout_ms: u32,
) !?PeerOutcome {
    defer stream.close(io);
    const deadline = makeDeadline(io, timeout_ms);
    applySocketTimeouts(stream, timeout_ms);

    var hdr: [5]u8 = undefined;
    readExact(stream, io, &hdr, deadline) catch return null;
    if (!std.mem.eql(u8, hdr[0..4], wire_magic) or hdr[4] != wire_version) {
        writeStatus(stream, io, .bad_request, deadline);
        return null;
    }
    var cli_nonce: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &cli_nonce);
    readExact(stream, io, &cli_nonce, deadline) catch return null;

    var len_b: [2]u8 = undefined;
    readExact(stream, io, &len_b, deadline) catch return null;
    const name_len = std.mem.readInt(u16, &len_b, .little);
    if (name_len == 0 or name_len > max_name_len) {
        writeStatus(stream, io, .bad_request, deadline);
        return null;
    }
    var name_buf: [max_name_len]u8 = undefined;
    readExact(stream, io, name_buf[0..name_len], deadline) catch return null;
    const peer_name = name_buf[0..name_len];

    readExact(stream, io, &len_b, deadline) catch return null;
    const host_len = std.mem.readInt(u16, &len_b, .little);
    if (host_len == 0 or host_len > max_host_len) {
        writeStatus(stream, io, .bad_request, deadline);
        return null;
    }
    var host_buf: [max_host_len]u8 = undefined;
    readExact(stream, io, host_buf[0..host_len], deadline) catch return null;
    const peer_host = host_buf[0..host_len];

    var bt: [2]u8 = undefined;
    readExact(stream, io, &bt, deadline) catch return null;

    if (token_used.load(.acquire)) {
        writeStatus(stream, io, .token_used, deadline);
        return null;
    }
    if (!config.validName(peer_name)) {
        writeStatus(stream, io, .bad_request, deadline);
        return null;
    }
    if (std.mem.eql(u8, peer_name, coord.name)) {
        writeStatus(stream, io, .name_collision, deadline);
        return null;
    }
    store.validateHost(peer_host) catch {
        writeStatus(stream, io, .bad_request, deadline);
        return null;
    };
    const peer_backend = byteToBackend(bt[0]) catch {
        writeStatus(stream, io, .bad_request, deadline);
        return null;
    };
    const peer_transport = byteToTransport(bt[1]) catch {
        writeStatus(stream, io, .bad_request, deadline);
        return null;
    };
    const zeros: [32]u8 = @splat(0);
    if (std.crypto.timing_safe.eql([32]u8, cli_nonce, zeros)) {
        writeStatus(stream, io, .auth_failed, deadline);
        return null;
    }

    var srv_nonce: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &srv_nonce);
    try io.randomSecure(&srv_nonce);
    if (std.crypto.timing_safe.eql([32]u8, srv_nonce, cli_nonce)) {
        writeStatus(stream, io, .auth_failed, deadline);
        return null;
    }
    const t: Transcript = .{ .peer_name = peer_name, .peer_host = peer_host, .peer_backend = peer_backend, .peer_transport = peer_transport, .coord_name = coord.name, .coord_backend = coord.backend, .coord_transport = coord.transport };
    var srv_proof = computeProof(code, "TFPAIR-srv-v2\x00", &cli_nonce, &srv_nonce, t);
    defer std.crypto.secureZero(u8, &srv_proof);

    var resp: [1 + 32 + 32 + 2 + max_name_len + 2]u8 = undefined;
    defer std.crypto.secureZero(u8, &resp);
    var pos: usize = 0;
    resp[pos] = @backingInt(Status.ok);
    pos += 1;
    @memcpy(resp[pos .. pos + 32], &srv_nonce);
    pos += 32;
    @memcpy(resp[pos .. pos + 32], &srv_proof);
    pos += 32;
    std.mem.writeInt(u16, resp[pos..][0..2], @intCast(coord.name.len), .little);
    pos += 2;
    @memcpy(resp[pos .. pos + coord.name.len], coord.name);
    pos += coord.name.len;
    resp[pos] = backendByte(coord.backend);
    pos += 1;
    resp[pos] = transportByte(coord.transport);
    pos += 1;
    writeAll(stream, io, resp[0..pos], deadline) catch return null;

    var cli_proof: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &cli_proof);
    readExact(stream, io, &cli_proof, deadline) catch return null;

    var want_cli = computeProof(code, "TFPAIR-cli-v2\x00", &srv_nonce, &cli_nonce, t);
    defer std.crypto.secureZero(u8, &want_cli);
    if (!std.crypto.timing_safe.eql([32]u8, cli_proof, want_cli)) {
        writeStatus(stream, io, .auth_failed, deadline);
        return null;
    }
    if (token_used.swap(true, .acq_rel)) {
        writeStatus(stream, io, .token_used, deadline);
        return null;
    }
    writeStatus(stream, io, .ok, deadline);
    return .{
        .peer_name = try a.dupe(u8, peer_name),
        .peer_host = try a.dupe(u8, peer_host),
        .peer_backend = peer_backend,
        .peer_transport = peer_transport,
        .session_key = store.deriveSessionRankKey(code, &srv_nonce, &cli_nonce),
    };
}

/// Accepts connections until one valid peer completes the single-use pairing, or `window_ms` runs out (null).
pub fn acceptSingleUse(
    a: Allocator,
    io: std.Io,
    server: *std.Io.net.Server,
    code: []const u8,
    coord: LocalIdentity,
    token_used: *std.atomic.Value(bool),
    window_ms: u32,
    timeout_ms: u32,
) !?PeerOutcome {
    return acceptSingleUseOn(a, io, server, code, coord, token_used, window_ms, timeout_ms);
}

/// `acceptSingleUse` on any listener whose `accept(io)` acts like `std.Io.net.Server.accept`.
pub fn acceptSingleUseOn(
    a: Allocator,
    io: std.Io,
    server: anytype,
    code: []const u8,
    coord: LocalIdentity,
    token_used: *std.atomic.Value(bool),
    window_ms: u32,
    timeout_ms: u32,
) !?PeerOutcome {
    const window = makeDeadline(io, window_ms);
    while (true) {
        const left = remainingMs(io, window) orelse return null;
        const stream = (try acceptWithin(server, io, left)) orelse continue;
        if (try serveStream(a, io, stream, code, coord, token_used, timeout_ms)) |outcome| return outcome;
        // a connection that did not pair costs its sender a pause; only the window ends the listener
        io.sleep(.fromMilliseconds(@min(failed_pause_ms, remainingMs(io, window) orelse 0)), .awake) catch {};
    }
}

fn remainingMs(io: std.Io, deadline: std.Io.Timeout) ?u32 {
    const ts = deadline.deadline;
    const rem_ns = ts.raw.nanoseconds - std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
    if (rem_ns <= 0) return null;
    return @intCast(@min(@divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms), std.math.maxInt(u32)));
}

/// One connection within `ms`, or null when none came or its peer left before accept; other failures are fatal.
fn acceptWithin(server: anytype, io: std.Io, ms: u32) !?std.Io.net.Stream {
    const Listener = @TypeOf(server);
    const Outcome = union(enum) { accepted: std.Io.net.Server.AcceptError!std.Io.net.Stream, timed_out: std.Io.Cancelable!void };
    const H = struct {
        fn accept(s: Listener, i: std.Io) std.Io.net.Server.AcceptError!std.Io.net.Stream {
            return s.accept(i);
        }
        fn sleep(i: std.Io, d: u32) std.Io.Cancelable!void {
            return i.sleep(.fromMilliseconds(d), .awake);
        }
    };
    var buf: [2]Outcome = undefined;
    var sel = std.Io.Select(Outcome).init(io, &buf);
    defer while (sel.cancel()) |rem| {
        if (rem == .accepted) if (rem.accepted) |st| st.close(io) else |_| {};
    };
    try sel.concurrent(.accepted, H.accept, .{ server, io });
    try sel.concurrent(.timed_out, H.sleep, .{ io, @min(ms, 1000) });
    return switch (try sel.await()) {
        .accepted => |res| res catch |e| switch (e) {
            // a peer that sent SYN then RST before accept (BSD, macOS, Windows) costs nothing; keep listening
            error.ConnectionAborted, error.ProtocolFailure => null,
            else => return e,
        },
        .timed_out => null,
    };
}

fn statusToError(code: u8) ExchangeError {
    return switch (code) {
        @backingInt(Status.auth_failed) => error.PairAuthFailed,
        @backingInt(Status.token_used) => error.PairTokenUsed,
        @backingInt(Status.bad_request) => error.PairBadMessage,
        @backingInt(Status.name_collision) => error.PairNameCollision,
        else => error.PairPeerUnavailable,
    };
}
