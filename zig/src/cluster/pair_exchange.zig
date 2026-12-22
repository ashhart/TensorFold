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
const wire_magic = "TFPR";
const wire_version: u8 = 1;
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

fn computeProof(
    code: []const u8,
    label: []const u8,
    nonce_a: *const [32]u8,
    nonce_b: *const [32]u8,
    peer_name: []const u8,
    peer_host: []const u8,
    peer_backend: node.Backend,
    peer_transport: store.PairTransport,
) [32]u8 {
    var h = Hmac.init(code);
    defer std.crypto.secureZero(u8, std.mem.asBytes(&h));
    var nlen: [2]u8 = undefined;
    var hlen: [2]u8 = undefined;
    std.mem.writeInt(u16, &nlen, @intCast(peer_name.len), .little);
    std.mem.writeInt(u16, &hlen, @intCast(peer_host.len), .little);
    h.update(label);
    h.update(nonce_a);
    h.update(nonce_b);
    h.update(&nlen);
    h.update(peer_name);
    h.update(&hlen);
    h.update(peer_host);
    h.update(&[_]u8{ backendByte(peer_backend), transportByte(peer_transport) });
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

    var want_srv = computeProof(code, "TFPAIR-srv-v1\x00", &cli_nonce, &srv_nonce, local.name, local.host, local.backend, local.transport);
    defer std.crypto.secureZero(u8, &want_srv);
    if (!std.crypto.timing_safe.eql([32]u8, srv_proof, want_srv)) return error.PairAuthFailed;

    var cli_proof = computeProof(code, "TFPAIR-cli-v1\x00", &srv_nonce, &cli_nonce, local.name, local.host, local.backend, local.transport);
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
    var srv_proof = computeProof(code, "TFPAIR-srv-v1\x00", &cli_nonce, &srv_nonce, peer_name, peer_host, peer_backend, peer_transport);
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

    var want_cli = computeProof(code, "TFPAIR-cli-v1\x00", &srv_nonce, &cli_nonce, peer_name, peer_host, peer_backend, peer_transport);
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

/// Accepts up to `max_attempts` connections until one valid peer completes the single-use pairing.
pub fn acceptSingleUse(
    a: Allocator,
    io: std.Io,
    server: *std.Io.net.Server,
    code: []const u8,
    coord: LocalIdentity,
    token_used: *std.atomic.Value(bool),
    max_attempts: usize,
    timeout_ms: u32,
) !?PeerOutcome {
    var attempts: usize = 0;
    while (attempts < max_attempts) : (attempts += 1) {
        const stream = try server.accept(io);
        if (try serveStream(a, io, stream, code, coord, token_used, timeout_ms)) |outcome| return outcome;
    }
    return null;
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
