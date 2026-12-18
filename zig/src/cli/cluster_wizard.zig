//! Two-command cluster join wizard with cryptographic join tokens, mutual peer handshake, and strict redaction.
const std = @import("std");
pub const net = @import("cluster_wizard_net.zig");

const Allocator = std.mem.Allocator;
const Hmac = std.crypto.auth.hmac.sha2.HmacSha256;
const Sha256 = std.crypto.hash.sha2.Sha256;
const b64 = std.base64.url_safe_no_pad;

pub const scheme_prefix = net.scheme_prefix;
pub const default_cluster_name = "tensorfold";
pub const default_ttl_sec: u32 = 900;
pub const min_ttl_sec: u32 = net.min_ttl_sec;
pub const max_ttl_sec: u32 = net.max_ttl_sec;
pub const redacted_placeholder = net.redacted_placeholder;
pub const redactUri = net.redactUri;
pub const AuditEvent = net.AuditEvent;
pub const formatAuditEventJson = net.formatAuditEventJson;
pub const formatAuditLogJson = net.formatAuditLogJson;
pub const formatJoinCommand = net.formatJoinCommand;
pub const formatError = net.formatError;

pub const usage =
    \\usage: tensorfold cluster init [--name NAME] [--iface IFACE] [--port PORT] [--transport auto|usb4|rdma|tcp] [--ttl SEC] [--json]
    \\       tensorfold cluster join <token-or-uri> [--iface IFACE] [--dry-run] [--json]
    \\       tensorfold cluster status [--json]
    \\
;

pub const Secret = [32]u8;
pub const Mac = [32]u8;
pub const ClusterId = [8]u8;
pub const Nonce = [32]u8;
pub const HandshakeRole = enum(u8) { coordinator = 'C', joiner = 'J' };
pub const Role = enum { uninitialized, coordinator, worker };

pub const InitArgs = struct { name: []const u8 = default_cluster_name, host: ?[]const u8 = null, iface: ?[]const u8 = null, port: u16 = net.default_port, transport: net.TransportMode = .auto, ttl_sec: u32 = default_ttl_sec, json: bool = false };
pub const JoinArgs = struct { token_uri: []const u8, iface: ?[]const u8 = null, dry_run: bool = false, json: bool = false };
pub const StatusArgs = struct { json: bool = false };
pub const ParseOptions = struct { allow_port_zero: bool = false };
pub const Command = union(enum) { init: InitArgs, join: JoinArgs, status: StatusArgs };
pub const PeerHello = struct { cluster_id: ClusterId, requested_transport: net.SelectedTransport, joiner_nonce: Nonce, joiner_name: []const u8, joiner_endpoint: []const u8 };
pub const PeerChallenge = struct { coordinator_nonce: Nonce, coordinator_proof: Mac };
pub const PeerConfirm = struct { joiner_proof: Mac };
pub const PeerExchange = struct { ctx: *anyopaque, begin: *const fn (ctx: *anyopaque, hello: PeerHello) anyerror!PeerChallenge, finish: *const fn (ctx: *anyopaque, confirm: PeerConfirm) anyerror!void };

pub const PeerRecord = struct {
    node_name: []u8,
    endpoint: []u8,
    transport: net.SelectedTransport,
    authenticated: bool,
    joined_at: i64,
    pub fn deinit(self: *PeerRecord, a: Allocator) void {
        a.free(self.node_name);
        a.free(self.endpoint);
    }
};

fn hmacParts(secret: *const Secret, parts: []const []const u8) Mac {
    var h = Hmac.init(secret);
    defer std.crypto.secureZero(u8, std.mem.asBytes(&h));
    for (parts) |part| h.update(part);
    var out: Mac = undefined;
    h.final(&out);
    return out;
}

fn keyFingerprintHex(label: []const u8, key: *const Secret) [16]u8 {
    var h = Sha256.init(.{});
    defer std.crypto.secureZero(u8, std.mem.asBytes(&h));
    h.update(label);
    h.update(key);
    var digest: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &digest);
    h.final(&digest);
    return std.fmt.bytesToHex(digest[0..8].*, .lower);
}

pub const ClusterState = struct {
    role: Role = .uninitialized,
    cluster_id: ClusterId = @splat(0),
    cluster_name: ?[]u8 = null,
    coordinator_authority: ?[]u8 = null,
    iface: ?[]u8 = null,
    caps: net.TransportCaps = .{},
    selected_transport: ?net.SelectedTransport = null,
    token_fingerprint: [16]u8 = @splat('0'),
    token_issued_at: i64 = 0,
    token_expires_at: i64 = 0,
    issued_secret: ?Secret = null,
    session_key: ?Secret = null,
    peers: std.ArrayList(PeerRecord) = .empty,

    pub fn deinit(self: *ClusterState, a: Allocator) void {
        if (self.issued_secret) |*s| std.crypto.secureZero(u8, s);
        if (self.session_key) |*s| std.crypto.secureZero(u8, s);
        if (self.cluster_name) |s| a.free(s);
        if (self.coordinator_authority) |s| a.free(s);
        if (self.iface) |s| a.free(s);
        for (self.peers.items) |*p| p.deinit(a);
        self.peers.deinit(a);
        self.* = .{};
    }

    pub fn hasSessionKey(self: *const ClusterState) bool {
        return self.session_key != null;
    }

    pub fn sessionFingerprintHex(self: *const ClusterState) ?[16]u8 {
        if (self.session_key) |*sk| return keyFingerprintHex("TFJOIN-sk-fp-v1\x00", sk);
        return null;
    }

    pub fn installSessionKey(self: *ClusterState, key: *const Secret) void {
        if (self.session_key) |*old| std.crypto.secureZero(u8, old);
        self.session_key = key.*;
    }

    pub fn addPeer(self: *ClusterState, a: Allocator, node_name: []const u8, endpoint: []const u8, transport: net.SelectedTransport, authenticated: bool, joined_at: i64) !void {
        try net.validateClusterName(node_name);
        _ = try net.parseEndpoint(endpoint);
        const dup_name = try a.dupe(u8, node_name);
        errdefer a.free(dup_name);
        const dup_ep = try a.dupe(u8, endpoint);
        errdefer a.free(dup_ep);
        try self.peers.append(a, .{ .node_name = dup_name, .endpoint = dup_ep, .transport = transport, .authenticated = authenticated, .joined_at = joined_at });
    }

    fn applyMeta(self: *ClusterState, a: Allocator, role: Role, tok: *const JoinToken, iface: ?[]const u8, selected: ?net.SelectedTransport, retain_secret: bool, session: ?*const Secret) !void {
        var auth_buf: [300]u8 = undefined;
        const authority = try tok.endpoint().formatAuthority(&auth_buf);
        const dup_name = try a.dupe(u8, tok.cluster_name);
        errdefer a.free(dup_name);
        const dup_auth = try a.dupe(u8, authority);
        errdefer a.free(dup_auth);
        const dup_iface = if (iface) |v| try a.dupe(u8, v) else null;
        errdefer if (dup_iface) |v| a.free(v);
        if (self.role != role or !std.mem.eql(u8, &self.cluster_id, &tok.cluster_id)) {
            for (self.peers.items) |*p| p.deinit(a);
            self.peers.clearRetainingCapacity();
        }
        if (self.issued_secret) |*s| std.crypto.secureZero(u8, s);
        if (self.session_key) |*s| std.crypto.secureZero(u8, s);
        if (self.cluster_name) |s| a.free(s);
        if (self.coordinator_authority) |s| a.free(s);
        if (self.iface) |s| a.free(s);
        self.role = role;
        self.cluster_id = tok.cluster_id;
        self.cluster_name = dup_name;
        self.coordinator_authority = dup_auth;
        self.iface = dup_iface;
        self.caps = tok.caps;
        self.selected_transport = selected;
        self.token_fingerprint = tok.fingerprintHex();
        self.token_issued_at = tok.issued_at;
        self.token_expires_at = tok.expires_at;
        self.issued_secret = if (retain_secret) tok.secret else null;
        self.session_key = if (session) |sk| sk.* else null;
    }
};

pub const CoordinatorAcceptor = struct {
    a: Allocator,
    io: std.Io,
    state: *ClusterState,
    now_unix_s: ?i64 = null,
    pending: ?Pending = null,

    const Pending = struct { cluster_id: ClusterId, transport: net.SelectedTransport, joiner_nonce: Nonce, coordinator_nonce: Nonce, name_buf: [net.max_cluster_name_len]u8 = @splat(0), name_len: usize = 0, ep_buf: [300]u8 = @splat(0), ep_len: usize = 0 };

    pub fn deinit(self: *CoordinatorAcceptor) void {
        self.clearPending();
    }

    fn clearPending(self: *CoordinatorAcceptor) void {
        if (self.pending) |*p| {
            std.crypto.secureZero(u8, &p.joiner_nonce);
            std.crypto.secureZero(u8, &p.coordinator_nonce);
        }
        self.pending = null;
    }

    pub fn exchange(self: *CoordinatorAcceptor) PeerExchange {
        const Adapter = struct {
            fn b(ctx: *anyopaque, hello: PeerHello) anyerror!PeerChallenge {
                return @as(*CoordinatorAcceptor, @ptrCast(@alignCast(ctx))).begin(hello);
            }
            fn f(ctx: *anyopaque, confirm: PeerConfirm) anyerror!void {
                return @as(*CoordinatorAcceptor, @ptrCast(@alignCast(ctx))).finish(confirm);
            }
        };
        return .{ .ctx = self, .begin = Adapter.b, .finish = Adapter.f };
    }

    pub fn begin(self: *CoordinatorAcceptor, hello: PeerHello) !PeerChallenge {
        self.clearPending();
        if (self.state.role != .coordinator) return error.CoordinatorNotInitialized;
        const secret = if (self.state.issued_secret) |*s| s else return error.CoordinatorNotInitialized;
        if (!std.mem.eql(u8, &hello.cluster_id, &self.state.cluster_id)) return error.ClusterIdMismatch;
        try net.checkTimestampWindow(self.state.token_issued_at, self.state.token_expires_at, currentUnixSeconds(self.io, self.now_unix_s));
        if (!self.state.caps.require_auth) return error.UnauthenticatedDowngradeRejected;
        if (!self.state.caps.permits(hello.requested_transport)) return error.TransportMismatch;
        try net.validateClusterName(hello.joiner_name);
        _ = try net.parseEndpoint(hello.joiner_endpoint);
        const zero: Nonce = @splat(0);
        if (std.crypto.timing_safe.eql(Nonce, hello.joiner_nonce, zero)) return error.PeerAuthFailed;
        var c_nonce: Nonce = undefined;
        defer std.crypto.secureZero(u8, &c_nonce);
        try self.io.randomSecure(&c_nonce);
        if (std.crypto.timing_safe.eql(Nonce, c_nonce, hello.joiner_nonce)) return error.PeerAuthFailed;
        const c_proof = handshakeProof(secret, .coordinator, hello.cluster_id, hello.requested_transport, &hello.joiner_nonce, &c_nonce, hello.joiner_name, hello.joiner_endpoint);
        self.pending = .{ .cluster_id = hello.cluster_id, .transport = hello.requested_transport, .joiner_nonce = hello.joiner_nonce, .coordinator_nonce = c_nonce };
        const pend = &self.pending.?;
        @memcpy(pend.name_buf[0..hello.joiner_name.len], hello.joiner_name);
        pend.name_len = hello.joiner_name.len;
        @memcpy(pend.ep_buf[0..hello.joiner_endpoint.len], hello.joiner_endpoint);
        pend.ep_len = hello.joiner_endpoint.len;
        return .{ .coordinator_nonce = c_nonce, .coordinator_proof = c_proof };
    }

    pub fn finish(self: *CoordinatorAcceptor, confirm: PeerConfirm) !void {
        const pend = if (self.pending) |*p| p else return error.NoPendingChallenge;
        defer self.clearPending();
        if (self.state.role != .coordinator) return error.CoordinatorNotInitialized;
        const secret = if (self.state.issued_secret) |*s| s else return error.CoordinatorNotInitialized;
        const now = currentUnixSeconds(self.io, self.now_unix_s);
        try net.checkTimestampWindow(self.state.token_issued_at, self.state.token_expires_at, now);
        if (!verifyHandshakeProof(secret, .joiner, pend.cluster_id, pend.transport, &pend.coordinator_nonce, &pend.joiner_nonce, pend.name_buf[0..pend.name_len], pend.ep_buf[0..pend.ep_len], &confirm.joiner_proof)) return error.PeerAuthFailed;
        var sk = deriveRankSessionKey(secret, pend.cluster_id, &pend.coordinator_nonce, &pend.joiner_nonce);
        defer std.crypto.secureZero(u8, &sk);
        try self.state.addPeer(self.a, pend.name_buf[0..pend.name_len], pend.ep_buf[0..pend.ep_len], pend.transport, true, now);
        self.state.installSessionKey(&sk);
    }
};

pub const RunContext = struct { default_host: []const u8 = net.default_host, local_node_name: []const u8 = "worker", local_endpoint: []const u8 = "127.0.0.1:7421", local_caps: net.TransportCaps = net.TransportCaps.forMode(.auto, false, true), has_nccl: bool = false, now_unix_s: ?i64 = null, peer_exchange: ?PeerExchange = null, state: *ClusterState };

pub const JoinToken = struct {
    version: u8 = 1,
    cluster_id: ClusterId = @splat(0),
    cluster_name: []u8 = &.{},
    host: []u8 = &.{},
    port: u16 = 0,
    host_kind: net.HostKind = .ipv4,
    ipv4: [4]u8 = @splat(0),
    ipv6: [16]u8 = @splat(0),
    caps: net.TransportCaps = .{},
    issued_at: i64 = 0,
    expires_at: i64 = 0,
    secret: Secret = @splat(0),
    mac: Mac = @splat(0),

    fn initOwned(a: Allocator, cid: ClusterId, name: []const u8, ep: net.Endpoint, caps: net.TransportCaps, issued_at: i64, expires_at: i64, secret: *const Secret, mac: *const Mac) !JoinToken {
        const dup_name = try a.dupe(u8, name);
        errdefer a.free(dup_name);
        const dup_host = try a.dupe(u8, ep.host);
        errdefer a.free(dup_host);
        return .{ .version = 1, .cluster_id = cid, .cluster_name = dup_name, .host = dup_host, .port = ep.port, .host_kind = ep.kind, .ipv4 = ep.ipv4, .ipv6 = ep.ipv6, .caps = caps, .issued_at = issued_at, .expires_at = expires_at, .secret = secret.*, .mac = mac.* };
    }

    pub fn deinit(self: *JoinToken, a: Allocator) void {
        std.crypto.secureZero(u8, &self.secret);
        std.crypto.secureZero(u8, &self.mac);
        if (self.cluster_name.len > 0) a.free(self.cluster_name);
        if (self.host.len > 0) a.free(self.host);
        self.* = .{};
    }

    pub fn endpoint(self: *const JoinToken) net.Endpoint {
        return .{ .host = self.host, .port = self.port, .kind = self.host_kind, .ipv4 = self.ipv4, .ipv6 = self.ipv6 };
    }

    pub fn clusterIdHex(self: *const JoinToken) [16]u8 {
        return std.fmt.bytesToHex(self.cluster_id, .lower);
    }

    pub fn fingerprintHex(self: *const JoinToken) [16]u8 {
        return keyFingerprintHex("TFJOIN-fp-v1\x00", &self.secret);
    }

    pub fn isExpired(self: *const JoinToken, now_unix_s: i64) bool {
        return now_unix_s >= self.expires_at;
    }

    pub fn mdnsDescriptor(self: *const JoinToken) net.MdnsDescriptor {
        return .{ .cluster_name = self.cluster_name, .cluster_id_hex = self.clusterIdHex(), .host = self.host, .port = self.port, .caps = self.caps, .expires_at = self.expires_at };
    }

    pub fn encodeUri(self: *const JoinToken, a: Allocator) ![]u8 {
        var auth_buf: [300]u8 = undefined;
        var k_buf: [43]u8 = undefined;
        var tag_buf: [43]u8 = undefined;
        defer std.crypto.secureZero(u8, &k_buf);
        defer std.crypto.secureZero(u8, &tag_buf);
        return std.fmt.allocPrint(a, "{s}{s}?cid={s}&name={s}&tr={x:0>4}&iat={d}&exp={d}&k={s}&tag={s}", .{ scheme_prefix, try self.endpoint().formatAuthority(&auth_buf), self.clusterIdHex(), self.cluster_name, self.caps.toMask(), self.issued_at, self.expires_at, b64.Encoder.encode(&k_buf, &self.secret), b64.Encoder.encode(&tag_buf, &self.mac) });
    }

    pub fn encodeRedactedUri(self: *const JoinToken, a: Allocator) ![]u8 {
        var auth_buf: [300]u8 = undefined;
        return std.fmt.allocPrint(a, "{s}{s}?cid={s}&name={s}&tr={x:0>4}&iat={d}&exp={d}&k={s}&tag={s}", .{ scheme_prefix, try self.endpoint().formatAuthority(&auth_buf), self.clusterIdHex(), self.cluster_name, self.caps.toMask(), self.issued_at, self.expires_at, redacted_placeholder, redacted_placeholder });
    }
};

fn parseFlagVal(args: []const []const u8, idx: *usize, name: []const u8) !?[]const u8 {
    const arg = args[idx.*];
    if (std.mem.eql(u8, arg, name)) {
        if (idx.* + 1 >= args.len) return error.MissingFlagValue;
        idx.* += 1;
        return args[idx.*];
    }
    if (std.mem.startsWith(u8, arg, name) and arg.len > name.len and arg[name.len] == '=') return arg[name.len + 1 ..];
    return null;
}

pub fn parseArgs(raw_args: []const []const u8) !Command {
    return parseArgsWithOptions(raw_args, .{});
}

pub fn parseArgsWithOptions(raw_args: []const []const u8, options: ParseOptions) !Command {
    if (raw_args.len == 0) return error.UnknownSubcommand;
    const args = if (std.mem.eql(u8, raw_args[0], "cluster")) raw_args[1..] else raw_args;
    if (args.len == 0) return error.UnknownSubcommand;
    if (std.mem.eql(u8, args[0], "init")) return .{ .init = try parseInitArgs(args[1..], options) };
    if (std.mem.eql(u8, args[0], "join")) return .{ .join = try parseJoinArgs(args[1..]) };
    if (std.mem.eql(u8, args[0], "status")) return .{ .status = try parseStatusArgs(args[1..]) };
    return error.UnknownSubcommand;
}

fn parseInitArgs(args: []const []const u8, options: ParseOptions) !InitArgs {
    var out: InitArgs = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--json")) {
            out.json = true;
        } else if (try parseFlagVal(args, &i, "--name")) |v| {
            try net.validateClusterName(v);
            out.name = v;
        } else if (try parseFlagVal(args, &i, "--host")) |v| {
            _ = try net.parseHost(v, if (out.port == 0) net.default_port else out.port);
            out.host = v;
        } else if (try parseFlagVal(args, &i, "--iface")) |v| {
            try net.validateIfaceName(v);
            out.iface = v;
        } else if (try parseFlagVal(args, &i, "--port")) |v| {
            out.port = if (options.allow_port_zero and std.mem.eql(u8, v, "0")) 0 else try net.parsePort(v);
        } else if (try parseFlagVal(args, &i, "--transport")) |v| {
            out.transport = try net.TransportMode.parse(v);
        } else if (try parseFlagVal(args, &i, "--ttl")) |v| {
            out.ttl_sec = try net.parseTtl(v);
        } else if (std.mem.startsWith(u8, args[i], "-")) return error.UnknownFlag else return error.UnexpectedArgument;
    }
    return out;
}

fn parseJoinArgs(args: []const []const u8) !JoinArgs {
    var token: ?[]const u8 = null;
    var iface: ?[]const u8 = null;
    var dry_run = false;
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--dry-run")) {
            dry_run = true;
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (try parseFlagVal(args, &i, "--iface")) |v| {
            try net.validateIfaceName(v);
            iface = v;
        } else if (std.mem.startsWith(u8, args[i], "-")) {
            return error.UnknownFlag;
        } else if (token == null) {
            if (net.hasControlChars(args[i])) return error.ControlCharRejected;
            token = args[i];
        } else return error.UnexpectedArgument;
    }
    return .{ .token_uri = token orelse return error.MissingToken, .iface = iface, .dry_run = dry_run, .json = json };
}

fn parseStatusArgs(args: []const []const u8) !StatusArgs {
    var out: StatusArgs = .{};
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--json")) out.json = true else if (std.mem.startsWith(u8, arg, "-")) return error.UnknownFlag else return error.UnexpectedArgument;
    }
    return out;
}

pub fn decodeExact32Into(raw: []const u8, out: *[32]u8) !void {
    errdefer std.crypto.secureZero(u8, out);
    if (raw.len != 43) return error.InvalidTokenEncoding;
    b64.Decoder.decode(out, raw) catch return error.InvalidTokenEncoding;
}

pub fn computeMac(cluster_id: ClusterId, cluster_name: []const u8, ep: net.Endpoint, caps: net.TransportCaps, issued_at: i64, expires_at: i64, secret: *const Secret) !Mac {
    var auth_buf: [300]u8 = undefined;
    const authority = try ep.formatAuthority(&auth_buf);
    var name_len: [2]u8 = undefined;
    var auth_len: [2]u8 = undefined;
    var mask_buf: [2]u8 = undefined;
    var ts_buf: [16]u8 = undefined;
    std.mem.writeInt(u16, &name_len, @intCast(cluster_name.len), .little);
    std.mem.writeInt(u16, &auth_len, @intCast(authority.len), .little);
    std.mem.writeInt(u16, &mask_buf, caps.toMask(), .little);
    std.mem.writeInt(i64, ts_buf[0..8], issued_at, .little);
    std.mem.writeInt(i64, ts_buf[8..16], expires_at, .little);
    return hmacParts(secret, &.{ "TFJOIN-v1\x00", &[_]u8{1}, &cluster_id, &name_len, cluster_name, &auth_len, authority, &mask_buf, &ts_buf });
}

pub fn generateToken(a: Allocator, io: std.Io, opts: InitArgs, host: []const u8, now_unix_s: i64, has_nccl: bool) !JoinToken {
    if (now_unix_s < 0) return error.InvalidTimestamp;
    try net.validateClusterName(opts.name);
    if (opts.iface) |ifn| try net.validateIfaceName(ifn);
    if (opts.ttl_sec < min_ttl_sec or opts.ttl_sec > max_ttl_sec) return error.InvalidTtl;
    const expires_at = std.math.add(i64, now_unix_s, @as(i64, opts.ttl_sec)) catch return error.InvalidTimestamp;
    const ep = try net.parseHost(host, opts.port);
    const caps = net.TransportCaps.forMode(opts.transport, has_nccl, true);
    try net.enforceJoinAuthPolicy(ep, caps, true);
    var cluster_id: ClusterId = undefined;
    try io.randomSecure(&cluster_id);
    var secret: Secret = undefined;
    defer std.crypto.secureZero(u8, &secret);
    try io.randomSecure(&secret);
    var mac = try computeMac(cluster_id, opts.name, ep, caps, now_unix_s, expires_at, &secret);
    defer std.crypto.secureZero(u8, &mac);
    return JoinToken.initOwned(a, cluster_id, opts.name, ep, caps, now_unix_s, expires_at, &secret, &mac);
}

pub fn verifyTokenUri(a: Allocator, raw_uri: []const u8, now_unix_s: i64) !JoinToken {
    if (now_unix_s < 0) return error.InvalidTimestamp;
    const f = try net.parseTokenUriParts(raw_uri);
    if (f.cid.len != 16 or f.tr.len != 4) return error.InvalidTokenUri;
    var cluster_id: ClusterId = undefined;
    _ = std.fmt.hexToBytes(&cluster_id, f.cid) catch return error.InvalidTokenUri;
    try net.validateClusterName(f.name);
    const mask = std.fmt.parseInt(u16, f.tr, 16) catch return error.InvalidTransportMask;
    const caps = try net.TransportCaps.fromMask(mask);
    try net.enforceJoinAuthPolicy(f.endpoint, caps, true);
    const issued_at = std.fmt.parseInt(i64, f.iat, 10) catch return error.InvalidTimestamp;
    const expires_at = std.fmt.parseInt(i64, f.exp, 10) catch return error.InvalidTimestamp;
    try net.checkTimestampRange(issued_at, expires_at);
    var secret: Secret = undefined;
    defer std.crypto.secureZero(u8, &secret);
    try decodeExact32Into(f.k, &secret);
    var got_mac: Mac = undefined;
    defer std.crypto.secureZero(u8, &got_mac);
    try decodeExact32Into(f.tag, &got_mac);
    var expected_mac = try computeMac(cluster_id, f.name, f.endpoint, caps, issued_at, expires_at, &secret);
    defer std.crypto.secureZero(u8, &expected_mac);
    if (!std.crypto.timing_safe.eql(Mac, got_mac, expected_mac)) return error.InvalidTokenMac;
    try net.checkTimestampWindow(issued_at, expires_at, now_unix_s);
    return JoinToken.initOwned(a, cluster_id, f.name, f.endpoint, caps, issued_at, expires_at, &secret, &got_mac);
}

pub fn handshakeProof(secret: *const Secret, role: HandshakeRole, cluster_id: ClusterId, transport: net.SelectedTransport, peer_nonce: *const Nonce, own_nonce: *const Nonce, joiner_name: []const u8, joiner_endpoint: []const u8) Mac {
    var nlen: [2]u8 = undefined;
    var elen: [2]u8 = undefined;
    std.mem.writeInt(u16, &nlen, @intCast(joiner_name.len), .little);
    std.mem.writeInt(u16, &elen, @intCast(joiner_endpoint.len), .little);
    return hmacParts(secret, &.{ "TFJOIN-hs-v2\x00", &[_]u8{@backingInt(role)}, &cluster_id, &[_]u8{@backingInt(transport)}, peer_nonce, own_nonce, &nlen, joiner_name, &elen, joiner_endpoint });
}

pub fn verifyHandshakeProof(secret: *const Secret, role: HandshakeRole, cluster_id: ClusterId, transport: net.SelectedTransport, peer_nonce: *const Nonce, own_nonce: *const Nonce, joiner_name: []const u8, joiner_endpoint: []const u8, got: *const Mac) bool {
    var want = handshakeProof(secret, role, cluster_id, transport, peer_nonce, own_nonce, joiner_name, joiner_endpoint);
    defer std.crypto.secureZero(u8, &want);
    return std.crypto.timing_safe.eql(Mac, got.*, want);
}

pub fn deriveRankSessionKey(secret: *const Secret, cluster_id: ClusterId, coordinator_nonce: *const Nonce, joiner_nonce: *const Nonce) Secret {
    return hmacParts(secret, &.{ "TFJOIN-rank-v1\x00", &cluster_id, coordinator_nonce, joiner_nonce });
}

fn currentUnixSeconds(io: std.Io, override: ?i64) i64 {
    return override orelse std.Io.Clock.real.now(io).toSeconds();
}

fn runInit(a: Allocator, io: std.Io, args: InitArgs, ctx: *RunContext, out: *std.Io.Writer) !void {
    var tok = try generateToken(a, io, args, args.host orelse ctx.default_host, currentUnixSeconds(io, ctx.now_unix_s), ctx.has_nccl);
    defer tok.deinit(a);
    const uri = try tok.encodeUri(a);
    defer {
        std.crypto.secureZero(u8, uri);
        a.free(uri);
    }
    const join_cmd = try formatJoinCommand(a, uri);
    defer {
        std.crypto.secureZero(u8, join_cmd);
        a.free(join_cmd);
    }
    try ctx.state.applyMeta(a, .coordinator, &tok, args.iface, null, true, null);
    const desc = tok.mdnsDescriptor();
    var auth_buf: [300]u8 = undefined;
    var csv_buf: [64]u8 = undefined;
    var inst_buf: [128]u8 = undefined;
    const authority = try tok.endpoint().formatAuthority(&auth_buf);
    const tr_csv = try tok.caps.formatCsv(&csv_buf);
    const cid_hex = tok.clusterIdHex();
    const fp_hex = tok.fingerprintHex();
    if (args.json) {
        try std.json.Stringify.value(.{ .command = "init", .cluster_id = cid_hex[0..], .cluster_name = tok.cluster_name, .endpoint = authority, .iface = args.iface, .transport_caps = tr_csv, .issued_at = tok.issued_at, .expires_at = tok.expires_at, .ttl_sec = args.ttl_sec, .token_fingerprint = fp_hex[0..], .join_command = join_cmd, .join_uri = uri, .mdns = .{ .service_type = net.mdns_service_type, .instance = try desc.formatInstance(&inst_buf), .port = tok.port } }, .{}, out);
        try out.writeByte('\n');
        return;
    }
    try out.print("cluster: {s} (id={s})\ncoordinator: {s} transport={s} expires={d}\njoin: {s}\nmdns: ", .{ tok.cluster_name, cid_hex, authority, tr_csv, tok.expires_at, join_cmd });
    try desc.formatTxtLine(out);
    try out.writeByte('\n');
}

fn runJoin(a: Allocator, io: std.Io, args: JoinArgs, ctx: *RunContext, out: *std.Io.Writer) !void {
    var tok = try verifyTokenUri(a, args.token_uri, currentUnixSeconds(io, ctx.now_unix_s));
    defer tok.deinit(a);
    const selected = try net.negotiateTransport(tok.caps, ctx.local_caps, .auto);
    var session_fp_buf: [16]u8 = undefined;
    var session_fp: ?[]const u8 = null;
    if (!args.dry_run) {
        const ex = ctx.peer_exchange orelse return error.PeerUnavailable;
        var joiner_nonce: Nonce = undefined;
        defer std.crypto.secureZero(u8, &joiner_nonce);
        try io.randomSecure(&joiner_nonce);
        var ch = try ex.begin(ex.ctx, .{ .cluster_id = tok.cluster_id, .requested_transport = selected, .joiner_nonce = joiner_nonce, .joiner_name = ctx.local_node_name, .joiner_endpoint = ctx.local_endpoint });
        defer std.crypto.secureZero(u8, std.mem.asBytes(&ch));
        if (std.crypto.timing_safe.eql(Nonce, ch.coordinator_nonce, joiner_nonce)) return error.PeerAuthFailed;
        if (!verifyHandshakeProof(&tok.secret, .coordinator, tok.cluster_id, selected, &joiner_nonce, &ch.coordinator_nonce, ctx.local_node_name, ctx.local_endpoint, &ch.coordinator_proof)) return error.PeerAuthFailed;
        var j_proof = handshakeProof(&tok.secret, .joiner, tok.cluster_id, selected, &ch.coordinator_nonce, &joiner_nonce, ctx.local_node_name, ctx.local_endpoint);
        defer std.crypto.secureZero(u8, &j_proof);
        try ex.finish(ex.ctx, .{ .joiner_proof = j_proof });
        var sk = deriveRankSessionKey(&tok.secret, tok.cluster_id, &ch.coordinator_nonce, &joiner_nonce);
        defer std.crypto.secureZero(u8, &sk);
        try ctx.state.applyMeta(a, .worker, &tok, args.iface, selected, false, &sk);
        session_fp_buf = keyFingerprintHex("TFJOIN-sk-fp-v1\x00", &sk);
        session_fp = session_fp_buf[0..];
    }
    const redacted_uri = try tok.encodeRedactedUri(a);
    defer a.free(redacted_uri);
    var auth_buf: [300]u8 = undefined;
    const authority = try tok.endpoint().formatAuthority(&auth_buf);
    const cid_hex = tok.clusterIdHex();
    const fp_hex = tok.fingerprintHex();
    const peer_auth = !args.dry_run;
    if (args.json) {
        try std.json.Stringify.value(.{ .command = "join", .dry_run = args.dry_run, .cluster_id = cid_hex[0..], .cluster_name = tok.cluster_name, .endpoint = authority, .iface = args.iface, .transport = selected.label(), .token_valid = true, .peer_authenticated = peer_auth, .authenticated = peer_auth, .session_established = peer_auth, .session_fingerprint = session_fp, .token_fingerprint = fp_hex[0..], .token_secret = redacted_placeholder, .token_uri = redacted_uri }, .{}, out);
        try out.writeByte('\n');
        return;
    }
    const verb = if (args.dry_run) "dry-run token valid (peer auth not run)" else "joined";
    try out.print("{s}: {s} (id={s}) coordinator={s} transport={s} secret={s}\n", .{ verb, tok.cluster_name, cid_hex, authority, selected.label(), redacted_placeholder });
}

fn runStatus(a: Allocator, io: std.Io, args: StatusArgs, ctx: *RunContext, out: *std.Io.Writer) !void {
    const st = ctx.state;
    const now = currentUnixSeconds(io, ctx.now_unix_s);
    const cid_hex = std.fmt.bytesToHex(st.cluster_id, .lower);
    var csv_buf: [64]u8 = undefined;
    const tr_csv = if (st.role == .uninitialized) "" else try st.caps.formatCsv(&csv_buf);
    const token_active = st.role != .uninitialized and now >= st.token_issued_at and now < st.token_expires_at;
    const sel_label: ?[]const u8 = if (st.selected_transport) |s| s.label() else null;
    const sk_fp_arr = st.sessionFingerprintHex();
    const sk_fp: ?[]const u8 = if (sk_fp_arr) |*b| b[0..] else null;
    if (args.json) {
        const JsonPeer = struct { node_name: []const u8, endpoint: []const u8, transport: []const u8, authenticated: bool, joined_at: i64 };
        const peers = try a.alloc(JsonPeer, st.peers.items.len);
        defer a.free(peers);
        for (st.peers.items, 0..) |p, idx| peers[idx] = .{ .node_name = p.node_name, .endpoint = p.endpoint, .transport = p.transport.label(), .authenticated = p.authenticated, .joined_at = p.joined_at };
        try std.json.Stringify.value(.{ .command = "status", .role = @tagName(st.role), .cluster_id = cid_hex[0..], .cluster_name = st.cluster_name, .endpoint = st.coordinator_authority, .iface = st.iface, .transport_caps = tr_csv, .selected_transport = sel_label, .token_active = token_active, .token_expires_at = st.token_expires_at, .token_fingerprint = st.token_fingerprint[0..], .session_established = st.hasSessionKey(), .session_fingerprint = sk_fp, .token_secret = redacted_placeholder, .mdns_service = net.mdns_service_type, .peers = peers }, .{}, out);
        try out.writeByte('\n');
        return;
    }
    try out.print("role: {s}\n", .{@tagName(st.role)});
    if (st.role == .uninitialized) return;
    try out.print("cluster: {s} (id={s})\nendpoint: {s} transport_caps={s} token_active={} session={} secret={s}\npeers: {d}\n", .{ st.cluster_name orelse "", cid_hex, st.coordinator_authority orelse "", tr_csv, token_active, st.hasSessionKey(), redacted_placeholder, st.peers.items.len });
}

pub fn dispatch(a: Allocator, io: std.Io, args: []const []const u8, ctx: *RunContext, out: *std.Io.Writer, err_w: *std.Io.Writer) !u8 {
    const cmd = parseArgs(args) catch |e| {
        try err_w.print("error: {s}\n{s}", .{ formatError(e), usage });
        return 2;
    };
    return dispatchCommand(a, io, cmd, ctx, out, err_w);
}

pub fn dispatchCommand(a: Allocator, io: std.Io, cmd: Command, ctx: *RunContext, out: *std.Io.Writer, err_w: *std.Io.Writer) !u8 {
    const res = switch (cmd) {
        .init => |ia| runInit(a, io, ia, ctx, out),
        .join => |ja| runJoin(a, io, ja, ctx, out),
        .status => |sa| runStatus(a, io, sa, ctx, out),
    };
    res catch |e| {
        try err_w.print("error: {s}\n", .{formatError(e)});
        return 1;
    };
    return 0;
}
