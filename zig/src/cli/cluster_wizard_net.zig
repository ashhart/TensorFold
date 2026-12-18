//! Transport capabilities, endpoint validation, conservative redaction, shell quoting, and mDNS descriptors.
const std = @import("std");

const Allocator = std.mem.Allocator;

pub const default_port: u16 = 7420;
pub const default_host = "127.0.0.1";
pub const scheme_prefix = "tfjoin://v1/";
pub const redacted_placeholder = "[REDACTED]";
pub const mdns_service_type = "_tensorfold-cluster._tcp.local";
pub const max_cluster_name_len: usize = 48;
pub const max_iface_name_len: usize = 32;
pub const max_host_len: usize = 253;
pub const min_ttl_sec: u32 = 30;
pub const max_ttl_sec: u32 = 86_400;

pub const TransportMode = enum {
    auto,
    usb4,
    rdma,
    tcp,

    pub fn parse(raw: []const u8) !TransportMode {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "usb4")) return .usb4;
        if (std.mem.eql(u8, raw, "rdma")) return .rdma;
        if (std.mem.eql(u8, raw, "tcp")) return .tcp;
        return error.InvalidTransport;
    }

    pub fn label(self: TransportMode) []const u8 {
        return @tagName(self);
    }
};

pub const SelectedTransport = enum(u8) {
    rdma = 1,
    thunderbolt = 2,
    nccl = 3,
    tcp = 4,

    pub fn label(self: SelectedTransport) []const u8 {
        return @tagName(self);
    }
};

pub const TransportCaps = struct {
    usb4: bool = false,
    rdma: bool = false,
    nccl: bool = false,
    tcp: bool = true,
    require_auth: bool = true,

    pub const bit_usb4: u16 = 1 << 0;
    pub const bit_rdma: u16 = 1 << 1;
    pub const bit_nccl: u16 = 1 << 2;
    pub const bit_tcp: u16 = 1 << 3;
    pub const bit_require_auth: u16 = 1 << 4;
    pub const known_mask: u16 = bit_usb4 | bit_rdma | bit_nccl | bit_tcp | bit_require_auth;

    pub fn toMask(self: TransportCaps) u16 {
        var m: u16 = 0;
        if (self.usb4) m |= bit_usb4;
        if (self.rdma) m |= bit_rdma;
        if (self.nccl) m |= bit_nccl;
        if (self.tcp) m |= bit_tcp;
        if (self.require_auth) m |= bit_require_auth;
        return m;
    }

    pub fn fromMask(mask: u16) !TransportCaps {
        if ((mask & ~known_mask) != 0) return error.InvalidTransportMask;
        const caps: TransportCaps = .{ .usb4 = (mask & bit_usb4) != 0, .rdma = (mask & bit_rdma) != 0, .nccl = (mask & bit_nccl) != 0, .tcp = (mask & bit_tcp) != 0, .require_auth = (mask & bit_require_auth) != 0 };
        if (!caps.usb4 and !caps.rdma and !caps.nccl and !caps.tcp) return error.InvalidTransportMask;
        return caps;
    }

    pub fn forMode(mode: TransportMode, has_nccl: bool, require_auth: bool) TransportCaps {
        return switch (mode) {
            .auto => .{ .usb4 = true, .rdma = true, .nccl = has_nccl, .tcp = true, .require_auth = require_auth },
            .usb4 => .{ .usb4 = true, .rdma = false, .nccl = false, .tcp = false, .require_auth = require_auth },
            .rdma => .{ .usb4 = false, .rdma = true, .nccl = has_nccl, .tcp = false, .require_auth = require_auth },
            .tcp => .{ .usb4 = false, .rdma = false, .nccl = false, .tcp = true, .require_auth = require_auth },
        };
    }

    pub fn permits(self: TransportCaps, selected: SelectedTransport) bool {
        if (!self.require_auth) return false;
        return switch (selected) {
            .rdma => self.rdma,
            .thunderbolt => self.usb4,
            .nccl => self.nccl,
            .tcp => self.tcp,
        };
    }

    pub fn formatCsv(self: TransportCaps, buf: []u8) ![]const u8 {
        var pos: usize = 0;
        const items = [_]struct { on: bool, name: []const u8 }{
            .{ .on = self.rdma, .name = "rdma" },
            .{ .on = self.usb4, .name = "usb4" },
            .{ .on = self.nccl, .name = "nccl" },
            .{ .on = self.tcp, .name = "tcp" },
        };
        for (items) |it| {
            if (!it.on) continue;
            const sep: usize = if (pos == 0) 0 else 1;
            if (pos + sep + it.name.len > buf.len) return error.NoSpaceLeft;
            if (sep == 1) {
                buf[pos] = ',';
                pos += 1;
            }
            @memcpy(buf[pos .. pos + it.name.len], it.name);
            pos += it.name.len;
        }
        return buf[0..pos];
    }
};

pub const HostKind = enum { ipv4, ipv6, hostname };

pub const Endpoint = struct {
    host: []const u8,
    port: u16,
    kind: HostKind,
    ipv4: [4]u8 = @splat(0),
    ipv6: [16]u8 = @splat(0),

    pub fn isLoopback(self: Endpoint) bool {
        return switch (self.kind) {
            .ipv4 => self.ipv4[0] == 127,
            .ipv6 => isIpv6Loopback(self.ipv6),
            .hostname => std.ascii.eqlIgnoreCase(self.host, "localhost"),
        };
    }

    pub fn isUnspecified(self: Endpoint) bool {
        return switch (self.kind) {
            .ipv4 => std.mem.eql(u8, &self.ipv4, &[_]u8{ 0, 0, 0, 0 }),
            .ipv6 => std.mem.allEqual(u8, &self.ipv6, 0),
            .hostname => false,
        };
    }

    pub fn formatAuthority(self: Endpoint, buf: []u8) ![]const u8 {
        return switch (self.kind) {
            .ipv6 => std.fmt.bufPrint(buf, "[{s}]:{d}", .{ self.host, self.port }),
            .ipv4, .hostname => std.fmt.bufPrint(buf, "{s}:{d}", .{ self.host, self.port }),
        };
    }
};

fn isIpv6Loopback(bytes: [16]u8) bool {
    const loop: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    if (std.mem.eql(u8, &bytes, &loop)) return true;
    const mapped: [12]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff };
    return std.mem.eql(u8, bytes[0..12], &mapped) and bytes[12] == 127;
}

pub fn hasControlChars(s: []const u8) bool {
    for (s) |ch| if (ch < 0x20 or ch == 0x7f) return true;
    return false;
}

pub fn validateClusterName(name: []const u8) !void {
    if (hasControlChars(name) or name.len == 0 or name.len > max_cluster_name_len) return error.InvalidClusterName;
    if (!std.ascii.isAlphanumeric(name[0])) return error.InvalidClusterName;
    if (name[name.len - 1] == '.' or name[name.len - 1] == '-') return error.InvalidClusterName;
    for (name) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.')) return error.InvalidClusterName;
    }
}

pub fn validateIfaceName(iface: []const u8) !void {
    if (hasControlChars(iface) or iface.len == 0 or iface.len > max_iface_name_len) return error.InvalidIface;
    if (!std.ascii.isAlphabetic(iface[0])) return error.InvalidIface;
    for (iface) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.' or ch == ':')) return error.InvalidIface;
    }
}

pub fn parseIpv4(raw: []const u8) ?[4]u8 {
    if (raw.len < 7 or raw.len > 15) return null;
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, raw, '.');
    var idx: usize = 0;
    while (it.next()) |part| {
        if (idx >= 4 or part.len == 0 or part.len > 3) return null;
        if (part.len > 1 and part[0] == '0') return null;
        var val: u16 = 0;
        for (part) |ch| {
            if (!std.ascii.isDigit(ch)) return null;
            val = val * 10 + (ch - '0');
        }
        if (val > 255) return null;
        out[idx] = @intCast(val);
        idx += 1;
    }
    return if (idx == 4) out else null;
}

fn parseHexGroup(part: []const u8) ?u16 {
    if (part.len == 0 or part.len > 4) return null;
    var val: u16 = 0;
    for (part) |ch| {
        const d: u16 = if (ch >= '0' and ch <= '9')
            ch - '0'
        else if (ch >= 'a' and ch <= 'f')
            ch - 'a' + 10
        else if (ch >= 'A' and ch <= 'F')
            ch - 'A' + 10
        else
            return null;
        val = (val << 4) | d;
    }
    return val;
}

fn parseIpv6Half(slice: []const u8, groups: *[8]u16, allow_v4: bool) ?usize {
    if (slice.len == 0) return 0;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, slice, ':');
    while (it.next()) |part| {
        if (part.len == 0) return null;
        if (allow_v4 and std.mem.indexOfScalar(u8, part, '.') != null) {
            if (it.peek() != null or count + 2 > 8) return null;
            const v4 = parseIpv4(part) orelse return null;
            groups[count] = (@as(u16, v4[0]) << 8) | v4[1];
            groups[count + 1] = (@as(u16, v4[2]) << 8) | v4[3];
            return count + 2;
        }
        if (count >= 8) return null;
        groups[count] = parseHexGroup(part) orelse return null;
        count += 1;
    }
    return count;
}

pub fn parseIpv6(raw: []const u8) ?[16]u8 {
    if (raw.len < 2 or raw.len > 45 or hasControlChars(raw)) return null;
    if (std.mem.indexOfScalar(u8, raw, '%') != null) return null;
    var left: [8]u16 = @splat(0);
    var right: [8]u16 = @splat(0);
    var full: [8]u16 = @splat(0);
    if (std.mem.indexOf(u8, raw, "::")) |sep| {
        if (std.mem.indexOf(u8, raw[sep + 2 ..], "::") != null) return null;
        const ln = parseIpv6Half(raw[0..sep], &left, false) orelse return null;
        const rn = parseIpv6Half(raw[sep + 2 ..], &right, true) orelse return null;
        if (ln + rn >= 8) return null;
        for (0..ln) |i| full[i] = left[i];
        for (0..rn) |i| full[8 - rn + i] = right[i];
    } else {
        if ((parseIpv6Half(raw, &full, true) orelse return null) != 8) return null;
    }
    var out: [16]u8 = undefined;
    for (0..8) |i| std.mem.writeInt(u16, out[i * 2 ..][0..2], full[i], .big);
    return out;
}

pub fn parsePort(raw: []const u8) !u16 {
    if (raw.len == 0 or raw.len > 5 or raw[0] == '0') return error.InvalidPort;
    for (raw) |ch| if (!std.ascii.isDigit(ch)) return error.InvalidPort;
    const v = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidPort;
    if (v == 0 or v > 65535) return error.InvalidPort;
    return @intCast(v);
}

pub fn parseTtl(raw: []const u8) !u32 {
    if (raw.len == 0 or raw.len > 6 or raw[0] == '0') return error.InvalidTtl;
    for (raw) |ch| if (!std.ascii.isDigit(ch)) return error.InvalidTtl;
    const v = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidTtl;
    if (v < min_ttl_sec or v > max_ttl_sec) return error.InvalidTtl;
    return v;
}

pub fn checkTimestampRange(issued_at: i64, expires_at: i64) !void {
    if (issued_at < 0 or expires_at < 0) return error.InvalidTimestamp;
    const ttl: i128 = @as(i128, expires_at) - @as(i128, issued_at);
    if (ttl < min_ttl_sec or ttl > max_ttl_sec) return error.InvalidTtl;
}

pub fn checkTimestampWindow(issued_at: i64, expires_at: i64, now_unix_s: i64) !void {
    if (now_unix_s < 0) return error.InvalidTimestamp;
    try checkTimestampRange(issued_at, expires_at);
    if (now_unix_s >= expires_at) return error.TokenExpired;
    if (issued_at > now_unix_s) return error.TokenNotYetValid;
}

fn isValidHostname(raw: []const u8) bool {
    if (raw.len == 0 or raw.len > max_host_len) return false;
    var numeric_only = true;
    for (raw) |ch| {
        if (!std.ascii.isDigit(ch) and ch != '.') {
            numeric_only = false;
            break;
        }
    }
    if (numeric_only) return false;
    var it = std.mem.splitScalar(u8, raw, '.');
    while (it.next()) |label| {
        if (label.len == 0 or label.len > 63) return false;
        if (label[0] == '-' or label[label.len - 1] == '-') return false;
        for (label) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '-') return false;
    }
    return true;
}

pub fn parseHost(raw: []const u8, port: u16) !Endpoint {
    if (port == 0) return error.InvalidPort;
    if (hasControlChars(raw)) return error.ControlCharRejected;
    if (raw.len == 0) return error.InvalidHost;
    if (raw[0] == '[' or raw[raw.len - 1] == ']') {
        if (raw.len < 4 or raw[0] != '[' or raw[raw.len - 1] != ']') return error.InvalidHost;
        const inner = raw[1 .. raw.len - 1];
        const v6 = parseIpv6(inner) orelse return error.InvalidHost;
        return .{ .host = inner, .port = port, .kind = .ipv6, .ipv6 = v6 };
    }
    if (std.mem.indexOfAny(u8, raw, ":[]/?#@ \t") != null) return error.InvalidHost;
    if (parseIpv4(raw)) |v4| return .{ .host = raw, .port = port, .kind = .ipv4, .ipv4 = v4 };
    if (isValidHostname(raw)) return .{ .host = raw, .port = port, .kind = .hostname };
    return error.InvalidHost;
}

pub fn parseEndpoint(authority: []const u8) !Endpoint {
    if (hasControlChars(authority)) return error.ControlCharRejected;
    if (authority.len == 0) return error.InvalidEndpoint;
    if (authority[0] == '[') {
        const close = std.mem.indexOfScalar(u8, authority, ']') orelse return error.InvalidHost;
        if (close + 1 >= authority.len or authority[close + 1] != ':') return error.InvalidHost;
        return parseHost(authority[0 .. close + 1], try parsePort(authority[close + 2 ..]));
    }
    const colon = std.mem.indexOfScalar(u8, authority, ':') orelse return error.InvalidEndpoint;
    if (std.mem.indexOfScalarPos(u8, authority, colon + 1, ':') != null) return error.InvalidHost;
    return parseHost(authority[0..colon], try parsePort(authority[colon + 1 ..]));
}

pub fn enforceJoinAuthPolicy(ep: Endpoint, caps: TransportCaps, authenticated: bool) !void {
    if (ep.isUnspecified()) return error.UnspecifiedCoordinatorHost;
    if (!authenticated and !ep.isLoopback()) return error.AuthRequiredForRemote;
    if (!authenticated or !caps.require_auth) return error.UnauthenticatedDowngradeRejected;
}

pub fn negotiateTransport(coordinator: TransportCaps, joiner: TransportCaps, requested: TransportMode) !SelectedTransport {
    if (!coordinator.require_auth or !joiner.require_auth) return error.UnauthenticatedDowngradeRejected;
    return switch (requested) {
        .rdma => if (coordinator.rdma and joiner.rdma) .rdma else error.TransportMismatch,
        .usb4 => if (coordinator.usb4 and joiner.usb4) .thunderbolt else error.TransportMismatch,
        .tcp => if (coordinator.tcp and joiner.tcp) .tcp else error.TransportMismatch,
        .auto => if (coordinator.rdma and joiner.rdma) .rdma else if (coordinator.usb4 and joiner.usb4) .thunderbolt else if (coordinator.nccl and joiner.nccl) .nccl else if (coordinator.tcp and joiner.tcp) .tcp else error.TransportMismatch,
    };
}

pub const RawTokenFields = struct { endpoint: Endpoint, cid: []const u8, name: []const u8, tr: []const u8, iat: []const u8, exp: []const u8, k: []const u8, tag: []const u8 };

fn assignOnce(slot: *?[]const u8, val: []const u8) !void {
    if (slot.* != null or val.len == 0) return error.InvalidTokenUri;
    slot.* = val;
}

pub fn parseTokenUriParts(raw_uri: []const u8) !RawTokenFields {
    if (hasControlChars(raw_uri)) return error.ControlCharRejected;
    if (!std.mem.startsWith(u8, raw_uri, scheme_prefix)) return error.InvalidTokenUri;
    if (std.mem.indexOfAny(u8, raw_uri, " \t#") != null) return error.InvalidTokenUri;
    const rest = raw_uri[scheme_prefix.len..];
    const q = std.mem.indexOfScalar(u8, rest, '?') orelse return error.InvalidTokenUri;
    if (std.mem.indexOfScalar(u8, rest[0..q], '/') != null) return error.InvalidTokenUri;
    const ep = try parseEndpoint(rest[0..q]);
    if (ep.isUnspecified()) return error.UnspecifiedCoordinatorHost;
    var cid: ?[]const u8 = null;
    var name: ?[]const u8 = null;
    var tr: ?[]const u8 = null;
    var iat: ?[]const u8 = null;
    var exp: ?[]const u8 = null;
    var k: ?[]const u8 = null;
    var tag: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, rest[q + 1 ..], '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return error.InvalidTokenUri;
        const key = pair[0..eq];
        const val = pair[eq + 1 ..];
        if (std.mem.eql(u8, key, "cid")) try assignOnce(&cid, val) else if (std.mem.eql(u8, key, "name")) try assignOnce(&name, val) else if (std.mem.eql(u8, key, "tr")) try assignOnce(&tr, val) else if (std.mem.eql(u8, key, "iat")) try assignOnce(&iat, val) else if (std.mem.eql(u8, key, "exp")) try assignOnce(&exp, val) else if (std.mem.eql(u8, key, "k")) try assignOnce(&k, val) else if (std.mem.eql(u8, key, "tag")) try assignOnce(&tag, val) else return error.InvalidTokenUri;
    }
    return .{ .endpoint = ep, .cid = cid orelse return error.InvalidTokenUri, .name = name orelse return error.InvalidTokenUri, .tr = tr orelse return error.InvalidTokenUri, .iat = iat orelse return error.InvalidTokenUri, .exp = exp orelse return error.InvalidTokenUri, .k = k orelse return error.InvalidTokenUri, .tag = tag orelse return error.InvalidTokenUri };
}

fn isLowerHex(s: []const u8) bool {
    for (s) |ch| if (!((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'))) return false;
    return s.len > 0;
}

pub fn redactUri(a: Allocator, raw_uri: []const u8) ![]u8 {
    const f = parseTokenUriParts(raw_uri) catch return a.dupe(u8, redacted_placeholder);
    if (f.cid.len != 16 or f.tr.len != 4 or !isLowerHex(f.cid) or !isLowerHex(f.tr)) return a.dupe(u8, redacted_placeholder);
    validateClusterName(f.name) catch return a.dupe(u8, redacted_placeholder);
    const mask = std.fmt.parseInt(u16, f.tr, 16) catch return a.dupe(u8, redacted_placeholder);
    _ = TransportCaps.fromMask(mask) catch return a.dupe(u8, redacted_placeholder);
    const iat = std.fmt.parseInt(i64, f.iat, 10) catch return a.dupe(u8, redacted_placeholder);
    const exp = std.fmt.parseInt(i64, f.exp, 10) catch return a.dupe(u8, redacted_placeholder);
    checkTimestampRange(iat, exp) catch return a.dupe(u8, redacted_placeholder);
    var auth_buf: [300]u8 = undefined;
    const authority = f.endpoint.formatAuthority(&auth_buf) catch return a.dupe(u8, redacted_placeholder);
    return std.fmt.allocPrint(a, "{s}{s}?cid={s}&name={s}&tr={x:0>4}&iat={d}&exp={d}&k={s}&tag={s}", .{ scheme_prefix, authority, f.cid, f.name, mask, iat, exp, redacted_placeholder, redacted_placeholder });
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub const AuditEvent = enum {
    cluster_init,
    cluster_join_dry_run,
    cluster_join_attempt,
    cluster_join_verified,
    cluster_join_rejected,
    cluster_status,

    pub fn parse(raw: []const u8) ?AuditEvent {
        return std.meta.stringToEnum(AuditEvent, raw);
    }

    pub fn label(self: AuditEvent) []const u8 {
        return @tagName(self);
    }
};

fn hasSecretLikeRun(s: []const u8) bool {
    var run: usize = 0;
    for (s) |ch| {
        if (std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '+' or ch == '/' or ch == '=') {
            run += 1;
            if (run >= 20) return true;
        } else run = 0;
    }
    return false;
}

fn sanitizeAuditDetail(raw: []const u8) []const u8 {
    if (raw.len == 0 or raw.len > 120 or hasControlChars(raw)) return redacted_placeholder;
    const markers = [_][]const u8{ "tfjoin://", "k=", "tag=", "key=", "mac=", "auth=", "secret", "token=", "bearer", "password", "@" };
    for (markers) |m| if (containsIgnoreCase(raw, m)) return redacted_placeholder;
    return if (hasSecretLikeRun(raw)) redacted_placeholder else raw;
}

fn formatAuditJsonRaw(a: Allocator, safe_event: []const u8, raw_uri: []const u8, cluster_id_hex: []const u8, detail: []const u8) ![]u8 {
    const safe_uri = try redactUri(a, raw_uri);
    defer a.free(safe_uri);
    const safe_cid = if (std.mem.eql(u8, cluster_id_hex, "none") or (cluster_id_hex.len == 16 and isLowerHex(cluster_id_hex))) cluster_id_hex else redacted_placeholder;
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try std.json.Stringify.value(.{ .event = safe_event, .cluster_id = safe_cid, .token_uri = safe_uri, .token_secret = redacted_placeholder, .detail = sanitizeAuditDetail(detail) }, .{}, &out.writer);
    return out.toOwnedSlice();
}

pub fn formatAuditEventJson(a: Allocator, event: AuditEvent, raw_uri: []const u8, cluster_id_hex: []const u8, detail: []const u8) ![]u8 {
    return formatAuditJsonRaw(a, event.label(), raw_uri, cluster_id_hex, detail);
}

pub fn formatAuditLogJson(a: Allocator, event: []const u8, raw_uri: []const u8, cluster_id_hex: []const u8, detail: []const u8) ![]u8 {
    const safe_event = if (AuditEvent.parse(event)) |ev| ev.label() else redacted_placeholder;
    return formatAuditJsonRaw(a, safe_event, raw_uri, cluster_id_hex, detail);
}

pub fn formatJoinCommand(a: Allocator, uri: []const u8) ![]u8 {
    if (hasControlChars(uri) or std.mem.indexOfScalar(u8, uri, '\'') != null) return error.InvalidTokenUri;
    return std.fmt.allocPrint(a, "tensorfold cluster join '{s}'", .{uri});
}

pub fn formatError(err: anyerror) []const u8 {
    return switch (err) {
        error.UnknownSubcommand => "unknown cluster subcommand (expected init, join, or status)",
        error.UnknownFlag => "unknown command-line flag",
        error.MissingFlagValue => "flag requires a value",
        error.MissingToken => "cluster join requires a join token URI",
        error.UnexpectedArgument => "unexpected positional argument",
        error.InvalidPort => "port must be a decimal integer from 1 to 65535 without leading zeros",
        error.InvalidTtl => "ttl must be between 30 and 86400 seconds",
        error.InvalidTimestamp => "join token timestamp is out of range",
        error.InvalidTransport => "transport must be auto, usb4, rdma, or tcp",
        error.InvalidTransportMask => "join token advertises an invalid transport capability mask",
        error.InvalidClusterName => "cluster name must be 1..48 safe identifier characters",
        error.InvalidIface => "interface name must start with a letter and use safe characters",
        error.InvalidHost => "invalid coordinator host or IPv6 bracket syntax",
        error.InvalidEndpoint => "coordinator endpoint must be host:port or [ipv6]:port",
        error.UnspecifiedCoordinatorHost => "coordinator host cannot be unspecified (all-zeros IPv4 or ::)",
        error.ControlCharRejected => "control characters are not permitted in cluster arguments or URIs",
        error.InvalidTokenUri, error.InvalidTokenEncoding => "malformed join token URI",
        error.InvalidTokenMac => "join token HMAC verification failed",
        error.TokenExpired => "join token has expired; run tensorfold cluster init to mint a fresh token",
        error.TokenNotYetValid => "join token issued_at is ahead of the local clock",
        error.AuthRequiredForRemote => "non-loopback cluster peers require authenticated join tokens",
        error.UnauthenticatedDowngradeRejected => "unauthenticated transport downgrade rejected",
        error.TransportMismatch => "no compatible transport between coordinator and joining node",
        error.PeerUnavailable => "coordinator peer exchange is unavailable or unreachable",
        error.PeerAuthFailed => "mutual coordinator handshake verification failed",
        error.CoordinatorNotInitialized => "coordinator has no active issued cluster credentials",
        error.ClusterIdMismatch => "coordinator cluster ID does not match join token",
        error.NoPendingChallenge => "no active coordinator handshake challenge to confirm",
        else => "cluster wizard operation failed",
    };
}

pub const MdnsDescriptor = struct {
    cluster_name: []const u8,
    cluster_id_hex: [16]u8,
    host: []const u8,
    port: u16,
    caps: TransportCaps,
    expires_at: i64,

    pub fn serviceType() []const u8 {
        return mdns_service_type;
    }

    pub fn formatInstance(self: MdnsDescriptor, buf: []u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}.{s}", .{ self.cluster_name, mdns_service_type });
    }

    pub fn encodeTxtWire(self: MdnsDescriptor, a: Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var csv_buf: [64]u8 = undefined;
        const tr_csv = try self.caps.formatCsv(&csv_buf);
        var cid_buf: [24]u8 = undefined;
        var name_buf: [64]u8 = undefined;
        var tr_buf: [72]u8 = undefined;
        var exp_buf: [32]u8 = undefined;
        const entries = [_][]const u8{
            "v=1",
            try std.fmt.bufPrint(&cid_buf, "cid={s}", .{self.cluster_id_hex}),
            try std.fmt.bufPrint(&name_buf, "name={s}", .{self.cluster_name}),
            try std.fmt.bufPrint(&tr_buf, "tr={s}", .{tr_csv}),
            "auth=hmac-sha256",
            try std.fmt.bufPrint(&exp_buf, "exp={d}", .{self.expires_at}),
        };
        for (entries) |entry| {
            if (entry.len > 255) return error.TxtRecordTooLong;
            try out.append(a, @intCast(entry.len));
            try out.appendSlice(a, entry);
        }
        return out.toOwnedSlice(a);
    }

    pub fn formatTxtLine(self: MdnsDescriptor, w: *std.Io.Writer) !void {
        var csv_buf: [64]u8 = undefined;
        const tr_csv = try self.caps.formatCsv(&csv_buf);
        try w.print("{s}.{s} TXT \"v=1\" \"cid={s}\" \"name={s}\" \"tr={s}\" \"auth=hmac-sha256\" \"exp={d}\"", .{ self.cluster_name, mdns_service_type, self.cluster_id_hex, self.cluster_name, tr_csv, self.expires_at });
    }
};
