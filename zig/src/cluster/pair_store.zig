//! Paired cluster config (0600), strict host/token validation, SHA-256 fingerprints, and key derivation.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const config = @import("config.zig");
const node = @import("node.zig");

const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Hmac = std.crypto.auth.hmac.sha2.HmacSha256;
const b64 = std.base64.url_safe_no_pad;
const c = platform.c;

pub const default_pair_port: u16 = 7498;
pub const min_code_len: usize = 24;
pub const max_code_len: usize = 128;
pub const max_config_bytes: usize = 1 << 20;
pub const redacted = "[REDACTED]";

pub const PairTransport = enum {
    auto,
    roce,
    tb5,
    tcp,

    pub fn parse(text: []const u8) ?PairTransport {
        if (std.mem.eql(u8, text, "auto")) return .auto;
        if (std.mem.eql(u8, text, "roce") or std.mem.eql(u8, text, "cx7") or std.mem.eql(u8, text, "rdma")) return .roce;
        if (std.mem.eql(u8, text, "tb5") or std.mem.eql(u8, text, "thunderbolt")) return .tb5;
        if (std.mem.eql(u8, text, "tcp")) return .tcp;
        return null;
    }

    pub fn label(t: PairTransport) []const u8 {
        return switch (t) {
            .auto => "auto",
            .roce => "roce",
            .tb5 => "tb5",
            .tcp => "tcp",
        };
    }
};

pub const PeerRole = enum {
    coordinator,
    peer,

    pub fn parse(text: []const u8) ?PeerRole {
        if (std.mem.eql(u8, text, "coordinator")) return .coordinator;
        if (std.mem.eql(u8, text, "peer")) return .peer;
        return null;
    }
};

pub const PairedPeer = struct {
    name: []const u8,
    address: []const u8,
    backend: node.Backend,
    role: PeerRole = .peer,
    fingerprint: []const u8 = "",
    transport: PairTransport = .auto,
    port: u16 = default_pair_port,
    memory_gb: ?u64 = null,
    gpu_limit_gb: ?u64 = null,
    library: ?[]const u8 = null,
    bin: ?[]const u8 = null,
    rdma_iface: ?[]const u8 = null,
};

pub const PairedCluster = struct {
    name: []const u8 = "tensorfold",
    transport: PairTransport = .auto,
    rank_secret: []const u8,
    peers: []PairedPeer,
};

pub const StoreError = error{
    InvalidHost,
    InvalidName,
    InvalidCode,
    InvalidModel,
    InvalidIface,
    InvalidFingerprint,
    InvalidConfigPath,
    SymlinkRefused,
    NotRegularFile,
    PermissionsTooOpen,
    FileUnreadable,
    FileTooLarge,
    InvalidClusterFile,
};

/// Rejects control chars, whitespace, shell metacharacters, traversal, and unspecified bind addresses.
pub fn validateHost(host: []const u8) StoreError!void {
    if (host.len == 0 or host.len > 253) return error.InvalidHost;
    for (host) |ch| {
        if (ch <= 0x20 or ch >= 0x7f) return error.InvalidHost;
        if (std.mem.indexOfScalar(u8, ";|&$`'\"\\/<>*?!()[]{}~#%@,", ch) != null) {
            if (ch != '[' and ch != ']') return error.InvalidHost;
        }
    }
    if (std.mem.indexOf(u8, host, "..") != null) return error.InvalidHost;
    if (host[0] == '[' or host[host.len - 1] == ']') {
        if (host.len < 4 or host[0] != '[' or host[host.len - 1] != ']') return error.InvalidHost;
        return validateIpv6(host[1 .. host.len - 1]);
    }
    if (std.mem.indexOfScalar(u8, host, ':') != null) return validateIpv6(host);
    if (std.Io.net.Ip4Address.parse(host, 0)) |v4| {
        if (std.mem.eql(u8, &v4.bytes, &[_]u8{ 0, 0, 0, 0 })) return error.InvalidHost;
        return;
    } else |_| {}
    if (host[0] == '.' or host[host.len - 1] == '.' or host[0] == '-' or host[host.len - 1] == '-') return error.InvalidHost;
    var label_len: usize = 0;
    var it = std.mem.splitScalar(u8, host, '.');
    while (it.next()) |lbl| {
        if (lbl.len == 0 or lbl.len > 63 or lbl[0] == '-' or lbl[lbl.len - 1] == '-') return error.InvalidHost;
        for (lbl) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '-') return error.InvalidHost;
        label_len += lbl.len;
    }
    if (label_len == 0) return error.InvalidHost;
}

fn validateIpv6(raw: []const u8) StoreError!void {
    const v6 = std.Io.net.Ip6Address.parse(raw, 0) catch return error.InvalidHost;
    const zeros: [16]u8 = @splat(0);
    if (std.mem.eql(u8, &v6.bytes, &zeros)) return error.InvalidHost;
}

pub fn isLoopbackHost(host: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return true;
    const stripped = if (host.len >= 2 and host[0] == '[' and host[host.len - 1] == ']') host[1 .. host.len - 1] else host;
    if (std.Io.net.Ip4Address.parse(stripped, 0)) |v4| return v4.bytes[0] == 127 else |_| {}
    if (std.Io.net.Ip6Address.parse(stripped, 0)) |v6| {
        const lo = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
        return std.mem.eql(u8, &v6.bytes, &lo);
    } else |_| {}
    return false;
}

/// Validates a pairing code: 24-128 URL-safe base64/hex characters with no control or shell syntax.
pub fn validateCode(code: []const u8) StoreError!void {
    if (code.len < min_code_len or code.len > max_code_len) return error.InvalidCode;
    for (code) |ch| {
        if (!std.ascii.isAlphanumeric(ch) and ch != '-' and ch != '_') return error.InvalidCode;
    }
}

/// Validates an RDMA network interface name (1-32 chars of [A-Za-z0-9._-]).
pub fn validateIface(iface: []const u8) StoreError!void {
    if (iface.len == 0 or iface.len > 32) return error.InvalidIface;
    for (iface) |ch| {
        if (!std.ascii.isAlphanumeric(ch) and ch != '.' and ch != '_' and ch != '-') return error.InvalidIface;
    }
}

/// Validates an absolute executable or shared-library path without control chars.
pub fn validateAbsPath(path: []const u8) StoreError!void {
    if (path.len < 2 or path[0] != '/') return error.InvalidConfigPath;
    for (path) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidConfigPath;
}

/// Validates a model identifier or path argument for `cluster up`.
pub fn validateModelArg(model: []const u8) StoreError!void {
    if (model.len == 0 or model.len > 256) return error.InvalidModel;
    for (model) |ch| {
        if (ch < 0x20 or ch == 0x7f) return error.InvalidModel;
        if (std.mem.indexOfScalar(u8, ";|&$`'\"\n\r", ch) != null) return error.InvalidModel;
    }
}

/// Generates a 32-byte cryptographically random one-time pairing token encoded as 43 base64url chars.
pub fn generateCode(io: std.Io) ![43]u8 {
    var raw: [32]u8 = undefined;
    defer std.crypto.secureZero(u8, &raw);
    try io.randomSecure(&raw);
    var out: [43]u8 = undefined;
    _ = b64.Encoder.encode(&out, &raw);
    return out;
}

/// Computes the SHA-256 fingerprint digest for a pairing token.
pub fn codeFingerprint(code: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    defer std.crypto.secureZero(u8, std.mem.asBytes(&h));
    h.update("TFPAIR-fp-v1\x00");
    h.update(code);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Formats a 32-byte SHA-256 digest as `sha256:xxxx:xxxx:...` (86 bytes total).
pub fn formatFingerprint(digest: *const [32]u8) [86]u8 {
    const hex = std.fmt.bytesToHex(digest.*, .lower);
    var out: [86]u8 = undefined;
    @memcpy(out[0..7], "sha256:");
    var pos: usize = 7;
    for (0..16) |g| {
        if (g > 0) {
            out[pos] = ':';
            pos += 1;
        }
        @memcpy(out[pos .. pos + 4], hex[g * 4 .. g * 4 + 4]);
        pos += 4;
    }
    return out;
}

/// Parses a `sha256:` or plain hex SHA-256 fingerprint (allowing `:` or `-` separators) into 32 bytes.
pub fn parseFingerprint(raw: []const u8) StoreError![32]u8 {
    const body = if (std.mem.startsWith(u8, raw, "sha256:") or std.mem.startsWith(u8, raw, "SHA256:")) raw[7..] else raw;
    var hex: [64]u8 = undefined;
    var n: usize = 0;
    for (body) |ch| {
        if (ch == ':' or ch == '-') continue;
        if (!std.ascii.isHex(ch) or n >= hex.len) return error.InvalidFingerprint;
        hex[n] = std.ascii.toLower(ch);
        n += 1;
    }
    if (n != hex.len) return error.InvalidFingerprint;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, &hex) catch return error.InvalidFingerprint;
    return out;
}

/// Verifies a user-supplied fingerprint against `expected` in constant time.
pub fn verifyFingerprint(expected: *const [32]u8, provided: []const u8) bool {
    var parsed = parseFingerprint(provided) catch return false;
    defer std.crypto.secureZero(u8, &parsed);
    return std.crypto.timing_safe.eql([32]u8, expected.*, parsed);
}

/// Derives a 32-byte shared rank secret from a pairing code for offline 2-command pairing.
pub fn deriveStaticRankKey(code: []const u8) [32]u8 {
    var h = Hmac.init(code);
    defer std.crypto.secureZero(u8, std.mem.asBytes(&h));
    h.update("TFPAIR-rank-static-v1\x00");
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Derives a 32-byte shared rank session key bound to both nonces from an authenticated live pairing.
pub fn deriveSessionRankKey(code: []const u8, coord_nonce: *const [32]u8, peer_nonce: *const [32]u8) [32]u8 {
    var h = Hmac.init(code);
    defer std.crypto.secureZero(u8, std.mem.asBytes(&h));
    h.update("TFPAIR-rank-session-v1\x00");
    h.update(coord_nonce);
    h.update(peer_nonce);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Resolves default `~/.config/tensorfold/cluster.json`, honoring `$XDG_CONFIG_HOME` when set.
pub fn defaultConfigPath(a: Allocator) ![]u8 {
    if (platform.getenv("XDG_CONFIG_HOME")) |xdg| {
        if (xdg.len > 0) return std.fs.path.join(a, &.{ xdg, "tensorfold", "cluster.json" });
    }
    if (platform.getenv("HOME")) |home| {
        if (home.len > 0) return std.fs.path.join(a, &.{ home, ".config", "tensorfold", "cluster.json" });
    }
    return a.dupe(u8, ".tensorfold-cluster.json");
}

/// Resolves the sibling `cluster-rank.key` absolute path alongside `config_path`.
pub fn defaultKeyPath(a: Allocator, io: std.Io, config_path: []const u8) ![]u8 {
    const abs_cfg = if (std.fs.path.isAbsolute(config_path))
        try a.dupe(u8, config_path)
    else
        try std.fs.path.resolve(a, &.{ try std.Io.Dir.cwd().realPathFileAlloc(io, ".", a), config_path });
    const dir = std.fs.path.dirname(abs_cfg) orelse ".";
    return std.fs.path.join(a, &.{ dir, "cluster-rank.key" });
}

fn fdMode(fd: c.fd_t) StoreError!u32 {
    if (builtin.os.tag == .linux) {
        var sx: std.os.linux.Statx = undefined;
        if (c.statx(fd, "", 0x1000, .{ .TYPE = true, .MODE = true }, &sx) != 0) return error.FileUnreadable;
        return sx.mode;
    }
    var st: c.Stat = undefined;
    if (c.fstat(fd, &st) != 0) return error.FileUnreadable;
    return @intCast(st.mode);
}

fn checkPrivateFd(fd: c.fd_t) StoreError!void {
    if (comptime platform.windows) return;
    const m = try fdMode(fd);
    if (m & 0o170000 != 0o100000) return error.NotRegularFile;
    if (m & 0o077 != 0) return error.PermissionsTooOpen;
}

/// Opens `path` without following symlinks and verifies it is a regular owner-only (0600) file.
pub fn verifyPrivateRegularFile(a: Allocator, path: []const u8) StoreError!void {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidConfigPath;
    const path_z = a.dupeSentinel(u8, path, 0) catch return error.FileUnreadable;
    defer a.free(path_z);
    if (comptime platform.windows) {
        const fd = c.open(path_z, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.FileUnreadable;
        _ = c.close(fd);
        return;
    }
    const fd = c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NONBLOCK = true, .NOFOLLOW = true });
    if (fd < 0) {
        if (c.errno(@as(c_int, -1)) == .LOOP) return error.SymlinkRefused;
        return error.FileUnreadable;
    }
    defer _ = c.close(fd);
    try checkPrivateFd(fd);
}

/// Reads an existing regular owner-only (0600) non-symlink file, returning `null` if absent.
pub fn readPrivateFileAlloc(a: Allocator, io: std.Io, path: []const u8, max_bytes: usize) !?[]u8 {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidConfigPath;
    const path_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(path_z);
    if (comptime platform.windows) {
        return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_bytes)) catch |e| switch (e) {
            error.FileNotFound => null,
            else => e,
        };
    }
    const fd = c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NONBLOCK = true, .NOFOLLOW = true });
    if (fd < 0) {
        const err = c.errno(@as(c_int, -1));
        if (err == .NOENT) return null;
        if (err == .LOOP) return error.SymlinkRefused;
        return error.FileUnreadable;
    }
    defer _ = c.close(fd);
    try checkPrivateFd(fd);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const got = c.read(fd, &chunk, chunk.len);
        if (got < 0) return error.FileUnreadable;
        if (got == 0) break;
        const n: usize = @intCast(got);
        if (out.items.len + n > max_bytes) return error.FileTooLarge;
        try out.appendSlice(a, chunk[0..n]);
    }
    return try out.toOwnedSlice(a);
}

fn ensurePrivateParentDir(a: Allocator, io: std.Io, parent: []const u8) !void {
    if (parent.len == 0 or std.mem.eql(u8, parent, ".") or std.mem.eql(u8, parent, "/")) return;
    const cwd = std.Io.Dir.cwd();
    if (cwd.statFile(io, parent, .{})) |_| return else |_| {}
    var missing: std.ArrayList([]const u8) = .empty;
    defer missing.deinit(a);
    var cur: []const u8 = parent;
    while (cur.len > 0 and !std.mem.eql(u8, cur, ".") and !std.mem.eql(u8, cur, "/")) {
        if (cwd.statFile(io, cur, .{})) |_| break else |_| {}
        try missing.append(a, cur);
        cur = std.fs.path.dirname(cur) orelse break;
    }
    var idx = missing.items.len;
    while (idx > 0) {
        idx -= 1;
        const dir_path = missing.items[idx];
        var created = true;
        cwd.createDir(io, dir_path, .default_dir) catch |err| switch (err) {
            error.PathAlreadyExists => created = false,
            else => return err,
        };
        if (created and comptime !platform.windows) {
            const dz = try a.dupeSentinel(u8, dir_path, 0);
            defer a.free(dz);
            _ = c.chmod(dz, 0o700);
        }
    }
}

/// Atomically writes `data` to `path` with mode 0600, setting 0700 only on newly created parent dirs.
pub fn writePrivateFileAtomic(a: Allocator, io: std.Io, path: []const u8, data: []const u8) !void {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidConfigPath;
    if (try readPrivateFileAlloc(a, io, path, max_config_bytes)) |existing| {
        std.crypto.secureZero(u8, existing);
        a.free(existing);
    }
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(path)) |parent| {
        try ensurePrivateParentDir(a, io, parent);
    }
    var tag: [6]u8 = undefined;
    try io.randomSecure(&tag);
    const tmp_path = try std.fmt.allocPrintSentinel(a, "{s}.tmp.{s}", .{ path, std.fmt.bytesToHex(tag, .lower) }, 0);
    defer a.free(tmp_path);
    if (comptime platform.windows) {
        var f = try cwd.createFile(io, tmp_path, .{ .truncate = true });
        {
            defer f.close(io);
            try f.writeStreamingAll(io, data);
        }
        try cwd.rename(tmp_path, cwd, path, io);
        return;
    }
    const fd = c.open(tmp_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }, @as(c.mode_t, 0o600));
    if (fd < 0) return error.FileUnreadable;
    errdefer _ = c.unlink(tmp_path);
    var closed = false;
    defer if (!closed) {
        _ = c.close(fd);
    };
    if (c.fchmod(fd, 0o600) != 0) return error.PermissionsTooOpen;
    var off: usize = 0;
    while (off < data.len) {
        const wrote = c.write(fd, data[off..].ptr, data.len - off);
        if (wrote <= 0) return error.FileUnreadable;
        off += @intCast(wrote);
    }
    _ = c.close(fd);
    closed = true;
    const dst_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(dst_z);
    if (c.rename(tmp_path, dst_z) != 0) return error.FileUnreadable;
}

/// Persists a 32-byte rank key as 64 lowercase hex chars + newline in a strict 0600 file.
pub fn saveRankKey(a: Allocator, io: std.Io, key_path: []const u8, key_bytes: *const [32]u8) !void {
    var hex = std.fmt.bytesToHex(key_bytes.*, .lower);
    defer std.crypto.secureZero(u8, &hex);
    var line: [65]u8 = undefined;
    defer std.crypto.secureZero(u8, &line);
    @memcpy(line[0..64], &hex);
    line[64] = '\n';
    try writePrivateFileAtomic(a, io, key_path, &line);
}

/// Serializes `cluster` as `tensorfold-cluster/1` JSON with pairing metadata and writes it mode 0600.
pub fn saveCluster(a: Allocator, io: std.Io, config_path: []const u8, cluster: PairedCluster) !void {
    if (!config.validName(cluster.name)) return error.InvalidName;
    var buf: std.Io.Writer.Allocating = .init(a);
    defer buf.deinit();
    const w = &buf.writer;
    const cfg_tr = if (cluster.transport == .roce or cluster.transport == .tb5) "mcdma" else "tcp";
    try w.print("{{\n  \"schema\": \"{s}\",\n  \"cluster\": \"{s}\",\n  \"transport\": \"{s}\",\n  \"rank_secret\": ", .{ config.schema, cluster.name, cfg_tr });
    try writeJsonStr(w, cluster.rank_secret);
    try w.writeAll(",\n  \"nodes\": [\n");
    for (cluster.peers, 0..) |p, i| {
        if (!config.validName(p.name)) return error.InvalidName;
        try validateHost(p.address);
        try w.print("    {{ \"name\": \"{s}\", \"address\": ", .{p.name});
        try writeJsonStr(w, p.address);
        try w.print(", \"backend\": \"{s}\"", .{@tagName(p.backend)});
        if (p.memory_gb) |m| try w.print(", \"memory_gb\": {d}", .{m});
        if (p.gpu_limit_gb) |g| try w.print(", \"gpu_limit_gb\": {d}", .{g});
        if (p.library) |lib| {
            try w.writeAll(", \"library\": ");
            try writeJsonStr(w, lib);
        }
        if (p.bin) |b| {
            try w.writeAll(", \"bin\": ");
            try writeJsonStr(w, b);
        }
        try w.print(" }}{s}\n", .{if (i + 1 < cluster.peers.len) "," else ""});
    }
    try w.print("  ],\n  \"pairing\": {{\n    \"preferred_transport\": \"{s}\",\n    \"peers\": {{\n", .{cluster.transport.label()});
    for (cluster.peers, 0..) |p, i| {
        try w.print("      \"{s}\": {{ \"role\": \"{s}\", \"transport\": \"{s}\", \"port\": {d}, \"fingerprint\": ", .{ p.name, @tagName(p.role), p.transport.label(), p.port });
        try writeJsonStr(w, p.fingerprint);
        if (p.rdma_iface) |iface| {
            try w.writeAll(", \"rdma_iface\": ");
            try writeJsonStr(w, iface);
        }
        try w.print(" }}{s}\n", .{if (i + 1 < cluster.peers.len) "," else ""});
    }
    try w.writeAll("    }\n  },\n  \"models\": {}\n}\n");
    try writePrivateFileAtomic(a, io, config_path, buf.written());
}

/// Loads and validates a 0600 paired cluster config; returns `null` when the file does not exist yet.
pub fn loadCluster(a: Allocator, io: std.Io, config_path: []const u8) !?PairedCluster {
    const raw = (try readPrivateFileAlloc(a, io, config_path, max_config_bytes)) orelse return null;
    defer a.free(raw);
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return error.InvalidClusterFile;
    if (root != .object) return error.InvalidClusterFile;
    const o = root.object;
    if (!std.mem.eql(u8, jsonStr(o.get("schema")) orelse "", config.schema)) return error.InvalidClusterFile;
    const name = jsonStr(o.get("cluster")) orelse return error.InvalidClusterFile;
    if (!config.validName(name)) return error.InvalidClusterFile;
    const rank_secret = jsonStr(o.get("rank_secret")) orelse "";
    var pref_tr: PairTransport = .auto;
    var pair_peers: ?std.json.ObjectMap = null;
    if (o.get("pairing")) |pv| if (pv == .object) {
        if (jsonStr(pv.object.get("preferred_transport"))) |pt| pref_tr = PairTransport.parse(pt) orelse .auto;
        if (pv.object.get("peers")) |pp| if (pp == .object) {
            pair_peers = pp.object;
        };
    };
    const nodes_val = o.get("nodes") orelse return error.InvalidClusterFile;
    if (nodes_val != .array) return error.InvalidClusterFile;
    var peers: std.ArrayList(PairedPeer) = .empty;
    for (nodes_val.array.items) |item| {
        if (item != .object) return error.InvalidClusterFile;
        const n = item.object;
        const pname = jsonStr(n.get("name")) orelse return error.InvalidClusterFile;
        const addr = jsonStr(n.get("address")) orelse return error.InvalidClusterFile;
        const bstr = jsonStr(n.get("backend")) orelse return error.InvalidClusterFile;
        if (!config.validName(pname)) return error.InvalidClusterFile;
        try validateHost(addr);
        const backend: node.Backend = if (std.mem.eql(u8, bstr, "cuda")) .cuda else if (std.mem.eql(u8, bstr, "metal")) .metal else return error.InvalidClusterFile;
        var peer: PairedPeer = .{
            .name = try a.dupe(u8, pname),
            .address = try a.dupe(u8, addr),
            .backend = backend,
            .memory_gb = jsonU64(n.get("memory_gb")),
            .gpu_limit_gb = jsonU64(n.get("gpu_limit_gb")),
            .library = if (jsonStr(n.get("library"))) |lib| try a.dupe(u8, lib) else null,
            .bin = if (jsonStr(n.get("bin"))) |b| try a.dupe(u8, b) else null,
        };
        if (pair_peers) |pm| if (pm.get(pname)) |meta| if (meta == .object) {
            if (jsonStr(meta.object.get("role"))) |r| peer.role = PeerRole.parse(r) orelse .peer;
            if (jsonStr(meta.object.get("transport"))) |t| peer.transport = PairTransport.parse(t) orelse .auto;
            if (jsonU64(meta.object.get("port"))) |pt| if (pt >= 1 and pt <= 65535) {
                peer.port = @intCast(pt);
            };
            if (jsonStr(meta.object.get("fingerprint"))) |fp| peer.fingerprint = try a.dupe(u8, fp);
            if (jsonStr(meta.object.get("rdma_iface"))) |iface| {
                try validateIface(iface);
                peer.rdma_iface = try a.dupe(u8, iface);
            }
        };
        if (peer.rdma_iface == null) {
            if (ifaceFromLinks(o.get("links"), pname)) |iface| peer.rdma_iface = try a.dupe(u8, iface);
        }
        try peers.append(a, peer);
    }
    return .{
        .name = try a.dupe(u8, name),
        .transport = pref_tr,
        .rank_secret = try a.dupe(u8, rank_secret),
        .peers = try peers.toOwnedSlice(a),
    };
}

/// Upserts `peer` by name into `existing` (or creates a new slice) in arena `a`.
pub fn upsertPeer(a: Allocator, existing: []const PairedPeer, peer: PairedPeer) ![]PairedPeer {
    var list: std.ArrayList(PairedPeer) = .empty;
    var replaced = false;
    for (existing) |item| {
        if (std.mem.eql(u8, item.name, peer.name)) {
            try list.append(a, peer);
            replaced = true;
        } else {
            try list.append(a, item);
        }
    }
    if (!replaced) try list.append(a, peer);
    return list.toOwnedSlice(a);
}

fn writeJsonStr(w: *std.Io.Writer, s: []const u8) !void {
    try std.json.Stringify.value(s, .{}, w);
}

fn ifaceFromLinks(links_val: ?std.json.Value, node_name: []const u8) ?[]const u8 {
    const arr = links_val orelse return null;
    if (arr != .array) return null;
    for (arr.array.items) |item| {
        if (item != .object) continue;
        const ends = item.object.get("ends") orelse continue;
        if (ends != .array) continue;
        for (ends.array.items) |ev| {
            if (ev != .object) continue;
            if (!std.mem.eql(u8, jsonStr(ev.object.get("node")) orelse "", node_name)) continue;
            const via = jsonStr(ev.object.get("via")) orelse continue;
            const first = std.mem.sliceTo(via, '+');
            const slash = std.mem.indexOfScalar(u8, first, '/') orelse continue;
            const iface = first[0..slash];
            validateIface(iface) catch continue;
            return iface;
        }
    }
    return null;
}

fn jsonStr(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn jsonU64(v: ?std.json.Value) ?u64 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .float => |f| if (f >= 0) @intFromFloat(f) else null,
        else => null,
    };
}
