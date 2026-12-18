//! Versioned binary persistence with SHA-256 integrity for `cluster_wizard.ClusterState`.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const cluster_wizard = @import("cluster_wizard.zig");
const hub = @import("hub.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const magic = "TFCS";
const format_version: u8 = 1;
const max_state_bytes: usize = 64 * 1024;
const max_str_len: usize = 512;
pub const max_peers: usize = 64;

/// Resolves the default user-scoped cluster state file path without introducing new env vars.
pub fn defaultPath(a: Allocator, env: ?*const std.process.Environ.Map) ![]u8 {
    if (hub.homeDir(env)) |home| {
        return std.fs.path.join(a, &.{ home, ".tensorfold", "cluster-state.bin" });
    }
    return a.dupe(u8, ".tensorfold-cluster-state.bin");
}

fn roleToByte(role: cluster_wizard.Role) u8 {
    return switch (role) {
        .uninitialized => 0,
        .coordinator => 1,
        .worker => 2,
    };
}

fn roleFromByte(v: u8) !cluster_wizard.Role {
    return switch (v) {
        0 => .uninitialized,
        1 => .coordinator,
        2 => .worker,
        else => error.InvalidStateFile,
    };
}

fn transportFromByte(v: u8) !cluster_wizard.net.SelectedTransport {
    return switch (v) {
        1 => .rdma,
        2 => .thunderbolt,
        3 => .nccl,
        4 => .tcp,
        else => error.InvalidStateFile,
    };
}

fn appendU16(a: Allocator, buf: *std.ArrayList(u8), v: u16) !void {
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, v, .little);
    try buf.appendSlice(a, &b);
}

fn appendI64(a: Allocator, buf: *std.ArrayList(u8), v: i64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(i64, &b, v, .little);
    try buf.appendSlice(a, &b);
}

fn appendOptStr(a: Allocator, buf: *std.ArrayList(u8), s: ?[]const u8) !void {
    if (s) |text| {
        if (text.len > max_str_len) return error.StateFieldTooLong;
        try buf.append(a, 1);
        try appendU16(a, buf, @intCast(text.len));
        try buf.appendSlice(a, text);
    } else {
        try buf.append(a, 0);
    }
}

fn appendStr(a: Allocator, buf: *std.ArrayList(u8), text: []const u8) !void {
    if (text.len > max_str_len) return error.StateFieldTooLong;
    try appendU16(a, buf, @intCast(text.len));
    try buf.appendSlice(a, text);
}

const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readBytes(self: *Reader, n: usize) ![]const u8 {
        if (self.pos + n > self.data.len) return error.InvalidStateFile;
        const out = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return out;
    }

    fn readU8(self: *Reader) !u8 {
        return (try self.readBytes(1))[0];
    }

    fn readU16(self: *Reader) !u16 {
        const b = try self.readBytes(2);
        return std.mem.readInt(u16, b[0..2], .little);
    }

    fn readI64(self: *Reader) !i64 {
        const b = try self.readBytes(8);
        return std.mem.readInt(i64, b[0..8], .little);
    }

    fn readStrAlloc(self: *Reader, a: Allocator) ![]u8 {
        const len = try self.readU16();
        if (len > max_str_len) return error.InvalidStateFile;
        return a.dupe(u8, try self.readBytes(len));
    }

    fn readOptStrAlloc(self: *Reader, a: Allocator) !?[]u8 {
        return switch (try self.readU8()) {
            0 => null,
            1 => try self.readStrAlloc(a),
            else => error.InvalidStateFile,
        };
    }
};

/// Serializes `state` into an integrity-checked binary buffer; caller must zero and free it.
pub fn encodeAlloc(a: Allocator, state: *const cluster_wizard.ClusterState) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer {
        std.crypto.secureZero(u8, buf.items);
        buf.deinit(a);
    }
    try buf.appendSlice(a, magic);
    try buf.append(a, format_version);
    try buf.append(a, roleToByte(state.role));
    try buf.appendSlice(a, &state.cluster_id);
    try appendU16(a, &buf, state.caps.toMask());
    if (state.selected_transport) |sel| {
        try buf.append(a, 1);
        try buf.append(a, @backingInt(sel));
    } else {
        try buf.append(a, 0);
        try buf.append(a, 0);
    }
    try buf.appendSlice(a, &state.token_fingerprint);
    try appendI64(a, &buf, state.token_issued_at);
    try appendI64(a, &buf, state.token_expires_at);
    const zero_secret: cluster_wizard.Secret = @splat(0);
    if (state.issued_secret) |*s| {
        try buf.append(a, 1);
        try buf.appendSlice(a, s);
    } else {
        try buf.append(a, 0);
        try buf.appendSlice(a, &zero_secret);
    }
    if (state.session_key) |*s| {
        try buf.append(a, 1);
        try buf.appendSlice(a, s);
    } else {
        try buf.append(a, 0);
        try buf.appendSlice(a, &zero_secret);
    }
    try appendOptStr(a, &buf, state.cluster_name);
    try appendOptStr(a, &buf, state.coordinator_authority);
    try appendOptStr(a, &buf, state.iface);
    if (state.peers.items.len > max_peers) return error.TooManyPeers;
    try appendU16(a, &buf, @intCast(state.peers.items.len));
    for (state.peers.items) |p| {
        try appendStr(a, &buf, p.node_name);
        try appendStr(a, &buf, p.endpoint);
        try buf.append(a, @backingInt(p.transport));
        try buf.append(a, if (p.authenticated) 1 else 0);
        try appendI64(a, &buf, p.joined_at);
    }
    var digest: [32]u8 = undefined;
    Sha256.hash(buf.items, &digest, .{});
    try buf.appendSlice(a, &digest);
    return buf.toOwnedSlice(a);
}

/// Decodes and integrity-verifies a persisted binary `ClusterState` into `out`.
pub fn decodeInto(a: Allocator, raw: []const u8, out: *cluster_wizard.ClusterState) !void {
    if (raw.len < magic.len + 1 + 32) return error.InvalidStateFile;
    const body = raw[0 .. raw.len - 32];
    const stored_digest = raw[raw.len - 32 ..];
    var expected: [32]u8 = undefined;
    Sha256.hash(body, &expected, .{});
    if (!std.crypto.timing_safe.eql([32]u8, expected, stored_digest[0..32].*)) return error.CorruptStateFile;

    var r: Reader = .{ .data = body };
    if (!std.mem.eql(u8, try r.readBytes(magic.len), magic)) return error.InvalidStateFile;
    if (try r.readU8() != format_version) return error.UnsupportedStateVersion;

    var next: cluster_wizard.ClusterState = .{};
    errdefer next.deinit(a);
    next.role = try roleFromByte(try r.readU8());
    @memcpy(&next.cluster_id, try r.readBytes(8));
    next.caps = try cluster_wizard.net.TransportCaps.fromMask(try r.readU16());
    const has_sel = try r.readU8();
    const sel_b = try r.readU8();
    next.selected_transport = switch (has_sel) {
        0 => null,
        1 => try transportFromByte(sel_b),
        else => return error.InvalidStateFile,
    };
    @memcpy(&next.token_fingerprint, try r.readBytes(16));
    next.token_issued_at = try r.readI64();
    next.token_expires_at = try r.readI64();
    const has_issued = try r.readU8();
    const issued_bytes = try r.readBytes(32);
    if (has_issued == 1) {
        var s: cluster_wizard.Secret = undefined;
        @memcpy(&s, issued_bytes);
        next.issued_secret = s;
    } else if (has_issued != 0) return error.InvalidStateFile;
    const has_sk = try r.readU8();
    const sk_bytes = try r.readBytes(32);
    if (has_sk == 1) {
        var s: cluster_wizard.Secret = undefined;
        @memcpy(&s, sk_bytes);
        next.session_key = s;
    } else if (has_sk != 0) return error.InvalidStateFile;

    next.cluster_name = try r.readOptStrAlloc(a);
    next.coordinator_authority = try r.readOptStrAlloc(a);
    next.iface = try r.readOptStrAlloc(a);
    const peer_count = try r.readU16();
    if (peer_count > max_peers) return error.InvalidStateFile;
    var i: usize = 0;
    while (i < peer_count) : (i += 1) {
        const node_name = try r.readStrAlloc(a);
        errdefer a.free(node_name);
        const endpoint = try r.readStrAlloc(a);
        errdefer a.free(endpoint);
        const tr = try transportFromByte(try r.readU8());
        const auth_b = try r.readU8();
        if (auth_b > 1) return error.InvalidStateFile;
        const joined_at = try r.readI64();
        try next.peers.append(a, .{
            .node_name = node_name,
            .endpoint = endpoint,
            .transport = tr,
            .authenticated = auth_b == 1,
            .joined_at = joined_at,
        });
    }
    if (r.pos != body.len) return error.InvalidStateFile;
    out.deinit(a);
    out.* = next;
}

/// Loads `ClusterState` from `path`; returns `false` when the file does not exist yet.
pub fn load(a: Allocator, io: std.Io, path: []const u8, out: *cluster_wizard.ClusterState) !bool {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_state_bytes)) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return e,
    };
    defer {
        std.crypto.secureZero(u8, raw);
        a.free(raw);
    }
    try decodeInto(a, raw, out);
    return true;
}

/// Atomically persists `ClusterState` to `path` with owner-only permissions on POSIX.
pub fn save(a: Allocator, io: std.Io, path: []const u8, state: *const cluster_wizard.ClusterState) !void {
    const raw = try encodeAlloc(a, state);
    defer {
        std.crypto.secureZero(u8, raw);
        a.free(raw);
    }
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try cwd.createDirPath(io, parent);
    }
    var rand_tag: [6]u8 = undefined;
    try io.randomSecure(&rand_tag);
    const tmp_path = try std.fmt.allocPrint(a, "{s}.tmp.{s}", .{ path, std.fmt.bytesToHex(rand_tag, .lower) });
    defer a.free(tmp_path);

    const perms: std.Io.File.Permissions = if (comptime builtin.os.tag == .windows)
        .default_file
    else
        std.Io.File.Permissions.fromMode(0o600);
    var file = try cwd.createFile(io, tmp_path, .{ .truncate = true, .permissions = perms });
    errdefer {
        const prev_cp = io.swapCancelProtection(.blocked);
        defer _ = io.swapCancelProtection(prev_cp);
        cwd.deleteFile(io, tmp_path) catch {};
    }
    {
        defer file.close(io);
        try file.writeStreamingAll(io, raw);
    }
    try cwd.rename(tmp_path, cwd, path, io);
}
