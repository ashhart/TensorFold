//! #2349: a session's own prompt-cache scope, reached only with its token; a bundle carries id and token digest.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const Id = [16]u8;
pub const Token = [32]u8;
pub const Digest = [32]u8;

/// A scope's token is honoured this long after the scope is made (or adopted from a bundle).
pub const lifetime_ns: i96 = 24 * std.time.ns_per_hour;

/// Why a handover request is refused: its HTTP status and the code a client sees. Never a quiet prefill.
pub const Refusal = enum {
    not_found,
    denied,
    foreign_build,
    corrupt,
    not_loaded,
    no_state,

    pub fn status(r: Refusal) u16 {
        return switch (r) {
            .not_found, .no_state => 404,
            .denied => 403,
            .foreign_build, .not_loaded => 409,
            .corrupt => 422,
        };
    }

    pub fn code(r: Refusal) []const u8 {
        return switch (r) {
            .not_found => "handover_not_found",
            .denied => "handover_denied",
            .foreign_build => "handover_foreign_build",
            .corrupt => "handover_corrupt",
            .not_loaded => "handover_not_loaded",
            .no_state => "handover_no_state",
        };
    }
};

/// A new scope's id and token: the token is shown to its session once and never kept.
pub const Made = struct { id: Id, token: Token, scope: u64 };

/// The scope a request's id and token reach, or why not.
pub const Checked = union(enum) { scope: u64, refused: Refusal };

const Kept = struct { id: Id, digest: Digest, scope: u64, expires: i96 };

pub const Registry = struct {
    mutex: std.Io.Mutex = .init,
    kept: std.ArrayList(Kept) = .empty,
    next: u64 = 1, // scope values; 0 is the shared cache and is never handed out

    pub fn deinit(r: *Registry, gpa: Allocator) void {
        r.kept.deinit(gpa);
    }

    /// A session's first request asked for a scope: a fresh id, token and scope value.
    pub fn make(r: *Registry, gpa: Allocator, io: std.Io, now: i96) !Made {
        var made: Made = .{ .id = undefined, .token = undefined, .scope = 0 };
        io.random(&made.id);
        io.random(&made.token);
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        made.scope = r.take();
        try r.kept.append(gpa, .{ .id = made.id, .digest = digestOf(made.token), .scope = made.scope, .expires = now + lifetime_ns });
        return made;
    }

    /// An imported bundle's scope on this server; a second import of the same id keeps its scope value.
    pub fn adopt(r: *Registry, gpa: Allocator, io: std.Io, id: Id, digest: Digest, now: i96) !u64 {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        if (r.index(id)) |i| {
            if (!std.crypto.timing_safe.eql(Digest, r.kept.items[i].digest, digest)) return error.HandoverIdTaken;
            r.kept.items[i].expires = now + lifetime_ns;
            return r.kept.items[i].scope;
        }
        const scope = r.take();
        try r.kept.append(gpa, .{ .id = id, .digest = digest, .scope = scope, .expires = now + lifetime_ns });
        return scope;
    }

    /// The scope `id` names, if `token` is its own and the scope hasn't expired.
    pub fn check(r: *Registry, io: std.Io, id: Id, token: Token, now: i96) Checked {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        const i = r.index(id) orelse return .{ .refused = .not_found };
        const k = r.kept.items[i];
        if (!std.crypto.timing_safe.eql(Digest, k.digest, digestOf(token))) return .{ .refused = .denied };
        if (now >= k.expires) return .{ .refused = .denied };
        return .{ .scope = k.scope };
    }

    /// Forget `id` (its token checked first): the scope value, so its cache entries and bundle can go too.
    pub fn drop(r: *Registry, io: std.Io, id: Id, token: Token) Checked {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        const i = r.index(id) orelse return .{ .refused = .not_found };
        if (!std.crypto.timing_safe.eql(Digest, r.kept.items[i].digest, digestOf(token))) return .{ .refused = .denied };
        const scope = r.kept.items[i].scope;
        _ = r.kept.swapRemove(i);
        return .{ .scope = scope };
    }

    /// Scopes whose time ran out, removed; their values appended to `out` for the cache to drop.
    pub fn expire(r: *Registry, gpa: Allocator, io: std.Io, now: i96, out: *std.ArrayList(u64)) !void {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        var i: usize = 0;
        while (i < r.kept.items.len) {
            if (now < r.kept.items[i].expires) {
                i += 1;
                continue;
            }
            try out.append(gpa, r.kept.items[i].scope);
            _ = r.kept.swapRemove(i);
        }
    }

    fn index(r: *const Registry, id: Id) ?usize {
        for (r.kept.items, 0..) |k, i| if (std.mem.eql(u8, &k.id, &id)) return i;
        return null;
    }

    fn take(r: *Registry) u64 {
        const s = r.next;
        r.next += 1;
        return s;
    }
};

pub fn digestOf(token: Token) Digest {
    var d: Digest = undefined;
    Sha256.hash(&token, &d, .{});
    return d;
}

/// A fixed-size value from its lowercase or uppercase hex spelling (null: wrong length or not hex).
pub fn parseHex(comptime T: type, spelled: []const u8) ?T {
    var out: T = undefined;
    if (spelled.len != out.len * 2) return null;
    _ = std.fmt.hexToBytes(&out, spelled) catch return null;
    return out;
}

pub fn hex(bytes: anytype) [bytes.len * 2]u8 {
    return std.fmt.bytesToHex(bytes, .lower);
}

test "a scope is reached only with its own unexpired token" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var r: Registry = .{};
    defer r.deinit(gpa);
    const a = try r.make(gpa, io, 0);
    const b = try r.make(gpa, io, 0);
    try std.testing.expect(a.scope != 0 and b.scope != 0 and a.scope != b.scope);
    try std.testing.expectEqual(Checked{ .scope = a.scope }, r.check(io, a.id, a.token, 1));
    try std.testing.expectEqual(Checked{ .refused = .denied }, r.check(io, a.id, b.token, 1));
    var unknown = a.id;
    unknown[0] ^= 0xff;
    try std.testing.expectEqual(Checked{ .refused = .not_found }, r.check(io, unknown, a.token, 1));
    try std.testing.expectEqual(Checked{ .refused = .denied }, r.check(io, a.id, a.token, lifetime_ns));
}

test "an adopted bundle keeps its id and digest under a scope of this server's own" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var home: Registry = .{};
    defer home.deinit(gpa);
    var away: Registry = .{ .next = 40 };
    defer away.deinit(gpa);
    const made = try home.make(gpa, io, 0);
    const scope = try away.adopt(gpa, io, made.id, digestOf(made.token), 5);
    try std.testing.expectEqual(@as(u64, 40), scope);
    try std.testing.expectEqual(Checked{ .scope = 40 }, away.check(io, made.id, made.token, 6));
    try std.testing.expectEqual(scope, try away.adopt(gpa, io, made.id, digestOf(made.token), 7));
    var other = made.token;
    other[3] ^= 1;
    try std.testing.expectError(error.HandoverIdTaken, away.adopt(gpa, io, made.id, digestOf(other), 8));
}

test "drop and expire hand back the scope values to forget" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var r: Registry = .{};
    defer r.deinit(gpa);
    const a = try r.make(gpa, io, 0);
    const b = try r.make(gpa, io, 100);
    try std.testing.expectEqual(Checked{ .refused = .denied }, r.drop(io, a.id, b.token));
    try std.testing.expectEqual(Checked{ .scope = a.scope }, r.drop(io, a.id, a.token));
    try std.testing.expectEqual(Checked{ .refused = .not_found }, r.check(io, a.id, a.token, 1));
    var gone: std.ArrayList(u64) = .empty;
    defer gone.deinit(gpa);
    try r.expire(gpa, io, lifetime_ns + 100, &gone);
    try std.testing.expectEqualSlices(u64, &.{b.scope}, gone.items);
}

test "refusals carry the documented status and code" {
    try std.testing.expectEqual(@as(u16, 409), Refusal.foreign_build.status());
    try std.testing.expectEqual(@as(u16, 409), Refusal.not_loaded.status());
    try std.testing.expectEqualStrings("handover_corrupt", Refusal.corrupt.code());
    try std.testing.expectEqual(@as(u16, 404), Refusal.no_state.status());
}

test "hex round trip, and a bad spelling is null" {
    const t: Token = @splat(0xab);
    const h = hex(t);
    try std.testing.expectEqual(t, parseHex(Token, &h).?);
    try std.testing.expect(parseHex(Token, h[0..10]) == null);
    try std.testing.expect(parseHex(Id, "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz") == null);
}

/// --handover's bundles need POSIX symlink refusal, no-follow opens and owner-only modes: Windows refuses it by name.
pub fn platform() error{HandoverPlatform}!void {
    if (@import("builtin").os.tag == .windows) return error.HandoverPlatform;
}
