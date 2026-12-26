//! Shared per-file SHA256 cache: bounded records, descriptor identity, locked atomic publication and integrity checks.
const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;
const descriptor = @import("digest_key.zig");
const locks = @import("digest_lock.zig");
pub const Key = descriptor.Key;
pub const max_entries = 1024;
pub const record_size = 128;
pub const max_bytes = 12 + max_entries * record_size + 32;
const magic = "TFDG0001";

pub const Value = struct { sha256: [32]u8, shared: ?[32]u8 = null };
pub const Record = struct { key: Key, value: Value };
pub const Result = struct { key: Key, value: Value, hit: bool };
pub const Cache = struct {
    root: ?[]const u8,
    limit: usize = max_entries,
    /// Only tests pin a volume identity; otherwise a local APFS or Linux file system identity selects its index.
    pin: if (builtin.is_test) ?struct { id: ?[16]u8, broken: bool = false } else void = if (builtin.is_test) null else {},

    fn volumeOf(c: Cache, file: Io.File) !?[16]u8 {
        if (builtin.is_test) if (c.pin) |p| return if (p.broken) error.DigestVolumeFailed else p.id;
        return descriptor.volume(file);
    }

    /// Only an existing verified digest; a miss never reads payloads or creates a cache directory.
    pub fn lookupFile(c: Cache, a: std.mem.Allocator, io: Io, file: Io.File) !?Result {
        return c.lookupFileMode(a, io, file, false);
    }

    /// A previously verified local inode with changed stamps needs verification, never a silent metadata fallback.
    pub fn checkedFile(c: Cache, a: std.mem.Allocator, io: Io, file: Io.File) !?Result {
        return c.lookupFileMode(a, io, file, true);
    }

    fn lookupFileMode(c: Cache, a: std.mem.Allocator, io: Io, file: Io.File, refuse_stale: bool) !?Result {
        if (!descriptor.persistent or c.root == null) return null;
        if (c.limit == 0 or c.limit > max_entries) return error.BadDigestCacheLimit;
        const id = try c.volumeOf(file);
        var stale = false;
        if (id) |v| {
            const own = try volumeRoot(a, c.root.?, v);
            defer a.free(own);
            if (try find(a, io, file, own, id, false, &stale)) |hit| return hit;
        }
        if (try find(a, io, file, c.root.?, null, false, &stale)) |hit| return hit;
        return if (refuse_stale and stale) error.DigestFileChanged else null;
    }

    pub fn lookup(c: Cache, a: std.mem.Allocator, io: Io, path: []const u8) !?Result {
        if (c.root == null) return null;
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const before = try Key.of(file, io);
        const got = try c.lookupFile(a, io, file);
        try validate(io, path, file, before);
        return got;
    }

    /// Publish a digest computed while writing bytes, checked against the completed file's descriptor identity.
    pub fn remember(c: Cache, a: std.mem.Allocator, io: Io, path: []const u8, key: Key, sha256: [32]u8) !void {
        if (c.root == null) return;
        const Known = struct {
            io: Io,
            key: Key,
            sha256: [32]u8,
            pub fn read(k: @This(), file: Io.File, _: u64) !Value {
                if (!k.key.equal(try Key.of(file, k.io))) return error.DigestFileChanged;
                return .{ .sha256 = k.sha256 };
            }
        };
        const got = try c.fetch(a, io, path, false, Known{ .io = io, .key = key, .sha256 = sha256 }, false);
        if (!got.key.equal(key) or !std.mem.eql(u8, &got.value.sha256, &sha256)) return error.DigestFileChanged;
    }

    pub fn get(c: Cache, a: std.mem.Allocator, io: Io, path: []const u8, need_shared: bool, loader: anytype) !Result {
        return c.fetch(a, io, path, need_shared, loader, true);
    }

    /// Without borrow, an exact shared record only has to agree with the verified bytes that a UUID volume records.
    fn fetch(c: Cache, a: std.mem.Allocator, io: Io, path: []const u8, need_shared: bool, loader: anytype, borrow: bool) !Result {
        if (c.limit == 0 or c.limit > max_entries) return error.BadDigestCacheLimit;
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const before = try Key.of(file, io);
        if (comptime !descriptor.persistent) {
            const result = try compute(io, path, file, before, loader);
            if (need_shared and result.value.shared == null) return error.DigestProjectionMissing;
            return result;
        }
        if (c.root == null) {
            const result = try compute(io, path, file, before, loader);
            if (need_shared and result.value.shared == null) return error.DigestProjectionMissing;
            return result;
        }
        const id = try c.volumeOf(file);
        const own = if (id) |v| try volumeRoot(a, c.root.?, v) else null;
        defer if (own) |p| a.free(p);
        const root = own orelse c.root.?;
        const key = stored(before, id);
        var work_lock = try locks.Guard.open(io, root, locks.stripe(before));
        defer work_lock.close(io);
        {
            var index = try locks.Guard.open(io, root, null);
            defer index.close(io);
            try validate(io, path, file, before);
            var records = try load(a, io, index.dir);
            defer records.deinit(a);
            for (records.items) |e| if (e.key.equal(key) and (!need_shared or e.value.shared != null)) {
                try validate(io, path, file, before);
                return .{ .key = before, .value = e.value, .hit = true };
            };
        }
        var stale = false;
        var known: ?Value = null;
        if (own != null) if (try find(a, io, file, c.root.?, null, need_shared, &stale)) |hit| {
            try validate(io, path, file, before);
            if (borrow) return hit;
            known = hit.value;
        };
        var result = try compute(io, path, file, before, loader);
        if (need_shared and result.value.shared == null) return error.DigestProjectionMissing;
        if (known) |v| if (!std.mem.eql(u8, &v.sha256, &result.value.sha256)) return error.DigestFileChanged;
        var index = try locks.Guard.open(io, root, null);
        defer index.close(io);
        try validate(io, path, file, before);
        var records = try load(a, io, index.dir);
        defer records.deinit(a);
        for (records.items) |e| if (e.key.equal(key) and result.value.shared == null) {
            result.value.shared = e.value.shared;
        };
        var i: usize = 0;
        while (i < records.items.len) {
            const k = records.items[i].key;
            if (k.device == key.device and k.inode == key.inode) {
                _ = records.orderedRemove(i);
            } else i += 1;
        }
        while (records.items.len >= c.limit) _ = records.orderedRemove(0);
        try records.append(a, .{ .key = key, .value = result.value });
        try publish(a, io, index.dir, records.items);
        try validate(io, path, file, before);
        return result;
    }
};

/// A UUID volume's own index; its records clear the device number, which a remount can change.
pub fn volumeRoot(a: std.mem.Allocator, root: []const u8, id: [16]u8) ![]u8 {
    return std.fs.path.join(a, &.{ root, "volumes", &std.fmt.bytesToHex(id, .lower) });
}

fn stored(key: Key, id: ?[16]u8) Key {
    var k = key;
    if (id != null) k.device = 0;
    return k;
}

/// One index's exact record for the open file; a same-inode record with other stamps marks it stale.
fn find(a: std.mem.Allocator, io: Io, file: Io.File, root: []const u8, id: ?[16]u8, need_shared: bool, stale: *bool) !?Result {
    const dir = Io.Dir.cwd().openDir(io, root, .{}) catch |err|
        return if (err == error.FileNotFound) null else err;
    defer dir.close(io);
    const before = try Key.of(file, io);
    var records = try load(a, io, dir);
    defer records.deinit(a);
    if (!before.equal(try Key.of(file, io))) return error.DigestFileChanged;
    const key = stored(before, id);
    for (records.items) |e| if (e.key.equal(key) and (!need_shared or e.value.shared != null))
        return .{ .key = before, .value = e.value, .hit = true };
    for (records.items) |e| if (e.key.device == key.device and e.key.inode == key.inode and !e.key.equal(key)) {
        stale.* = true;
    };
    return null;
}

fn compute(io: Io, path: []const u8, file: Io.File, before: Key, loader: anytype) !Result {
    const value = try loader.read(file, before.size);
    try validate(io, path, file, before);
    return .{ .key = before, .value = value, .hit = false };
}

fn validate(io: Io, path: []const u8, file: Io.File, before: Key) !void {
    if (!before.equal(try Key.of(file, io))) return error.DigestFileChanged;
    const now = try Io.Dir.cwd().openFile(io, path, .{});
    defer now.close(io);
    if (!before.equal(try Key.of(now, io))) return error.DigestFileChanged;
}

pub fn defaultRoot(a: std.mem.Allocator, home: []const u8) ![]u8 {
    if (home.len == 0 or !std.fs.path.isAbsolute(home)) return error.CacheHomeMissing;
    return std.fs.path.join(a, &.{ home, ".cache", "tensorfold", "file-digests", "v1" });
}

pub fn environmentRoot(a: std.mem.Allocator) !?[]u8 {
    if (builtin.is_test) return null;
    const home = std.c.getenv("HOME") orelse return null;
    return defaultRoot(a, std.mem.span(home)) catch |err| switch (err) {
        error.CacheHomeMissing => null,
        else => return err,
    };
}

/// Generated packs must not evict source digests used by their own input identity.
pub fn generatedRoot(a: std.mem.Allocator, root: []const u8) ![]u8 {
    return std.fs.path.join(a, &.{ root, "generated" });
}

fn load(a: std.mem.Allocator, io: Io, dir: Io.Dir) !std.ArrayList(Record) {
    const bytes = dir.readFileAlloc(io, "index.bin", a, .limited(max_bytes)) catch |err| switch (err) {
        error.FileNotFound => return .empty,
        error.StreamTooLong => return error.CorruptDigestCache,
        else => return err,
    };
    defer a.free(bytes);
    return decode(a, bytes);
}

pub fn decode(a: std.mem.Allocator, bytes: []const u8) !std.ArrayList(Record) {
    if (bytes.len < 44 or !std.mem.eql(u8, bytes[0..8], magic)) return error.CorruptDigestCache;
    const count = std.mem.readInt(u32, bytes[8..12], .little);
    if (count > max_entries or bytes.len != 12 + @as(usize, count) * record_size + 32) return error.CorruptDigestCache;
    var checksum: [32]u8 = undefined;
    Sha256.hash(bytes[0 .. bytes.len - 32], &checksum, .{});
    if (!std.mem.eql(u8, &checksum, bytes[bytes.len - 32 ..])) return error.CorruptDigestCache;
    var records: std.ArrayList(Record) = .empty;
    errdefer records.deinit(a);
    for (0..count) |i| {
        const b = bytes[12 + i * record_size ..][0..record_size];
        if (b[120] > 1 or !std.mem.allEqual(u8, b[121..], 0) or
            (b[120] == 0 and !std.mem.allEqual(u8, b[88..120], 0))) return error.CorruptDigestCache;
        const k = Key{ .device = std.mem.readInt(u64, b[0..8], .little), .inode = std.mem.readInt(u64, b[8..16], .little), .size = std.mem.readInt(u64, b[16..24], .little), .mtime = std.mem.readInt(i128, b[24..40], .little), .ctime = std.mem.readInt(i128, b[40..56], .little) };
        for (records.items) |other| if (other.key.equal(k)) return error.CorruptDigestCache;
        try records.append(a, .{ .key = k, .value = .{ .sha256 = b[56..88].*, .shared = if (b[120] == 1) b[88..120].* else null } });
    }
    return records;
}

pub fn encode(a: std.mem.Allocator, records: []const Record) ![]u8 {
    if (records.len > max_entries) return error.BadDigestCacheLimit;
    const bytes = try a.alloc(u8, 12 + records.len * record_size + 32);
    errdefer a.free(bytes);
    @memset(bytes, 0);
    @memcpy(bytes[0..8], magic);
    std.mem.writeInt(u32, bytes[8..12], @intCast(records.len), .little);
    for (records, 0..) |e, i| {
        const b = bytes[12 + i * record_size ..][0..record_size];
        std.mem.writeInt(u64, b[0..8], e.key.device, .little);
        std.mem.writeInt(u64, b[8..16], std.math.cast(u64, e.key.inode) orelse return error.DigestCacheUnsupported, .little);
        std.mem.writeInt(u64, b[16..24], e.key.size, .little);
        std.mem.writeInt(i128, b[24..40], e.key.mtime, .little);
        std.mem.writeInt(i128, b[40..56], e.key.ctime, .little);
        @memcpy(b[56..88], &e.value.sha256);
        if (e.value.shared) |shared| {
            b[120] = 1;
            @memcpy(b[88..120], &shared);
        }
    }
    var checksum: [32]u8 = undefined;
    Sha256.hash(bytes[0 .. bytes.len - 32], &checksum, .{});
    @memcpy(bytes[bytes.len - 32 ..], &checksum);
    return bytes;
}

fn publish(a: std.mem.Allocator, io: Io, dir: Io.Dir, records: []const Record) !void {
    const bytes = try encode(a, records);
    defer a.free(bytes);
    defer dir.deleteFile(io, "index.pending") catch {};
    const temp = try dir.createFile(io, "index.pending", .{});
    defer temp.close(io);
    try temp.writePositionalAll(io, bytes, 0);
    try temp.sync(io);
    try dir.rename("index.pending", dir, "index.bin", io);
}
