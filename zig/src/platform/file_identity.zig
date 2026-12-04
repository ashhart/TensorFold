//! Bounded fingerprints of serving code and external kernel files.
const std = @import("std");

pub const Cache = struct {
    locked: std.atomic.Value(bool) = .init(false),
    valid: bool = false,
    size: @FieldType(std.Io.File.Stat, "size") = 0,
    inode: @FieldType(std.Io.File.Stat, "inode") = 0,
    mtime: @FieldType(std.Io.File.Stat, "mtime") = undefined,
    ctime: @FieldType(std.Io.File.Stat, "ctime") = undefined,
    digest: [32]u8 = @splat(0),

    fn acquire(self: *Cache) void {
        while (self.locked.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn release(self: *Cache) void {
        self.locked.store(false, .release);
    }

    /// Returns the cached SHA-256 when `file`'s stamps match; otherwise hashes `file` and refreshes the cache.
    pub fn hashFile(self: *Cache, io: std.Io, file: std.Io.File, maximum: u64) ![32]u8 {
        const st = try file.stat(io);
        if (st.size > maximum) return error.IdentityFileTooLarge;
        self.acquire();
        const hit: ?[32]u8 = if (self.valid and self.size == st.size and self.inode == st.inode and
            std.meta.eql(self.mtime, st.mtime) and std.meta.eql(self.ctime, st.ctime)) self.digest else null;
        self.release();
        if (hit) |d| return d;

        const computed = try hashUntil(io, file, maximum, null);
        const after = try file.stat(io);
        if (st.size != after.size or st.inode != after.inode or
            !std.meta.eql(st.mtime, after.mtime) or !std.meta.eql(st.ctime, after.ctime))
            return error.IdentityFileChanged;
        self.acquire();
        self.valid = true;
        self.size = after.size;
        self.inode = after.inode;
        self.mtime = after.mtime;
        self.ctime = after.ctime;
        self.digest = computed;
        self.release();
        return computed;
    }
};

var running_cache: Cache = .{};

pub fn hash(io: std.Io, path: []const u8, maximum: u64) ![32]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    return hashFile(io, file, maximum);
}

/// An open file's bytes, checked against its stamps across the read; an open file keeps its inode if its path moves.
pub fn hashFile(io: std.Io, file: std.Io.File, maximum: u64) ![32]u8 {
    return hashUntil(io, file, maximum, null);
}

/// `hashFile`, ending with error.Stopped at the next block once `stop` is set.
pub fn hashUntil(io: std.Io, file: std.Io.File, maximum: u64, stop: ?*const std.atomic.Value(bool)) ![32]u8 {
    const before = try file.stat(io);
    if (before.size > maximum) return error.IdentityFileTooLarge;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [32768]u8 = undefined;
    var at: u64 = 0;
    while (at < before.size) {
        if (stop) |s| if (s.load(.acquire)) return error.Stopped;
        const n = try file.readPositionalAll(io, buf[0..@intCast(@min(buf.len, before.size - at))], at);
        if (n == 0) return error.IdentityFileChanged;
        h.update(buf[0..n]);
        at += n;
    }
    const after = try file.stat(io);
    if (before.size != after.size or before.inode != after.inode or
        !std.meta.eql(before.mtime, after.mtime) or !std.meta.eql(before.ctime, after.ctime))
        return error.IdentityFileChanged;
    return h.finalResult();
}

/// `h`: any hasher with `update(bytes)`, a kept key's Wyhash or a SHA-256.
pub fn bind(h: anytype, digest: [32]u8) void {
    h.update("serving-binary-v1");
    h.update(&digest);
}

/// The running binary includes compiled host code, embedded GPU images, compiler options and snapshot layouts.
pub fn current(h: anytype, a: std.mem.Allocator, io: std.Io) !void {
    bind(h, try running(a, io));
}

/// The running binary's SHA-256, stat-validated against its path so repeated lookups reuse the digest safely.
pub fn running(a: std.mem.Allocator, io: std.Io) ![32]u8 {
    const path = try std.process.executablePathAlloc(io, a);
    defer a.free(path);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    return running_cache.hashFile(io, file, 1 << 31);
}

test "file identity: stat-validated cache reuses unchanged digest and invalidates on rewrite" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "bin", .data = "version-one" });
    var cache: Cache = .{};

    const f1 = try tmp.dir.openFile(t.io, "bin", .{});
    defer f1.close(t.io);
    const d1 = try cache.hashFile(t.io, f1, 1 << 20);
    const d2 = try cache.hashFile(t.io, f1, 1 << 20);
    try t.expectEqualSlices(u8, &d1, &d2);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "bin", .data = "version-two-longer" });
    const f2 = try tmp.dir.openFile(t.io, "bin", .{});
    defer f2.close(t.io);
    const d3 = try cache.hashFile(t.io, f2, 1 << 20);
    const expected = try hashFile(t.io, f2, 1 << 20);
    try t.expect(!std.mem.eql(u8, &d1, &d3));
    try t.expectEqualSlices(u8, &expected, &d3);

    const r1 = try running(t.allocator, t.io);
    const r2 = try running(t.allocator, t.io);
    try t.expectEqualSlices(u8, &r1, &r2);
}
