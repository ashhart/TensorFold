//! Symlink-safe directory-relative POSIX file primitives (openat/mkdirat with O_NOFOLLOW) for ANE compile caching.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const Allocator = std.mem.Allocator;

const max_copy_chunk: usize = 64 << 10;

pub const FileHash = struct { size: u64, sha: [64]u8 };

pub const DirHandle = struct {
    fd: platform.c.fd_t,
    owned: bool,

    pub fn close(self: DirHandle) void {
        if (comptime builtin.os.tag == .windows) return;
        if (self.owned) _ = platform.c.close(self.fd);
    }
};

pub fn statFd(io: std.Io, fd: platform.c.fd_t) !std.Io.File.Stat {
    const f: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = false } };
    return f.stat(io) catch return error.CacheRead;
}

pub fn isSafeRelPath(rel: []const u8) bool {
    if (rel.len == 0 or rel[0] == '/' or std.mem.indexOfAny(u8, rel, "\\:\x00") != null) return false;
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
        for (seg) |ch| if (ch < 0x20 or ch == 0x7f) return false;
    }
    return true;
}

fn dirExists(a: Allocator, path: []const u8) bool {
    if (comptime builtin.os.tag == .windows) return false;
    const z = a.dupeSentinel(u8, path, 0) catch return false;
    defer a.free(z);
    const o: platform.c.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true };
    const fd = platform.c.open(z, o, @as(platform.c.mode_t, 0));
    if (fd < 0) return false;
    _ = platform.c.close(fd);
    return true;
}

/// Ensures `path` exists as a non-symlink directory with `0700` permissions.
pub fn ensureDir0700(a: Allocator, path: []const u8) !void {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    if (path.len == 0) return error.BadCachePath;
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0 and !std.mem.eql(u8, parent, path) and !dirExists(a, parent)) {
            try ensureDir0700(a, parent);
        }
    }
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const rc = platform.c.mkdir(z, 0o700);
    if (rc != 0 and platform.c.errno(rc) != .EXIST) return error.CacheMkdir;
    const o: platform.c.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true, .NOFOLLOW = true };
    const fd = platform.c.open(z, o, @as(platform.c.mode_t, 0));
    if (fd < 0) {
        const e = platform.c.errno(fd);
        return if (e == .LOOP or e == .NOTDIR) error.CacheSymlink else error.CacheNotDir;
    }
    defer _ = platform.c.close(fd);
    _ = platform.c.fchmod(fd, 0o700);
}

/// Opens a directory descriptor without following a leaf symlink.
pub fn openDirNoFollow(a: Allocator, path: []const u8) !platform.c.fd_t {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const o: platform.c.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true, .NOFOLLOW = true };
    const fd = platform.c.open(z, o, @as(platform.c.mode_t, 0));
    if (fd >= 0) return fd;
    const e = platform.c.errno(fd);
    if (e == .NOENT) return error.CacheMissing;
    if (e == .LOOP or e == .NOTDIR) return error.CacheSymlink;
    return error.CacheIo;
}

/// Fsyncs a directory without following a symlink.
pub fn fsyncDir(a: Allocator, dir_path: []const u8) void {
    const fd = openDirNoFollow(a, dir_path) catch return;
    defer _ = platform.c.close(fd);
    _ = platform.c.fsync(fd);
}

pub fn writeAllFd(fd: platform.c.fd_t, data: []const u8) !void {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    var done: usize = 0;
    while (done < data.len) {
        const n = platform.c.write(fd, data.ptr + done, data.len - done);
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n <= 0) return error.CacheWrite;
        done += @intCast(n);
    }
}

pub const RelParent = struct { dir: DirHandle, base: []const u8 };

/// Walks every relative directory component from `root_fd` via openat(O_NOFOLLOW | O_DIRECTORY) / mkdirat.
pub fn openRelParent(a: Allocator, root_fd: platform.c.fd_t, rel: []const u8, create_dirs: bool) !RelParent {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    if (!isSafeRelPath(rel)) return error.CacheCorrupt;
    var cur: DirHandle = .{ .fd = root_fd, .owned = false };
    errdefer cur.close();
    var it = std.mem.splitScalar(u8, rel, '/');
    var prev = it.next() orelse return error.CacheCorrupt;
    while (it.next()) |next_seg| {
        const seg_z = try a.dupeSentinel(u8, prev, 0);
        defer a.free(seg_z);
        if (create_dirs) {
            const rc = platform.c.mkdirat(cur.fd, seg_z, 0o700);
            if (rc != 0 and platform.c.errno(rc) != .EXIST) return error.CacheMkdir;
        }
        const o: platform.c.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true, .NOFOLLOW = true };
        const child_fd = platform.c.openat(cur.fd, seg_z, o, @as(platform.c.mode_t, 0));
        if (child_fd < 0) {
            const e = platform.c.errno(child_fd);
            return if (e == .LOOP or e == .NOTDIR) error.CacheSymlink else error.CacheRead;
        }
        if (create_dirs) _ = platform.c.fchmod(child_fd, 0o700);
        cur.close();
        cur = .{ .fd = child_fd, .owned = true };
        prev = next_seg;
    }
    return .{ .dir = cur, .base = prev };
}

/// Reads a regular file relative to `root_fd`, refusing symlinks at any ancestor or leaf depth.
pub fn readAtNoFollow(a: Allocator, io: std.Io, root_fd: platform.c.fd_t, rel: []const u8, limit: usize) ![]u8 {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    const parent = try openRelParent(a, root_fd, rel, false);
    defer parent.dir.close();
    const base_z = try a.dupeSentinel(u8, parent.base, 0);
    defer a.free(base_z);
    const o: platform.c.O = .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOFOLLOW = true };
    const fd = platform.c.openat(parent.dir.fd, base_z, o, @as(platform.c.mode_t, 0));
    if (fd < 0) {
        const e = platform.c.errno(fd);
        return if (e == .LOOP or e == .NOTDIR) error.CacheSymlink else error.CacheRead;
    }
    defer _ = platform.c.close(fd);
    const st = try statFd(io, fd);
    if (st.kind != .file or st.size > limit) return error.CacheCorrupt;
    const size: usize = @intCast(st.size);
    const buf = try a.alloc(u8, size);
    errdefer a.free(buf);
    var done: usize = 0;
    while (done < size) {
        const n = platform.c.read(fd, buf.ptr + done, size - done);
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n <= 0) return error.CacheRead;
        done += @intCast(n);
    }
    return buf;
}

/// Writes and fsyncs a file relative to `root_fd`, refusing symlinks at every ancestor and leaf component.
pub fn writeAtSynced(
    a: Allocator,
    root_fd: platform.c.fd_t,
    rel: []const u8,
    data: []const u8,
    mode: platform.c.mode_t,
) !void {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    const parent = try openRelParent(a, root_fd, rel, true);
    defer parent.dir.close();
    const base_z = try a.dupeSentinel(u8, parent.base, 0);
    defer a.free(base_z);
    const o: platform.c.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true, .NOFOLLOW = true };
    const fd = platform.c.openat(parent.dir.fd, base_z, o, mode);
    if (fd < 0) {
        const e = platform.c.errno(fd);
        return if (e == .LOOP or e == .NOTDIR) error.CacheSymlink else error.CacheWrite;
    }
    defer _ = platform.c.close(fd);
    _ = platform.c.fchmod(fd, mode);
    try writeAllFd(fd, data);
    if (platform.c.fsync(fd) != 0) return error.CacheWrite;
    _ = platform.c.fsync(parent.dir.fd);
}

/// Streams and SHA-256-hashes `rel` under `src_root_fd` into optional `dst_root_fd` with full O_NOFOLLOW walks.
pub fn streamAndHashRel(
    a: Allocator,
    io: std.Io,
    src_root_fd: platform.c.fd_t,
    rel: []const u8,
    dst_root_fd: ?platform.c.fd_t,
    sync_dst: bool,
) !FileHash {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    const src_parent = try openRelParent(a, src_root_fd, rel, false);
    defer src_parent.dir.close();
    const base_z = try a.dupeSentinel(u8, src_parent.base, 0);
    defer a.free(base_z);
    const ro: platform.c.O = .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOFOLLOW = true };
    const in_fd = platform.c.openat(src_parent.dir.fd, base_z, ro, @as(platform.c.mode_t, 0));
    if (in_fd < 0) {
        const e = platform.c.errno(in_fd);
        return if (e == .LOOP or e == .NOTDIR) error.CacheSymlink else error.CacheRead;
    }
    defer _ = platform.c.close(in_fd);
    const st = statFd(io, in_fd) catch return error.CacheCorrupt;
    if (st.kind != .file) return error.CacheCorrupt;

    var dst_parent: ?RelParent = null;
    defer if (dst_parent) |dp| dp.dir.close();
    var out_fd: ?platform.c.fd_t = null;
    defer if (out_fd) |fd| {
        _ = platform.c.close(fd);
    };
    if (dst_root_fd) |dfd| {
        const dp = try openRelParent(a, dfd, rel, true);
        dst_parent = dp;
        const wo: platform.c.O = .{
            .ACCMODE = .WRONLY,
            .CREAT = true,
            .TRUNC = true,
            .CLOEXEC = true,
            .NOFOLLOW = true,
        };
        const fd = platform.c.openat(dp.dir.fd, base_z, wo, @as(platform.c.mode_t, 0o600));
        if (fd < 0) {
            const e = platform.c.errno(fd);
            return if (e == .LOOP or e == .NOTDIR) error.CacheSymlink else error.CacheWrite;
        }
        _ = platform.c.fchmod(fd, 0o600);
        out_fd = fd;
    }

    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [max_copy_chunk]u8 = undefined;
    var total: u64 = 0;
    while (true) {
        const n = platform.c.read(in_fd, &buf, buf.len);
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n < 0) return error.CacheRead;
        if (n == 0) break;
        const got: usize = @intCast(n);
        hash.update(buf[0..got]);
        if (out_fd) |fd| try writeAllFd(fd, buf[0..got]);
        total += got;
    }
    if (out_fd) |fd| {
        if (sync_dst and platform.c.fsync(fd) != 0) return error.CacheWrite;
    }
    if (sync_dst) if (dst_parent) |dp| {
        _ = platform.c.fsync(dp.dir.fd);
    };
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return .{ .size = total, .sha = std.fmt.bytesToHex(digest, .lower) };
}
