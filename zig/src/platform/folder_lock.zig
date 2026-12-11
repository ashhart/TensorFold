//! The directory lease shared by serving, rollback and cache mutation; closing it releases the OS lock.
const std = @import("std");
const platform = @import("sys.zig");

/// The file Windows keeps a folder's lock in, inside the folder (win_lock.zig); POSIX locks the folder itself.
pub const lock_file = ".tensorfold-lock";

/// Whether a folder entry is that lock file: no listing of the folder's own files counts, sweeps or removes it.
pub fn isLockFile(name: []const u8) bool {
    return std.mem.eql(u8, name, lock_file);
}

pub const Lease = struct {
    fd: platform.c.fd_t,

    pub fn release(l: Lease) void {
        _ = platform.c.flock(l.fd, platform.c.LOCK.UN);
        _ = platform.c.close(l.fd);
    }
};

/// Hold a folder as a reader, or exclusively as a writer; fail rather than wait on another process.
pub fn hold(a: std.mem.Allocator, dir: []const u8, exclusive: bool) error{ Busy, Unlockable, OutOfMemory }!Lease {
    return take(a, dir, exclusive, false);
}

/// Hold a regular file path exclusively via `<path>.lock`; fail with Busy when another writer holds it.
pub fn holdFile(a: std.mem.Allocator, io: std.Io, target: []const u8) error{ Busy, Unlockable, OutOfMemory }!Lease {
    if (std.fs.path.dirname(target)) |dir| std.Io.Dir.cwd().createDirPath(io, dir) catch return error.Unlockable;
    const lock_path = try std.fmt.allocPrintSentinel(a, "{s}.lock", .{target}, 0);
    defer a.free(lock_path);
    const fd = platform.c.open(lock_path, .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.Unlockable;
    const rc = platform.c.flock(fd, platform.c.LOCK.EX | platform.c.LOCK.NB);
    if (rc != 0) {
        const why = platform.c.errno(rc);
        _ = platform.c.close(fd);
        return if (why == .AGAIN) error.Busy else error.Unlockable;
    }
    return .{ .fd = fd };
}

/// Check that a selected snapshot is a real folder before taking its lease.
pub fn noFollow(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Lease {
    var checked = try std.Io.Dir.cwd().openDir(io, dir, .{ .follow_symlinks = false });
    defer checked.close(io);
    return take(a, dir, true, true);
}

/// Hold a folder that is not a link exclusively; `wait` waits for another process instead of failing Busy.
pub fn holdWriter(path: [:0]const u8, wait: bool) error{ Busy, Unlockable }!Lease {
    return lock(path, true, true, wait);
}

fn take(a: std.mem.Allocator, dir: []const u8, exclusive: bool, no_follow: bool) error{ Busy, Unlockable, OutOfMemory }!Lease {
    const path = try a.dupeSentinel(u8, dir, 0);
    defer a.free(path);
    return lock(path, exclusive, no_follow, false);
}

fn lock(path: [:0]const u8, exclusive: bool, no_follow: bool, wait: bool) error{ Busy, Unlockable }!Lease {
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true, .NOFOLLOW = no_follow }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.Unlockable;
    const kind: c_int = if (exclusive) platform.c.LOCK.EX else platform.c.LOCK.SH;
    while (true) {
        const rc = platform.c.flock(fd, kind | @as(c_int, if (wait) 0 else platform.c.LOCK.NB));
        if (rc == 0) return .{ .fd = fd };
        const why = platform.c.errno(rc);
        if (why == .INTR) continue;
        _ = platform.c.close(fd);
        return if (why == .AGAIN) error.Busy else error.Unlockable;
    }
}
