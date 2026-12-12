//! Bounded-name learned directories: both ranks plan the same identity deletions before either writes.
const std = @import("std");
const platform = @import("sys");
const builtin = @import("builtin");

const windows_test = builtin.is_test and platform.windows;
const UnlinkAt = *const fn (c_int, [*:0]const u8, c_int) callconv(.c) c_int;
const Fsync = *const fn (c_int) callconv(.c) c_int;
/// Windows tests enter these direct Zig boundaries through their exported fault wrappers.
pub var test_unlinkat: if (windows_test) ?UnlinkAt else void = if (windows_test) null else {};
pub var test_fsync: if (windows_test) ?Fsync else void = if (windows_test) null else {};
pub fn rootOf(dir: []const u8) []const u8 {
    return std.fs.path.dirname(dir) orelse ".";
}
fn isCurrent(keep: []const u8, id: u64) bool {
    var name: [16]u8 = undefined;
    const formatted = std.fmt.bufPrint(&name, "{x:0>16}", .{id}) catch unreachable;
    return std.mem.eql(u8, std.fs.path.basename(keep), formatted);
}
pub fn next(root: []const u8, keep: []const u8, after: ?u64) !?u64 {
    const root_fd = openRoot(root);
    if (root_fd < 0) return error.LearnedDirectoryRead;
    defer _ = platform.c.close(root_fd);
    return nextAt(root_fd, keep, after);
}

pub fn nextAt(root_fd: c_int, keep: []const u8, after: ?u64) !?u64 {
    const copy = try cloneDir(root_fd);
    const d = platform.c.fdopendir(copy) orelse {
        _ = platform.c.close(copy);
        return error.LearnedDirectoryRead;
    };
    defer _ = platform.c.closedir(d);
    var out: ?u64 = null;
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (name.len != 16) continue;
        const id = std.fmt.parseInt(u64, name, 16) catch continue;
        if (id == std.math.maxInt(u64)) return error.LearnedDirectoryType;
        if (ent.type != platform.c.DT.DIR) return error.LearnedDirectoryType;
        if (isCurrent(keep, id) or (after != null and id <= after.?)) continue;
        if (out == null or id < out.?) out = id;
    }
    return out;
}
pub fn unlink(file: [:0]const u8) !void {
    const rc = platform.c.unlink(file);
    if (rc != 0 and platform.c.errno(rc) != .NOENT) return error.LearnedUnlink;
    if (rc == 0) platform.atomic_file.syncParent(file) catch return error.LearnedUnlink;
}

fn stateKey(name: []const u8) ?u64 {
    if (name.len < 16) return null;
    for (name[0..16]) |ch| if (!std.ascii.isDigit(ch) and !(ch >= 'a' and ch <= 'f')) return null;
    const suffix = name[16..];
    if (!std.mem.eql(u8, suffix, ".bin") and !std.mem.eql(u8, suffix, ".r0.bin") and !std.mem.eql(u8, suffix, ".r1.bin")) return null;
    return std.fmt.parseInt(u64, name[0..16], 16) catch null;
}

fn stagedAs(name: []const u8, base: []const u8) bool {
    const staged = platform.atomic_file.stagedBy(name) orelse return false;
    return std.mem.eql(u8, staged.file, base);
}
fn partName(name: []const u8) bool {
    if (std.mem.eql(u8, name, "index.part") or std.mem.eql(u8, name, "pending.part") or std.mem.eql(u8, name, "used.part")) return true;
    if (std.mem.endsWith(u8, name, ".part") and stateKey(name[0 .. name.len - 5]) != null) return true;
    if (stagedAs(name, "index") or stagedAs(name, "pending") or stagedAs(name, "used")) return true;
    const staged = platform.atomic_file.stagedBy(name) orelse return false;
    return stateKey(staged.file) != null;
}
fn staleStage(fd: c_int, name: [*:0]const u8) bool {
    const staged = platform.atomic_file.stagedBy(std.mem.span(name)) orelse return false;
    if (platform.windows) {
        const file = platform.c.openat(fd, name, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
        if (file < 0) return false;
        defer _ = platform.c.close(file);
        var stat: platform.c.Stat = undefined;
        var now: platform.c.timespec = undefined;
        if (platform.c.fstat(file, &stat) != 0 or platform.c.clock_gettime(platform.c.CLOCK.REALTIME, &now) != 0) return false;
        const modified = @as(i128, stat.mtime().sec) * std.time.ns_per_s + @as(i128, stat.mtime().nsec);
        const current = @as(i128, now.sec) * std.time.ns_per_s + @as(i128, now.nsec);
        return modified < current - 86_400 * std.time.ns_per_s;
    }
    if (platform.c.kill(staged.pid, @fromBackingInt(@intCast(0))) == 0) return false;
    return platform.c.errno(-1) == .SRCH;
}

fn identityName(name: []const u8) bool {
    if (name.len != 16) return false;
    for (name) |ch| if (!std.ascii.isDigit(ch) and !(ch >= 'a' and ch <= 'f')) return false;
    return true;
}

fn unlinkRaw(fd: c_int, name: [*:0]const u8) c_int {
    if (comptime windows_test) if (test_unlinkat) |hook| return hook(fd, name, 0);
    return platform.c.unlinkat(fd, name, 0);
}
fn syncRaw(fd: c_int) c_int {
    if (comptime windows_test) if (test_fsync) |hook| return hook(fd);
    return platform.c.fsync(fd);
}
fn unlinkAt(fd: c_int, name: [*:0]const u8) !void {
    const rc = unlinkRaw(fd, name);
    if (rc != 0 and platform.c.errno(rc) != .NOENT) return error.LearnedUnlink;
}
fn syncFd(fd: c_int) !void {
    while (true) {
        const rc = syncRaw(fd);
        if (rc == 0) return;
        if (platform.c.errno(rc) == .INTR) continue;
        return error.LearnedUnlink;
    }
}

fn openRoot(root: []const u8) c_int {
    var buf: [1100]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&buf, "{s}", .{root}, 0) catch return -1;
    return platform.c.open(path, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
}

fn cloneDir(fd: c_int) !c_int {
    // Reopen "." for an independent readdir offset; descriptor duplication would share it.
    const copy = platform.c.openat(fd, ".", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    return if (copy < 0) error.LearnedDirectoryRead else copy;
}

fn openIdentity(root_fd: c_int, id: u64) c_int {
    var leaf_buf: [17]u8 = undefined;
    const leaf = std.fmt.bufPrintSentinel(&leaf_buf, "{x:0>16}", .{id}, 0) catch unreachable;
    return platform.c.openat(root_fd, leaf, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
}

/// The identity lock on an already-open identity directory, never waiting; false when a live server holds it.
fn lockFd(fd: c_int) !bool {
    while (true) {
        const rc = platform.c.flock(fd, platform.c.LOCK.EX | platform.c.LOCK.NB);
        if (rc == 0) return true;
        const why = platform.c.errno(rc);
        if (why == .INTR) continue;
        return if (why == .AGAIN) false else error.LearnedLock;
    }
}

/// An identity's lock, an flock on its directory (no file): one server learns, indexes or sweeps it; null when busy.
pub fn lockIdentity(dir: [:0]const u8, wait: bool) !?platform.folder_lock.Lease {
    return platform.folder_lock.holdWriter(dir, wait) catch |err| return if (err == error.Busy) null else error.LearnedLock;
}

/// The open's wait for another server's learn: a learn is bounded disk writes, so a writer held past this is wedged.
pub const open_wait_ms: u64 = 600_000;

/// An identity's lock for an open, after any other server's learn, logged while waiting; LearnedBusy past `limit_ms`.
pub fn lockForOpen(dir: [:0]const u8, limit_ms: u64) !platform.folder_lock.Lease {
    if (try lockIdentity(dir, false)) |l| return l;
    const quiet = @import("builtin").is_test;
    if (!quiet) std.log.info("--learn: {s} is held by another server's learn; waiting for it (at most {d} s)", .{ dir, limit_ms / 1000 });
    var waited: u64 = 0;
    while (waited < limit_ms) : (waited += 50) {
        const nap: platform.c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
        _ = platform.c.nanosleep(&nap, null);
        if (try lockIdentity(dir, false)) |l| return l;
        if (!quiet and waited > 0 and waited % 60_000 == 0) std.log.info("--learn: still waiting for {s} ({d} s)", .{ dir, waited / 1000 });
    }
    return error.LearnedBusy;
}

/// Stale .part files go: `own` (its lock the caller's) and other identities no live server holds; links never followed.
pub fn cleanupParts(root: []const u8, own: []const u8) !void {
    var buf: [1100]u8 = undefined;
    const fd = platform.c.open(try std.fmt.bufPrintSentinel(&buf, "{s}", .{root}, 0), .{ .ACCMODE = .RDONLY, .DIRECTORY = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.LearnedDirectoryRead;
    return cleanupPartsFd(fd, own);
}

/// The caller keeps `root_fd`; cleanup iterates an independent descriptor pinned to the same directory.
pub fn cleanupPartsAt(root_fd: c_int, own: []const u8) !void {
    return cleanupPartsFd(try cloneDir(root_fd), own);
}

fn cleanupPartsFd(fd: c_int, own: []const u8) !void {
    const d = platform.c.fdopendir(fd) orelse {
        _ = platform.c.close(fd);
        return error.LearnedDirectoryRead;
    };
    defer _ = platform.c.closedir(d);
    var root_changed = false;
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (ent.type == platform.c.DT.REG) {
            if (std.mem.eql(u8, name, "clock.part") or (stagedAs(name, "clock") and staleStage(fd, @ptrCast(&ent.name)))) {
                try unlinkAt(fd, @ptrCast(&ent.name));
                root_changed = true;
                continue;
            }
        }
        if (!identityName(name)) continue;
        if (ent.type != platform.c.DT.DIR) return error.LearnedDirectoryType;
        const sub_fd = platform.c.openat(fd, @ptrCast(&ent.name), .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
        if (sub_fd < 0) return error.LearnedDirectoryRead;
        // another identity a live server holds is left alone; the flock goes when closedir closes sub_fd
        if (!std.mem.eql(u8, std.fs.path.basename(own), name) and !(lockFd(sub_fd) catch false)) {
            _ = platform.c.close(sub_fd);
            continue;
        }
        const sub = platform.c.fdopendir(sub_fd) orelse {
            _ = platform.c.close(sub_fd);
            return error.LearnedDirectoryRead;
        };
        {
            defer _ = platform.c.closedir(sub);
            var changed = false;
            while (platform.c.readdir(sub)) |file| {
                const file_name = std.mem.sliceTo(&file.name, 0);
                if (file.type == platform.c.DT.REG and partName(file_name)) {
                    if (stagedAs(file_name, "used") and !staleStage(sub_fd, @ptrCast(&file.name))) continue;
                    try unlinkAt(sub_fd, @ptrCast(&file.name));
                    changed = true;
                }
            }
            if (changed) try syncFd(sub_fd);
        }
    }
    if (root_changed) try syncFd(fd);
}

/// Payloads have no token metadata to recover a lost index entry; only exact owned, unreferenced names go.
pub fn removeUnindexed(gpa: std.mem.Allocator, dir: [:0]const u8, metas: anytype) !void {
    var indexed: std.AutoHashMapUnmanaged(u64, void) = .empty; // whole before any unlink
    defer indexed.deinit(gpa);
    try indexed.ensureTotalCapacity(gpa, std.math.cast(u32, metas.len) orelse return error.OutOfMemory);
    for (metas) |x| indexed.putAssumeCapacity(x.key, {});
    const fd = platform.c.open(dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.LearnedDirectoryRead;
    const d = platform.c.fdopendir(fd) orelse {
        _ = platform.c.close(fd);
        return error.LearnedDirectoryRead;
    };
    defer _ = platform.c.closedir(d);
    var changed = false;
    while (platform.c.readdir(d)) |ent| {
        if (ent.type != platform.c.DT.REG) continue;
        const name = std.mem.sliceTo(&ent.name, 0);
        const key = stateKey(name) orelse continue;
        if (indexed.contains(key)) continue;
        try unlinkAt(fd, @ptrCast(&ent.name));
        changed = true;
    }
    if (changed) try syncFd(fd);
}
pub fn bytes(dir: [:0]const u8) !u64 {
    const dir_fd = platform.c.open(dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (dir_fd < 0) return if (platform.c.errno(dir_fd) == .NOENT) 0 else error.LearnedDirectoryRead;
    defer _ = platform.c.close(dir_fd);
    return bytesAt(dir_fd);
}

fn bytesAt(dir_fd: c_int) !u64 {
    const copy = try cloneDir(dir_fd);
    const d = platform.c.fdopendir(copy) orelse {
        _ = platform.c.close(copy);
        return error.LearnedDirectoryRead;
    };
    defer _ = platform.c.closedir(d);
    var n: u64 = 0;
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..") or platform.folder_lock.isLockFile(name)) continue;
        if (ent.type != platform.c.DT.REG) return error.LearnedDirectoryType;
        const fd = platform.c.openat(dir_fd, @ptrCast(&ent.name), .{ .ACCMODE = .RDONLY, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
        if (fd < 0) return error.LearnedDirectoryRead;
        const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        _ = platform.c.close(fd);
        if (end < 0) return error.LearnedDirectoryRead;
        n = try std.math.add(u64, n, @intCast(end));
    }
    return n;
}
pub fn fileBytes(file: [:0]const u8) !u64 {
    const fd = platform.c.open(file, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return if (platform.c.errno(fd) == .NOENT) 0 else error.LearnedDirectoryRead;
    defer _ = platform.c.close(fd);
    const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
    if (end < 0) return error.LearnedDirectoryRead;
    return @intCast(end);
}
pub fn otherBytes(root: []const u8, keep: []const u8, id: u64) !u64 {
    const root_fd = openRoot(root);
    if (root_fd < 0) return if (platform.c.errno(root_fd) == .NOENT) 0 else error.LearnedDirectoryRead;
    defer _ = platform.c.close(root_fd);
    return otherBytesAt(root_fd, keep, id);
}

pub fn otherBytesAt(root_fd: c_int, keep: []const u8, id: u64) !u64 {
    if (isCurrent(keep, id)) return 0;
    const dir_fd = openIdentity(root_fd, id);
    if (dir_fd < 0) return if (platform.c.errno(dir_fd) == .NOENT) 0 else error.LearnedDirectoryRead;
    defer _ = platform.c.close(dir_fd);
    return bytesAt(dir_fd);
}

pub fn totalOthers(root: []const u8, keep: []const u8) !u64 {
    var bad: ?u64 = null;
    return sizeOthers(root, keep, &bad);
}
/// totalOthers, with the identity whose bytes could not be read in `bad` (null: the root's listing failed).
pub fn sizeOthers(root: []const u8, keep: []const u8, bad: *?u64) !u64 {
    bad.* = null;
    const root_fd = openRoot(root);
    if (root_fd < 0) return error.LearnedDirectoryRead;
    defer _ = platform.c.close(root_fd);
    return sizeOthersAt(root_fd, keep, bad);
}

pub fn totalOthersAt(root_fd: c_int, keep: []const u8) !u64 {
    var bad: ?u64 = null;
    return sizeOthersAt(root_fd, keep, &bad);
}

pub fn sizeOthersAt(root_fd: c_int, keep: []const u8, bad: *?u64) !u64 {
    var cursor: ?u64 = null;
    var n: u64 = 0;
    while (true) {
        bad.* = null;
        const id = (try nextAt(root_fd, keep, cursor)) orelse return n;
        bad.* = id;
        n = try std.math.add(u64, n, try otherBytesAt(root_fd, keep, id));
        cursor = id;
    }
}

pub fn total(root: []const u8) !u64 {
    return totalOthers(root, "-");
}
pub fn used(root: []const u8, id: u64) !u64 {
    const root_fd = openRoot(root);
    if (root_fd < 0) return if (platform.c.errno(root_fd) == .NOENT) 0 else error.LearnedDirectoryRead;
    defer _ = platform.c.close(root_fd);
    return usedAt(root_fd, id);
}

pub fn usedAt(root_fd: c_int, id: u64) !u64 {
    const dir_fd = openIdentity(root_fd, id);
    if (dir_fd < 0) return if (platform.c.errno(dir_fd) == .NOENT) 0 else error.LearnedDirectoryRead;
    defer _ = platform.c.close(dir_fd);
    const fd = platform.c.openat(dir_fd, "used", .{ .ACCMODE = .RDONLY, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return if (platform.c.errno(fd) == .NOENT) 0 else error.LearnedDirectoryRead;
    defer _ = platform.c.close(fd);
    var n: u64 = 0;
    const data = std.mem.asBytes(&n);
    var done: usize = 0;
    while (done < data.len) {
        const count = platform.c.read(fd, data.ptr + done, data.len - done);
        if (count < 0) {
            if (platform.c.errno(count) == .INTR) continue;
            return error.LearnedDirectoryRead;
        }
        if (count == 0) return 0; // A torn recency hint is oldest; it cannot make a learned payload valid.
        done += @intCast(count);
    }
    return n;
}
/// The folder's lock file (Windows keeps the identity lock in one) goes while this caller holds the lock; held: kept.
pub fn dropLockFile(dir: []const u8) void {
    var buf: [1100]u8 = undefined;
    var dir_buf: [1100]u8 = undefined;
    const file = std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ dir, platform.folder_lock.lock_file }, 0) catch return;
    const fd = platform.c.open(file, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return; // none (POSIX never makes one): nothing to take
    _ = platform.c.close(fd);
    const z = std.fmt.bufPrintSentinel(&dir_buf, "{s}", .{dir}, 0) catch return;
    const held = (lockIdentity(z, false) catch return) orelse return; // another server holds it: it stays
    defer held.release();
    unlink(file) catch {};
}
/// Another identity's files and directory go, unless a live server holds it now (LearnedBusy).
pub fn removeOther(root: []const u8, keep: []const u8, id: u64) !void {
    const root_fd = openRoot(root);
    if (root_fd < 0) return if (platform.c.errno(root_fd) == .NOENT) {} else error.LearnedDirectoryRead;
    defer _ = platform.c.close(root_fd);
    return removeOtherAt(root_fd, keep, id);
}

pub fn removeOtherAt(root_fd: c_int, keep: []const u8, id: u64) !void {
    if (isCurrent(keep, id)) return;
    const dir_fd = openIdentity(root_fd, id);
    if (dir_fd < 0) return if (platform.c.errno(dir_fd) == .NOENT) {} else error.LearnedDirectoryRead;
    var leaf_buf: [17]u8 = undefined;
    const leaf = std.fmt.bufPrintSentinel(&leaf_buf, "{x:0>16}", .{id}, 0) catch unreachable;
    _ = bytesAt(dir_fd) catch |err| {
        _ = platform.c.close(dir_fd);
        return err;
    };
    const locked = lockFd(dir_fd) catch |err| {
        _ = platform.c.close(dir_fd);
        return err;
    };
    if (!locked) {
        _ = platform.c.close(dir_fd);
        return error.LearnedBusy;
    }
    const d = platform.c.fdopendir(dir_fd) orelse {
        _ = platform.c.flock(dir_fd, platform.c.LOCK.UN);
        _ = platform.c.close(dir_fd);
        return error.LearnedDirectoryRead;
    };
    {
        defer _ = platform.c.closedir(d);
        defer _ = platform.c.flock(dir_fd, platform.c.LOCK.UN); // before rmdir: on Windows the lock is a file inside the directory
        var changed = false;
        while (platform.c.readdir(d)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
            if (ent.type != platform.c.DT.REG) return error.LearnedDirectoryType;
            try unlinkAt(dir_fd, @ptrCast(&ent.name));
            changed = true;
        }
        if (changed) try syncFd(dir_fd);
    }
    const rc = platform.c.unlinkat(root_fd, leaf, platform.c.AT.REMOVEDIR);
    if (rc != 0 and platform.c.errno(rc) != .NOENT) return error.LearnedUnlink;
    if (rc == 0) try syncFd(root_fd);
}
test "acknowledged deletion refuses a directory and accepts an absent file" {
    var buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&buf, "/tmp/tf-unlink-{d}", .{platform.c.getpid()}, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.mkdir(dir, 0o700));
    defer _ = platform.c.rmdir(dir);
    try std.testing.expectError(error.LearnedUnlink, unlink(dir));
    var missing: [160]u8 = undefined;
    try unlink(try std.fmt.bufPrintSentinel(&missing, "{s}/absent", .{dir}, 0));
}
