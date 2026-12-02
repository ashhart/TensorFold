//! Bounded fingerprints of serving code and external kernel files.
const std = @import("std");

pub fn hash(io: std.Io, path: []const u8, maximum: u64) ![32]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    return hashFile(io, file, maximum);
}

/// `hash` of the running binary, from the x-start prehash when it read this very file.
fn hashRunning(io: std.Io, path: []const u8, maximum: u64) ![32]u8 {
    if (pre_thread == null and pre_value == null) return hash(io, path, maximum);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    if (prehashedFor(file.handle)) |p| if (p.size <= maximum) return p.digest;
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

/// The running binary's SHA-256, read by its path.
pub fn running(a: std.mem.Allocator, io: std.Io) ![32]u8 {
    const path = try std.process.executablePathAlloc(io, a);
    defer a.free(path);
    return hashRunning(io, path, 1 << 31);
}

// TF_X_EXE_PREHASH: the running binary read once while the model loads, into the two SHA-256 streams a start needs.
pub const Pre = struct {
    digest: [32]u8,
    seed: std.crypto.hash.sha2.Sha256,
    dev: u64,
    ino: u64,
    size: u64,
    mtime: [2]i64,
    ctime: [2]i64,
};
var pre_thread: ?std.Thread = null;
var pre_value: ?Pre = null;
var pre_joined = false;

fn preFlag() bool {
    return @import("environment.zig").read(bool, "TF_X_EXE_PREHASH", false) catch false;
}

const linux = std.os.linux;

fn statOf(fd: linux.fd_t) ?linux.Statx {
    var st: linux.Statx = undefined;
    const mask: linux.STATX = .{ .INO = true, .SIZE = true, .MTIME = true, .CTIME = true };
    if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, mask, &st)) != .SUCCESS) return null;
    return st;
}

fn preRun() void {
    const rc = linux.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return;
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);
    const before = statOf(fd) orelse return;
    var plain = std.crypto.hash.sha2.Sha256.init(.{});
    var seed = std.crypto.hash.sha2.Sha256.init(.{});
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, before.size, .little);
    seed.update(&len);
    var buf: [1 << 20]u8 = undefined;
    var at: u64 = 0;
    while (at < before.size) {
        const want: usize = @intCast(@min(buf.len, before.size - at));
        const n = linux.pread(fd, &buf, want, @intCast(at));
        if (linux.errno(n) != .SUCCESS or n == 0) return;
        plain.update(buf[0..n]);
        seed.update(buf[0..n]);
        at += n;
    }
    const after = statOf(fd) orelse return;
    if (after.size != before.size or after.ino != before.ino or after.mtime.sec != before.mtime.sec or after.mtime.nsec != before.mtime.nsec or
        after.ctime.sec != before.ctime.sec or after.ctime.nsec != before.ctime.nsec) return;
    pre_value = .{ .digest = plain.finalResult(), .seed = seed, .dev = (@as(u64, before.dev_major) << 32) | before.dev_minor, .ino = before.ino, .size = before.size, .mtime = .{ before.mtime.sec, before.mtime.nsec }, .ctime = .{ before.ctime.sec, before.ctime.nsec } };
}

/// Starts the hashing thread once (only with TF_X_EXE_PREHASH set); call early in the load.
pub fn prehash() void {
    if (pre_thread != null or pre_joined or !preFlag()) return;
    pre_thread = std.Thread.spawn(.{}, preRun, .{}) catch null;
}

/// The prehashed result when it was for the file open as `fd` (same stamps), else null. Joins the thread once.
pub fn prehashedFor(fd: linux.fd_t) ?Pre {
    if (!pre_joined) {
        if (pre_thread) |t| t.join();
        pre_thread = null;
        pre_joined = true;
    }
    const p = pre_value orelse return null;
    const st = statOf(fd) orelse return null;
    const dev = (@as(u64, st.dev_major) << 32) | st.dev_minor;
    if (dev != p.dev or st.ino != p.ino or st.size != p.size or st.mtime.sec != p.mtime[0] or st.mtime.nsec != p.mtime[1] or
        st.ctime.sec != p.ctime[0] or st.ctime.nsec != p.ctime[1]) return null;
    return p;
}
