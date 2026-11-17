//! #2349: listed store files copied from no-follow fds into a private 0700 tree; the digest is of those bytes.
const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

const Error = error{HandoverCorrupt};

pub const Hashed = struct { digest: [32]u8, bytes: u64 };

/// The handovers root: this uid, no group/world write. Files and id dirs still refuse every group/world bit.
pub fn rootOwned(fd: std.posix.fd_t) Error!void {
    if (builtin.os.tag == .windows) return;
    if (builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .MODE = true, .UID = true }, &sx)) != .SUCCESS)
            return error.HandoverCorrupt;
        if (sx.uid != linux.getuid() or sx.mode & 0o022 != 0) return error.HandoverCorrupt;
        return;
    }
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.uid != std.c.getuid() or st.mode & 0o022 != 0) return error.HandoverCorrupt;
}

/// A fresh `.i-<32 hex>` directory via mkdirat on `parent`, mode 0700, never replacing an existing name.
pub fn make(io: Io, a: Allocator, parent: Io.Dir, parent_path: []const u8) Error![]u8 {
    try rootOwned(parent.handle);
    var rnd: [16]u8 = undefined;
    io.random(&rnd);
    var name: [35]u8 = undefined;
    @memcpy(name[0..3], ".i-");
    const hex = std.fmt.bytesToHex(rnd, .lower);
    @memcpy(name[3..], &hex);
    const path = std.fs.path.join(a, &.{ parent_path, &name }) catch return error.HandoverCorrupt;
    errdefer a.free(path);
    const perm: Io.Dir.Permissions = comptime if (builtin.os.tag == .windows) .default_dir else .fromMode(0o700);
    parent.createDir(io, &name, perm) catch return error.HandoverCorrupt;
    errdefer parent.deleteTree(io, &name) catch {};
    if (builtin.os.tag != .windows) {
        var d = parent.openDir(io, &name, .{ .iterate = true, .follow_symlinks = false }) catch return error.HandoverCorrupt;
        defer d.close(io);
        if (std.c.fchmod(d.handle, 0o700) != 0) return error.HandoverCorrupt;
    }
    return path;
}

pub fn drop(io: Io, a: Allocator, path: []const u8) void {
    Io.Dir.cwd().deleteTree(io, path) catch {};
    a.free(path);
}

/// How many `.i-` names sit in `parent` (import copies; none should remain after deinit).
pub fn leftovers(io: Io, parent: []const u8) !usize {
    var d = try Io.Dir.cwd().openDir(io, parent, .{ .iterate = true });
    defer d.close(io);
    var n: usize = 0;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (std.mem.startsWith(u8, e.name, ".i-")) n += 1;
    }
    return n;
}

/// `name` in `src` opened with no follow, owner-only, read once: those bytes hashed and written into `dest`.
pub fn file(io: Io, a: Allocator, src: Io.Dir, name: []const u8, dest: Io.Dir, most: u64) Error!Hashed {
    var f = src.openFile(io, name, .{ .follow_symlinks = false }) catch return error.HandoverCorrupt;
    defer f.close(io);
    try owned(f.handle);
    var out = dest.createFile(io, name, .{ .exclusive = true }) catch return error.HandoverCorrupt;
    defer out.close(io);
    if (builtin.os.tag != .windows and std.c.fchmod(out.handle, 0o600) != 0) return error.HandoverCorrupt;
    return hashWrite(a, f.handle, out.handle, most);
}

fn owned(fd: std.posix.fd_t) Error!void {
    if (builtin.os.tag == .windows) return;
    if (builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .MODE = true, .UID = true }, &sx)) != .SUCCESS)
            return error.HandoverCorrupt;
        if (sx.uid != linux.getuid() or sx.mode & 0o077 != 0) return error.HandoverCorrupt;
        return;
    }
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.uid != std.c.getuid() or st.mode & 0o077 != 0) return error.HandoverCorrupt;
}

fn hashWrite(a: Allocator, src: std.posix.fd_t, dest: std.posix.fd_t, most: u64) Error!Hashed {
    const buf = a.alloc(u8, 1 << 20) catch return error.HandoverCorrupt;
    defer a.free(buf);
    var h = Sha256.init(.{});
    var bytes: u64 = 0;
    while (true) {
        const n = std.c.read(src, buf.ptr, buf.len);
        if (n < 0) return error.HandoverCorrupt;
        if (n == 0) break;
        bytes += @intCast(n);
        if (bytes > most) return error.HandoverCorrupt;
        const chunk = buf[0..@intCast(n)];
        h.update(chunk);
        var off: usize = 0;
        while (off < chunk.len) {
            const w = std.c.write(dest, chunk[off..].ptr, chunk.len - off);
            if (w <= 0) return error.HandoverCorrupt;
            off += @intCast(w);
        }
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return .{ .digest = d, .bytes = bytes };
}
