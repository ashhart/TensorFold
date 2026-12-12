//! Disk space, mode and link calls of the Windows libc surface, re-exported by win_c.zig.

const std = @import("std");
const c = @import("win_c.zig");

extern "kernel32" fn GetFileAttributesW(name: [*:0]const u16) callconv(.winapi) u32;
extern "kernel32" fn GetDiskFreeSpaceExW(dir: [*:0]const u16, avail: ?*u64, total: ?*u64, free: ?*u64) callconv(.winapi) c_int;
extern "kernel32" fn CreateSymbolicLinkW(link: [*:0]const u16, target: [*:0]const u16, flags: u32) callconv(.winapi) u8;

/// Bytes free to this user under `dir` (statvfs's bavail * frsize).
pub fn diskAvailable(dir: [*:0]const u8) ?u64 {
    var buf: c.Wide = undefined;
    const w = c.wide(&buf, std.mem.span(dir)) orelse return null;
    var avail: u64 = 0;
    if (GetDiskFreeSpaceExW(w, &avail, null, null) == 0) return null;
    return avail;
}

/// NTFS keeps access in ACLs; mode bits are not stored, so a mode change succeeds and changes nothing.
pub fn fchmodat(dir: c.fd_t, path: [*:0]const u8, mode: c.mode_t, flags: u32) c_int {
    _ = .{ dir, path, mode, flags };
    return 0;
}

/// Symbolic links need Developer Mode or elevation on Windows; this asks for an unprivileged one.
pub fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int {
    var a: c.Wide = undefined;
    var b: c.Wide = undefined;
    const wt = c.wide(&a, std.mem.span(target)) orelse return -1;
    const wp = c.wide(&b, std.mem.span(path)) orelse return -1;
    const attrs = GetFileAttributesW(wt);
    const dir: u32 = if (attrs != 0xFFFF_FFFF and attrs & 0x10 != 0) 0x1 else 0;
    if (CreateSymbolicLinkW(wp, wt, dir | 0x2) == 0) return c.fail(c.lastError()); // ALLOW_UNPRIVILEGED_CREATE
    return 0;
}

/// Reading a link's target needs its reparse data; nothing on Windows asks for it yet.
pub fn readlink(path: [*:0]const u8, buf: [*]u8, len: usize) isize {
    _ = .{ path, buf, len };
    return c.fail(.NOSYS);
}
