//! Native Linux/WSL2 page-cache eviction (`POSIX_FADV_DONTNEED`) after weight shard uploads.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");

pub const min_evict_bytes: usize = 4 * 1024 * 1024;

pub fn keepPageCacheEnabled() bool {
    const val = os.getEnv("TF_KEEP_PAGE_CACHE") orelse return false;
    return val.len > 0 and !std.mem.eql(u8, val, "0") and !std.mem.eql(u8, val, "false") and !std.mem.eql(u8, val, "off");
}

/// Evict kernel page-cache pages backing `fd` on Linux/WSL2 (`POSIX_FADV_DONTNEED`).
pub fn dropFd(fd: c_int) void {
    if (fd < 0 or keepPageCacheEnabled()) return;
    if (comptime builtin.os.tag == .linux) {
        _ = std.os.linux.fadvise(fd, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
    }
}

/// Hint the OS to release clean pages for a mapped weight shard before unmapping.
pub fn dropMapping(bytes: []const u8) void {
    if (bytes.len < min_evict_bytes or keepPageCacheEnabled()) return;
    if (comptime builtin.os.tag == .linux) {
        _ = std.os.linux.madvise(@ptrCast(@constCast(bytes.ptr)), bytes.len, std.os.linux.MADV.DONTNEED);
    } else if (comptime builtin.os.tag == .macos) {
        const MS_INVALIDATE: c_int = 0x0002;
        const c_msync = struct {
            extern "c" fn msync(addr: *anyopaque, len: usize, flags: c_int) c_int;
        };
        _ = c_msync.msync(@ptrCast(@constCast(bytes.ptr)), bytes.len, MS_INVALIDATE);
    }
}

/// Evict Linux/WSL2 page cache for `path` by opening O_RDONLY and calling `POSIX_FADV_DONTNEED`.
pub fn dropPath(a: std.mem.Allocator, path: []const u8) void {
    if (path.len == 0 or keepPageCacheEnabled()) return;
    if (comptime builtin.os.tag == .linux) {
        const zpath = a.dupeSentinel(u8, path, 0) catch return;
        defer a.free(zpath);
        const c_io = struct {
            extern "c" fn open(p: [*:0]const u8, flags: c_int, ...) c_int;
            extern "c" fn close(fd: c_int) c_int;
        };
        const fd = c_io.open(zpath.ptr, 0);
        if (fd < 0) return;
        defer _ = c_io.close(fd);
        dropFd(fd);
    }
}

test "file_cache: dropMapping and dropPath are safe no-ops on small inputs" {
    var small: [64]u8 = @splat(0);
    dropMapping(&small);
    dropFd(-1);
    dropPath(std.testing.allocator, "");
}
