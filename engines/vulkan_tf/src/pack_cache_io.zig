//! Operations moved from pack_cache.zig; bodies are unchanged.
const owner = @import("pack_cache.zig");
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const is_windows = owner.is_windows;

pub const win = struct {
    const HANDLE = *anyopaque;
    const BOOL = i32;
    const DWORD = u32;
    const GENERIC_READ: DWORD = 0x80000000;
    const GENERIC_WRITE: DWORD = 0x40000000;
    const FILE_SHARE_READ: DWORD = 0x00000001;
    const CREATE_NEW: DWORD = 1;
    const CREATE_ALWAYS: DWORD = 2;
    const OPEN_EXISTING: DWORD = 3;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    const FILE_FLAG_SEQUENTIAL_SCAN: DWORD = 0x08000000;
    const FILE_BEGIN: DWORD = 0;
    const MOVEFILE_REPLACE_EXISTING: DWORD = 0x00000001;
    const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn SetFilePointerEx(
        hFile: HANDLE,
        liDistanceToMove: i64,
        lpNewFilePointer: ?*i64,
        dwMoveMethod: DWORD,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *i64) callconv(.winapi) BOOL;
    extern "kernel32" fn MoveFileExA(lpExistingFileName: [*:0]const u8, lpNewFileName: [*:0]const u8, dwFlags: DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn DeleteFileA(lpFileName: [*:0]const u8) callconv(.winapi) BOOL;
    extern "kernel32" fn GetCurrentProcessId() callconv(.winapi) DWORD;
};

pub const posix = struct {
    const O_RDONLY: c_int = 0;
    const O_WRONLY: c_int = 1;
    const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
    const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;
    const SEEK_SET: c_int = 0;
    const SEEK_END: c_int = 2;

    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
    extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    extern "c" fn rename(old_path: [*:0]const u8, new_path: [*:0]const u8) c_int;
    extern "c" fn unlink(path: [*:0]const u8) c_int;
    extern "c" fn getpid() c_int;
};

pub fn fileSizeOpt(a: std.mem.Allocator, path: []const u8) ?u64 {
    const zpath = a.dupeSentinel(u8, path, 0) catch return null;
    defer a.free(zpath);
    if (comptime is_windows) {
        const f = win.CreateFileA(zpath.ptr, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(f) == win.INVALID_HANDLE_VALUE) return null;
        defer _ = win.CloseHandle(f);
        var sz: i64 = 0;
        if (win.GetFileSizeEx(f, &sz) == 0 or sz < 0) return null;
        return @intCast(sz);
    } else {
        const fd = posix.open(zpath.ptr, posix.O_RDONLY);
        if (fd < 0) return null;
        defer _ = posix.close(fd);
        const sz = posix.lseek(fd, 0, posix.SEEK_END);
        if (sz < 0) return null;
        return @intCast(sz);
    }
}

pub fn currentPid() u32 {
    if (comptime is_windows) return win.GetCurrentProcessId();
    const pid = posix.getpid();
    return if (pid >= 0) @intCast(pid) else 0;
}

pub fn atomicRename(a: std.mem.Allocator, src: []const u8, dst: []const u8) !void {
    const zsrc = try a.dupeSentinel(u8, src, 0);
    defer a.free(zsrc);
    const zdst = try a.dupeSentinel(u8, dst, 0);
    defer a.free(zdst);
    if (comptime is_windows) {
        if (win.MoveFileExA(zsrc.ptr, zdst.ptr, win.MOVEFILE_REPLACE_EXISTING) == 0) {
            _ = win.DeleteFileA(zsrc.ptr);
            return error.CacheRenameFailed;
        }
    } else {
        if (posix.rename(zsrc.ptr, zdst.ptr) != 0) {
            _ = posix.unlink(zsrc.ptr);
            return error.CacheRenameFailed;
        }
    }
}

pub fn removeFile(a: std.mem.Allocator, path: []const u8) void {
    const zpath = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(zpath);
    if (comptime is_windows) {
        _ = win.DeleteFileA(zpath.ptr);
    } else {
        _ = posix.unlink(zpath.ptr);
    }
}

pub const StreamFile = struct {
    win_h: if (is_windows) win.HANDLE else void = if (is_windows) undefined else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,

    pub fn create(a: std.mem.Allocator, path: []const u8) !StreamFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        if (comptime is_windows) {
            const h = win.CreateFileA(zpath.ptr, win.GENERIC_WRITE, 0, null, win.CREATE_NEW, win.FILE_ATTRIBUTE_NORMAL, null);
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.CacheWriteFailed;
            return .{ .win_h = h };
        } else {
            const fd = std.c.open(zpath.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .NOFOLLOW = true }, @as(std.c.mode_t, 0o600));
            if (fd < 0) return error.CacheWriteFailed;
            return .{ .fd = fd };
        }
    }

    pub fn writeAll(self: *StreamFile, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            if (comptime is_windows) {
                const chunk: u32 = @intCast(@min(bytes.len - off, 64 * 1024 * 1024));
                var written: u32 = 0;
                if (win.WriteFile(self.win_h, bytes.ptr + off, chunk, &written, null) == 0 or written == 0) {
                    return error.CacheWriteFailed;
                }
                off += written;
            } else {
                const chunk = @min(bytes.len - off, 64 * 1024 * 1024);
                const n = posix.write(self.fd, bytes.ptr + off, chunk);
                if (n <= 0) return error.CacheWriteFailed;
                off += @intCast(n);
            }
        }
    }

    pub fn close(self: *StreamFile) void {
        if (comptime is_windows) {
            if (@intFromPtr(self.win_h) != win.INVALID_HANDLE_VALUE) {
                _ = win.CloseHandle(self.win_h);
                self.win_h = @ptrFromInt(win.INVALID_HANDLE_VALUE);
            }
        } else {
            if (self.fd >= 0) {
                _ = posix.close(self.fd);
                self.fd = -1;
            }
        }
    }
};

pub const ReadStreamFile = struct {
    win_h: if (is_windows) win.HANDLE else void = if (is_windows) @ptrFromInt(win.INVALID_HANDLE_VALUE) else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,
    total_size: u64 = 0,

    pub fn open(a: std.mem.Allocator, path: []const u8) ?ReadStreamFile {
        const zpath = a.dupeSentinel(u8, path, 0) catch return null;
        defer a.free(zpath);
        if (comptime is_windows) {
            const h = win.CreateFileA(
                zpath.ptr,
                win.GENERIC_READ,
                win.FILE_SHARE_READ,
                null,
                win.OPEN_EXISTING,
                win.FILE_ATTRIBUTE_NORMAL | win.FILE_FLAG_SEQUENTIAL_SCAN,
                null,
            );
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return null;
            var sz: i64 = 0;
            if (win.GetFileSizeEx(h, &sz) == 0 or sz <= 0) {
                _ = win.CloseHandle(h);
                return null;
            }
            return .{ .win_h = h, .total_size = @intCast(sz) };
        } else {
            const fd = posix.open(zpath.ptr, posix.O_RDONLY);
            if (fd < 0) return null;
            const sz = posix.lseek(fd, 0, posix.SEEK_END);
            if (sz <= 0 or posix.lseek(fd, 0, posix.SEEK_SET) < 0) {
                _ = posix.close(fd);
                return null;
            }
            return .{ .fd = fd, .total_size = @intCast(sz) };
        }
    }

    pub fn seek(self: *ReadStreamFile, offset: u64) bool {
        if (offset > std.math.maxInt(i64)) return false;
        if (comptime is_windows) {
            return win.SetFilePointerEx(self.win_h, @intCast(offset), null, win.FILE_BEGIN) != 0;
        } else {
            return posix.lseek(self.fd, @intCast(offset), posix.SEEK_SET) >= 0;
        }
    }

    pub fn readExact(self: *ReadStreamFile, dst: []u8) bool {
        var off: usize = 0;
        while (off < dst.len) {
            if (comptime is_windows) {
                const chunk: u32 = @intCast(@min(dst.len - off, 64 * 1024 * 1024));
                var got: u32 = 0;
                if (win.ReadFile(self.win_h, dst.ptr + off, chunk, &got, null) == 0 or got == 0) return false;
                off += got;
            } else {
                const chunk = @min(dst.len - off, 64 * 1024 * 1024);
                const n = posix.read(self.fd, dst.ptr + off, chunk);
                if (n <= 0) return false;
                off += @intCast(n);
            }
        }
        return true;
    }

    pub fn close(self: *ReadStreamFile) void {
        if (comptime is_windows) {
            if (@intFromPtr(self.win_h) != win.INVALID_HANDLE_VALUE) {
                _ = win.CloseHandle(self.win_h);
                self.win_h = @ptrFromInt(win.INVALID_HANDLE_VALUE);
            }
        } else {
            if (self.fd >= 0) {
                _ = posix.close(self.fd);
                self.fd = -1;
            }
        }
    }
};

test {
    _ = @import("cache_seek_test.zig");
}

test "ReadStreamFile.close is idempotent and does not close recycled descriptors" {
    const a = std.testing.allocator;
    const p1 = try std.fmt.allocPrint(a, "/tmp/tf-pack-cache-io-a-{d}.bin", .{currentPid()});
    defer a.free(p1);
    defer removeFile(a, p1);
    const p2 = try std.fmt.allocPrint(a, "/tmp/tf-pack-cache-io-b-{d}.bin", .{currentPid()});
    defer a.free(p2);
    defer removeFile(a, p2);

    var w1 = try StreamFile.create(a, p1);
    try w1.writeAll("ALPHA123");
    w1.close();
    var w2 = try StreamFile.create(a, p2);
    try w2.writeAll("BRAVO456");
    w2.close();

    var rf1 = ReadStreamFile.open(a, p1) orelse return error.TestUnexpectedResult;
    rf1.close();
    if (comptime !is_windows) try std.testing.expectEqual(@as(c_int, -1), rf1.fd);

    var rf2 = ReadStreamFile.open(a, p2) orelse return error.TestUnexpectedResult;
    defer rf2.close();
    rf1.close();

    var buf: [8]u8 = undefined;
    try std.testing.expect(rf2.readExact(&buf));
    try std.testing.expectEqualStrings("BRAVO456", &buf);
}
