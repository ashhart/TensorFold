//! Nonblocking capability inspection and directory handle-table copies for probe bootstrap.

const std = @import("std");
const builtin = @import("builtin");

/// Unknown I/O implementations fail closed without invoking their concurrency callbacks.
pub fn supportsDeadline(io: std.Io) bool {
    var native: std.Io.Threaded = .init_single_threaded;
    if (io.vtable.concurrent != native.io().vtable.concurrent or io.userdata == null) return false;
    const threaded: *std.Io.Threaded = @ptrCast(@alignCast(io.userdata.?));
    return threaded.concurrent_limit != .nothing;
}

/// Copies an existing kernel handle without pathname resolution, filesystem I/O, or retry loops.
pub fn duplicateDir(dir: std.Io.Dir) ?std.Io.Dir {
    switch (builtin.os.tag) {
        .linux => {
            if (dir.handle < 0) return null;
            const rc = std.os.linux.fcntl(dir.handle, std.os.linux.F.DUPFD_CLOEXEC, 0);
            if (std.os.linux.errno(rc) != .SUCCESS) return null;
            return .{ .handle = @intCast(rc) };
        },
        .macos => {
            if (dir.handle < 0) return null;
            const fd = std.c.fcntl(dir.handle, std.c.F.DUPFD_CLOEXEC, @as(c_int, 0));
            if (fd < 0) return null;
            return .{ .handle = fd };
        },
        .windows => {
            const w = std.os.windows;
            const raw = @intFromPtr(dir.handle);
            // Reject null and Windows pseudo-handles (-1 == INVALID_HANDLE_VALUE == GetCurrentProcess).
            if (raw == 0 or dir.handle == w.INVALID_HANDLE_VALUE or
                dir.handle == w.GetCurrentProcess() or dir.handle == w.GetCurrentThread())
            {
                return null;
            }
            var handle: w.HANDLE = undefined;
            const ok = DuplicateHandle(w.GetCurrentProcess(), dir.handle, w.GetCurrentProcess(), &handle, 0, .FALSE, w.DUPLICATE_SAME_ACCESS);
            if (!ok.toBool()) return null;
            return .{ .handle = handle };
        },
        else => return null,
    }
}

extern "kernel32" fn DuplicateHandle(
    std.os.windows.HANDLE,
    std.os.windows.HANDLE,
    std.os.windows.HANDLE,
    *std.os.windows.HANDLE,
    std.os.windows.DWORD,
    std.os.windows.BOOL,
    std.os.windows.DWORD,
) callconv(.winapi) std.os.windows.BOOL;
