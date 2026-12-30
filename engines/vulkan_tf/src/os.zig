const std = @import("std");
const builtin = @import("builtin");

pub const Error = error{
    FileNotFound,
    IoFailed,
    MapFailed,
    EmptyFile,
    OutOfMemory,
};

const is_windows = builtin.os.tag == .windows;

// Win32 kernel32 declarations for x86_64-windows.
const win = struct {
    const HANDLE = *anyopaque;
    const HMODULE = *anyopaque;
    const BOOL = i32;
    const DWORD = u32;
    const GENERIC_READ: DWORD = 0x80000000;
    const GENERIC_WRITE: DWORD = 0x40000000;
    const FILE_SHARE_READ: DWORD = 0x00000001;
    const CREATE_ALWAYS: DWORD = 2;
    const OPEN_EXISTING: DWORD = 3;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    const PAGE_READONLY: DWORD = 0x02;
    const PAGE_WRITECOPY: DWORD = 0x08;
    const FILE_MAP_COPY: DWORD = 0x0001;
    const FILE_MAP_READ: DWORD = 0x0004;
    const STD_OUTPUT_HANDLE: DWORD = @bitCast(@as(i32, -11));
    const STD_ERROR_HANDLE: DWORD = @bitCast(@as(i32, -12));
    const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    const SYSTEM_INFO = extern struct {
        wProcessorArchitecture: u16,
        wReserved: u16,
        dwPageSize: u32,
        lpMinimumApplicationAddress: ?*anyopaque,
        lpMaximumApplicationAddress: ?*anyopaque,
        dwActiveProcessorMask: usize,
        dwNumberOfProcessors: u32,
        dwProcessorType: u32,
        dwAllocationGranularity: u32,
        wProcessorLevel: u16,
        wProcessorRevision: u16,
    };

    extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?HMODULE;
    extern "kernel32" fn GetProcAddress(hModule: HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(hLibModule: HMODULE) callconv(.winapi) BOOL;
    extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *i64) callconv(.winapi) BOOL;
    extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *i64) callconv(.winapi) BOOL;
    extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *i64) callconv(.winapi) BOOL;
    extern "kernel32" fn CreateFileMappingA(
        hFile: HANDLE,
        lpFileMappingAttributes: ?*anyopaque,
        flProtect: DWORD,
        dwMaximumSizeHigh: DWORD,
        dwMaximumSizeLow: DWORD,
        lpName: ?[*:0]const u8,
    ) callconv(.winapi) ?HANDLE;
    extern "kernel32" fn MapViewOfFile(
        hFileMappingObject: HANDLE,
        dwDesiredAccess: DWORD,
        dwFileOffsetHigh: DWORD,
        dwFileOffsetLow: DWORD,
        dwNumberOfBytesToMap: usize,
    ) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn UnmapViewOfFile(lpBaseAddress: *const anyopaque) callconv(.winapi) BOOL;
    extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn GetStdHandle(nStdHandle: DWORD) callconv(.winapi) ?HANDLE;
    extern "kernel32" fn GetSystemInfo(lpSystemInfo: *SYSTEM_INFO) callconv(.winapi) void;
    extern "kernel32" fn CreateDirectoryA(lpPathName: [*:0]const u8, lpSecurityAttributes: ?*anyopaque) callconv(.winapi) BOOL;
    extern "kernel32" fn GetFileAttributesA(lpFileName: [*:0]const u8) callconv(.winapi) DWORD;
};

// POSIX/Linux libc and libdl declarations.
const posix = struct {
    const Timespec = extern struct {
        tv_sec: i64,
        tv_nsec: i64,
    };

    const RTLD_NOW: c_int = 2;
    const CLOCK_MONOTONIC: c_int = if (builtin.os.tag == .macos) 6 else 1;
    const O_RDONLY: c_int = 0;
    const O_WRONLY: c_int = 1;
    const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
    const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;
    const PROT_READ: c_int = 1;
    const MAP_SHARED: c_int = 1;
    const SEEK_SET: c_int = 0;
    const SEEK_END: c_int = 2;
    const SC_PAGESIZE: c_int = if (builtin.os.tag == .macos) 29 else 30;

    extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
    extern "c" fn dlsym(handle: *anyopaque, symbol: [*:0]const u8) ?*anyopaque;
    extern "c" fn dlclose(handle: *anyopaque) c_int;
    extern "c" fn clock_gettime(clk_id: c_int, tp: *Timespec) c_int;
    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
    extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
    extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
    extern "c" fn sysconf(name: c_int) c_long;
    extern "c" fn mkdir(path: [*:0]const u8, mode: c_uint) c_int;
    extern "c" fn opendir(path: [*:0]const u8) ?*anyopaque;
    extern "c" fn closedir(dir: *anyopaque) c_int;
};

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

var qpc_freq_cache: u64 = 0;

pub const Lib = struct {
    handle: *anyopaque,

    pub fn open(names: []const [*:0]const u8) ?Lib {
        for (names) |name| {
            if (comptime is_windows) {
                if (win.LoadLibraryA(name)) |h| return .{ .handle = h };
            } else {
                if (posix.dlopen(name, posix.RTLD_NOW)) |h| return .{ .handle = h };
            }
        }
        return null;
    }

    pub fn sym(self: Lib, comptime T: type, name: [*:0]const u8) ?T {
        const ptr = if (comptime is_windows)
            win.GetProcAddress(self.handle, name)
        else
            posix.dlsym(self.handle, name);
        const raw = ptr orelse return null;
        return @ptrCast(@alignCast(raw));
    }

    pub fn close(self: Lib) void {
        if (comptime is_windows) {
            _ = win.FreeLibrary(self.handle);
        } else {
            _ = posix.dlclose(self.handle);
        }
    }
};

pub fn nowNs() u64 {
    if (comptime is_windows) {
        var freq = @atomicLoad(u64, &qpc_freq_cache, .monotonic);
        if (freq == 0) {
            var f: i64 = 1;
            _ = win.QueryPerformanceFrequency(&f);
            freq = if (f > 0) @intCast(f) else 1;
            @atomicStore(u64, &qpc_freq_cache, freq, .monotonic);
        }
        var count: i64 = 0;
        _ = win.QueryPerformanceCounter(&count);
        if (count <= 0) return 0;
        return @intCast((@as(u128, @intCast(count)) * 1_000_000_000) / @as(u128, freq));
    } else {
        var ts: posix.Timespec = .{ .tv_sec = 0, .tv_nsec = 0 };
        _ = posix.clock_gettime(posix.CLOCK_MONOTONIC, &ts);
        if (ts.tv_sec < 0) return 0;
        return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
    }
}

pub fn nowMs() f64 {
    return @as(f64, @floatFromInt(nowNs())) / 1_000_000.0;
}

pub fn mapFile(a: std.mem.Allocator, path: []const u8) Error![]const u8 {
    return mapFileMode(a, path, true);
}

pub fn mapFileReadOnly(a: std.mem.Allocator, path: []const u8) Error![]const u8 {
    return mapFileMode(a, path, false);
}

fn mapFileMode(a: std.mem.Allocator, path: []const u8, copy_on_write: bool) Error![]const u8 {
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);

    if (comptime is_windows) {
        const file = win.CreateFileA(
            zpath.ptr,
            win.GENERIC_READ,
            win.FILE_SHARE_READ,
            null,
            win.OPEN_EXISTING,
            win.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (@intFromPtr(file) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
        defer _ = win.CloseHandle(file);

        var file_size: i64 = 0;
        if (win.GetFileSizeEx(file, &file_size) == 0) return error.IoFailed;
        if (file_size <= 0) return error.EmptyFile;

        // Prefer copy-on-write mapping so AMDVLK accepts host pointers for VK_EXT_external_memory_host.
        var view: ?*anyopaque = null;
        if (copy_on_write) {
            if (win.CreateFileMappingA(file, null, win.PAGE_WRITECOPY, 0, 0, null)) |cow_map| {
                defer _ = win.CloseHandle(cow_map);
                view = win.MapViewOfFile(cow_map, win.FILE_MAP_COPY, 0, 0, 0);
            }
        }
        if (view == null) {
            const ro_map = win.CreateFileMappingA(file, null, win.PAGE_READONLY, 0, 0, null) orelse return error.MapFailed;
            defer _ = win.CloseHandle(ro_map);
            view = win.MapViewOfFile(ro_map, win.FILE_MAP_READ, 0, 0, 0) orelse return error.MapFailed;
        }
        return @as([*]const u8, @ptrCast(view.?))[0..@intCast(file_size)];
    } else {
        const fd = posix.open(zpath.ptr, posix.O_RDONLY);
        if (fd < 0) return error.FileNotFound;
        defer _ = posix.close(fd);

        const size = posix.lseek(fd, 0, posix.SEEK_END);
        if (size < 0) return error.IoFailed;
        if (size == 0) return error.EmptyFile;

        const ptr = posix.mmap(null, @intCast(size), posix.PROT_READ, posix.MAP_SHARED, fd, 0);
        if (ptr == null or @intFromPtr(ptr) == std.math.maxInt(usize)) return error.MapFailed;
        return @as([*]const u8, @ptrCast(ptr.?))[0..@intCast(size)];
    }
}

pub const dropFileCache = @import("file_cache.zig").dropPath;

pub fn unmapFile(bytes: []const u8) void {
    if (bytes.len == 0) return;
    if (comptime is_windows) {
        _ = win.UnmapViewOfFile(@ptrCast(bytes.ptr));
    } else {
        @import("file_cache.zig").dropMapping(bytes);
        _ = posix.munmap(@ptrCast(@constCast(bytes.ptr)), bytes.len);
    }
}

pub fn readFileAlloc(a: std.mem.Allocator, path: []const u8) Error![]u8 {
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);

    if (comptime is_windows) {
        const file = win.CreateFileA(
            zpath.ptr,
            win.GENERIC_READ,
            win.FILE_SHARE_READ,
            null,
            win.OPEN_EXISTING,
            win.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (@intFromPtr(file) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
        defer _ = win.CloseHandle(file);

        var file_size: i64 = 0;
        if (win.GetFileSizeEx(file, &file_size) == 0 or file_size < 0) return error.IoFailed;
        const total: usize = @intCast(file_size);
        const buf = try a.alloc(u8, total);
        errdefer a.free(buf);

        var off: usize = 0;
        while (off < total) {
            const chunk: u32 = @intCast(@min(total - off, 0x4000_0000));
            var got: u32 = 0;
            if (win.ReadFile(file, buf.ptr + off, chunk, &got, null) == 0) return error.IoFailed;
            if (got == 0) return error.IoFailed;
            off += got;
        }
        return buf;
    } else {
        const fd = posix.open(zpath.ptr, posix.O_RDONLY);
        if (fd < 0) return error.FileNotFound;
        defer _ = posix.close(fd);

        // The size is only a capacity hint: procfs does not seek to its end, and sysfs reports 4096 bytes.
        const size = posix.lseek(fd, 0, posix.SEEK_END);
        if (size > 0 and posix.lseek(fd, 0, posix.SEEK_SET) < 0) return error.IoFailed;

        var out: std.ArrayList(u8) = try .initCapacity(a, @as(usize, @intCast(@max(size, 0))) +| 1);
        errdefer out.deinit(a);
        while (true) {
            try out.ensureUnusedCapacity(a, 1);
            const spare = out.unusedCapacitySlice();
            const n = posix.read(fd, spare.ptr, spare.len);
            if (n < 0) return error.IoFailed;
            if (n == 0) return out.toOwnedSlice(a);
            out.items.len += @intCast(n);
        }
    }
}

test "readFileAlloc reads procfs and sysfs files to EOF, whatever size they report" {
    if (comptime is_windows) return error.SkipZigTest;
    const a = std.testing.allocator;
    const stat = readFileAlloc(a, "/proc/self/stat") catch |err| return if (err == error.FileNotFound) error.SkipZigTest else err;
    defer a.free(stat);
    try std.testing.expect(stat.len > 0 and stat[stat.len - 1] == '\n');
    const mtu = readFileAlloc(a, "/sys/class/net/lo/mtu") catch |err| return if (err == error.FileNotFound) {} else err;
    defer a.free(mtu);
    try std.testing.expect(mtu.len > 1 and mtu.len < 4096 and mtu[mtu.len - 1] == '\n');
}

test "readFileAlloc returns a regular file's bytes exactly" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = "{\"hidden_size\": 8}\n";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = data });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const got = try readFileAlloc(a, path);
    defer a.free(got);
    try std.testing.expectEqualStrings(data, got);
}

pub fn writeFile(a: std.mem.Allocator, path: []const u8, data: []const u8) Error!void {
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);

    if (comptime is_windows) {
        const file = win.CreateFileA(
            zpath.ptr,
            win.GENERIC_WRITE,
            0,
            null,
            win.CREATE_ALWAYS,
            win.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (@intFromPtr(file) == win.INVALID_HANDLE_VALUE) return error.IoFailed;
        defer _ = win.CloseHandle(file);

        var off: usize = 0;
        while (off < data.len) {
            const chunk: u32 = @intCast(@min(data.len - off, 0x4000_0000));
            var written: u32 = 0;
            if (win.WriteFile(file, data.ptr + off, chunk, &written, null) == 0) return error.IoFailed;
            if (written == 0) return error.IoFailed;
            off += written;
        }
    } else {
        const fd = posix.open(zpath.ptr, posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC, @as(c_uint, 0o644));
        if (fd < 0) return error.IoFailed;
        defer _ = posix.close(fd);

        var off: usize = 0;
        while (off < data.len) {
            const n = posix.write(fd, data.ptr + off, data.len - off);
            if (n <= 0) return error.IoFailed;
            off += @intCast(n);
        }
    }
}

fn writeWinHandle(std_handle_id: u32, bytes: []const u8) void {
    const h = win.GetStdHandle(std_handle_id) orelse return;
    if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return;
    var off: usize = 0;
    while (off < bytes.len) {
        const chunk: u32 = @intCast(@min(bytes.len - off, 0x4000_0000));
        var written: u32 = 0;
        if (win.WriteFile(h, bytes.ptr + off, chunk, &written, null) == 0 or written == 0) break;
        off += written;
    }
}

fn writePosixFd(fd: c_int, bytes: []const u8) void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = posix.write(fd, bytes.ptr + off, bytes.len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

pub fn writeStdout(bytes: []const u8) void {
    if (bytes.len == 0) return;
    if (comptime is_windows) {
        writeWinHandle(win.STD_OUTPUT_HANDLE, bytes);
    } else {
        writePosixFd(1, bytes);
    }
}

pub fn writeStderr(bytes: []const u8) void {
    if (bytes.len == 0) return;
    if (comptime is_windows) {
        writeWinHandle(win.STD_ERROR_HANDLE, bytes);
    } else {
        writePosixFd(2, bytes);
    }
}

pub fn getEnv(name: [*:0]const u8) ?[]const u8 {
    const val = getenv(name) orelse return null;
    return std.mem.span(val);
}

pub fn pageSize() usize {
    if (comptime is_windows) {
        var info: win.SYSTEM_INFO = std.mem.zeroes(win.SYSTEM_INFO);
        win.GetSystemInfo(&info);
        return if (info.dwPageSize > 0) @intCast(info.dwPageSize) else 4096;
    } else {
        const ps = posix.sysconf(posix.SC_PAGESIZE);
        return if (ps > 0) @intCast(ps) else 4096;
    }
}

pub fn ensureDir(a: std.mem.Allocator, path: []const u8) void {
    makeDirs(a, path) catch {};
}

/// Creates `path` and its missing parents; error.DirUnavailable when `path` is not a directory afterwards.
pub fn makeDirs(a: std.mem.Allocator, path: []const u8) (std.mem.Allocator.Error || error{DirUnavailable})!void {
    if (path.len == 0) return;
    const buf = try a.alloc(u8, path.len + 1);
    defer a.free(buf);
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;

    var i: usize = 1;
    if (comptime is_windows) {
        if (path.len >= 3 and path[1] == ':' and (path[2] == '\\' or path[2] == '/')) i = 3;
    }
    while (i < path.len) : (i += 1) {
        if (buf[i] == '/' or (is_windows and buf[i] == '\\')) {
            const saved = buf[i];
            buf[i] = 0;
            const z: [*:0]const u8 = @ptrCast(buf.ptr);
            if (comptime is_windows) {
                _ = win.CreateDirectoryA(z, null);
            } else {
                _ = posix.mkdir(z, 0o700);
            }
            buf[i] = saved;
        }
    }
    const full_z: [*:0]const u8 = @ptrCast(buf.ptr);
    if (comptime is_windows) {
        _ = win.CreateDirectoryA(full_z, null);
        const attrs = win.GetFileAttributesA(full_z);
        if (attrs == std.math.maxInt(win.DWORD) or attrs & 0x10 == 0) return error.DirUnavailable;
    } else {
        _ = posix.mkdir(full_z, 0o700);
        const dir = posix.opendir(full_z) orelse return error.DirUnavailable;
        _ = posix.closedir(dir);
    }
}

pub fn fdModeAndUid(fd: std.c.fd_t) ?struct { mode: u32, uid: u32 } {
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        const want: linux.STATX = .{ .TYPE = true, .MODE = true, .UID = true };
        // Bionic has statx only from API 30, so Android asks the kernel itself.
        if (comptime builtin.abi.isAndroid()) {
            if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, want, &sx)) != .SUCCESS) return null;
        } else if (std.c.statx(fd, "", linux.AT.EMPTY_PATH, want, &sx) != 0) return null;
        return .{ .mode = sx.mode, .uid = sx.uid };
    }
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return null;
    return .{ .mode = @intCast(st.mode), .uid = @intCast(st.uid) };
}

/// Whether `path` is a directory owned by the current effective UID (always true on Windows).
pub fn isOwnedDir(a: std.mem.Allocator, path: []const u8) bool {
    if (comptime is_windows) return true;
    const z = a.dupeSentinel(u8, path, 0) catch return false;
    defer a.free(z);
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true });
    if (fd < 0) return false;
    defer _ = std.c.close(fd);
    const info = fdModeAndUid(fd) orelse return false;
    return (info.mode & 0o170000) == 0o040000 and info.uid == std.c.geteuid();
}

/// Whether `path` is a non-symlink regular file owned by the current effective UID (always true on Windows).
pub fn isOwnedFile(a: std.mem.Allocator, path: []const u8) bool {
    if (comptime is_windows) return true;
    const z = a.dupeSentinel(u8, path, 0) catch return false;
    defer a.free(z);
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true });
    if (fd < 0) return false;
    defer _ = std.c.close(fd);
    const info = fdModeAndUid(fd) orelse return false;
    return (info.mode & 0o170000) == 0o100000 and info.uid == std.c.geteuid();
}

pub fn getCacheDir(a: std.mem.Allocator) (std.mem.Allocator.Error || error{ NoHomeDir, DirUnavailable })![]u8 {
    const dir = if (comptime is_windows) blk: {
        if (getEnv("LOCALAPPDATA")) |base| {
            if (base.len > 0) break :blk try std.fmt.allocPrint(a, "{s}\\vulkan_tf", .{base});
        }
        if (getEnv("TEMP")) |base| {
            if (base.len > 0) break :blk try std.fmt.allocPrint(a, "{s}\\vulkan_tf", .{base});
        }
        return error.NoHomeDir;
    } else blk: {
        if (getEnv("XDG_CACHE_HOME")) |base| {
            if (base.len > 0) break :blk try std.fmt.allocPrint(a, "{s}/vulkan_tf", .{base});
        }
        if (getEnv("HOME")) |base| {
            if (base.len > 0) break :blk try std.fmt.allocPrint(a, "{s}/.cache/vulkan_tf", .{base});
        }
        return error.NoHomeDir;
    };
    errdefer a.free(dir);
    try makeDirs(a, dir);
    if (!isOwnedDir(a, dir)) return error.DirUnavailable;
    return dir;
}
