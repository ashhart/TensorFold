//! Minimal Darwin/POSIX std.Io implementation for iOS/iPadOS (avoids Zig 0.17 std.Io.Threaded.spawnDarwin iOS bug).
const std = @import("std");
const Io = std.Io;
const Dir = Io.Dir;
const File = Io.File;
const c = std.c;

extern "c" fn openat(dirfd: c_int, path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn fstat(fd: c_int, buf: *c.Stat) c_int;
extern "c" fn fstatat(dirfd: c_int, path: [*:0]const u8, buf: *c.Stat, flag: c_int) c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn read(fd: c_int, buf: *anyopaque, count: usize) isize;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn arc4random_buf(buf: *anyopaque, nbytes: usize) void;
extern "c" fn nanosleep(req: *const c.timespec, rem: ?*c.timespec) c_int;

pub fn io() Io {
    return .{ .userdata = null, .vtable = &@import("ios_io_vtable.zig").vtable };
}

fn toPathZ(buf: *[std.posix.PATH_MAX]u8, sub: []const u8) error{NameTooLong}![:0]const u8 {
    if (sub.len >= buf.len) return error.NameTooLong;
    @memcpy(buf[0..sub.len], sub);
    buf[sub.len] = 0;
    return buf[0..sub.len :0];
}

fn statFromC(st: c.Stat) File.Stat {
    const mode = st.mode;
    const fmt = mode & c.S.IFMT;
    const kind: File.Kind = switch (fmt) {
        c.S.IFREG => .file,
        c.S.IFDIR => .directory,
        c.S.IFLNK => .sym_link,
        c.S.IFCHR => .character_device,
        c.S.IFBLK => .block_device,
        c.S.IFIFO => .named_pipe,
        c.S.IFSOCK => .unix_domain_socket,
        else => .unknown,
    };
    const mtime_ns: i96 = @as(i96, st.mtimespec.sec) * 1_000_000_000 + @as(i96, st.mtimespec.nsec);
    const ctime_ns: i96 = @as(i96, st.ctimespec.sec) * 1_000_000_000 + @as(i96, st.ctimespec.nsec);
    const atime_ns: i96 = @as(i96, st.atimespec.sec) * 1_000_000_000 + @as(i96, st.atimespec.nsec);
    return .{
        .inode = st.ino,
        .nlink = st.nlink,
        .size = @intCast(st.size),
        .permissions = @fromBackingInt(@intCast(mode & 0o7777)),
        .kind = kind,
        .atime = .{ .nanoseconds = atime_ns },
        .mtime = .{ .nanoseconds = mtime_ns },
        .ctime = .{ .nanoseconds = ctime_ns },
        .block_size = @intCast(st.blksize),
    };
}

pub fn dirOpenFile(_: ?*anyopaque, dir: Dir, sub_path: []const u8, _: Dir.OpenFileOptions) File.OpenError!File {
    var buf: [std.posix.PATH_MAX]u8 = undefined;
    const z = toPathZ(&buf, sub_path) catch return error.NameTooLong;
    const fd = openat(dir.handle, z.ptr, @bitCast(c.O{ .ACCMODE = .RDONLY, .CLOEXEC = true }));
    if (fd < 0) return switch (c.errno(fd)) {
        .NOENT => error.FileNotFound,
        .ACCES, .PERM => error.AccessDenied,
        .ISDIR => error.IsDir,
        .NOTDIR => error.NotDir,
        .NAMETOOLONG => error.NameTooLong,
        .MFILE => error.ProcessFdQuotaExceeded,
        .NFILE => error.SystemFdQuotaExceeded,
        else => error.Unexpected,
    };
    return .{ .handle = fd, .flags = .{ .nonblocking = false } };
}

pub fn dirOpenDir(_: ?*anyopaque, dir: Dir, sub_path: []const u8, _: Dir.OpenOptions) Dir.OpenError!Dir {
    var buf: [std.posix.PATH_MAX]u8 = undefined;
    const z = toPathZ(&buf, sub_path) catch return error.NameTooLong;
    const fd = openat(dir.handle, z.ptr, @bitCast(c.O{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }));
    if (fd < 0) return switch (c.errno(fd)) {
        .NOENT => error.FileNotFound,
        .ACCES, .PERM => error.AccessDenied,
        .NOTDIR => error.NotDir,
        .NAMETOOLONG => error.NameTooLong,
        else => error.Unexpected,
    };
    return .{ .handle = fd };
}

pub fn dirClose(_: ?*anyopaque, dirs: []const Dir) void {
    for (dirs) |d| _ = c.close(d.handle);
}

pub fn dirStat(_: ?*anyopaque, dir: Dir) Dir.StatError!Dir.Stat {
    var st: c.Stat = undefined;
    if (fstat(dir.handle, &st) != 0) return error.Unexpected;
    return statFromC(st);
}

pub fn dirStatFile(_: ?*anyopaque, dir: Dir, sub_path: []const u8, _: Dir.StatFileOptions) Dir.StatFileError!File.Stat {
    var buf: [std.posix.PATH_MAX]u8 = undefined;
    const z = toPathZ(&buf, sub_path) catch return error.NameTooLong;
    var st: c.Stat = undefined;
    if (fstatat(dir.handle, z.ptr, &st, 0) != 0) return switch (c.errno(-1)) {
        .NOENT => error.FileNotFound,
        .ACCES, .PERM => error.AccessDenied,
        .NOTDIR => error.NotDir,
        else => error.Unexpected,
    };
    return statFromC(st);
}

pub fn dirAccess(_: ?*anyopaque, dir: Dir, sub_path: []const u8, _: Dir.AccessOptions) Dir.AccessError!void {
    var buf: [std.posix.PATH_MAX]u8 = undefined;
    const z = toPathZ(&buf, sub_path) catch return error.NameTooLong;
    var st: c.Stat = undefined;
    if (fstatat(dir.handle, z.ptr, &st, 0) != 0) return error.FileNotFound;
}

pub fn fileStat(_: ?*anyopaque, file: File) File.StatError!File.Stat {
    var st: c.Stat = undefined;
    if (fstat(file.handle, &st) != 0) return error.Unexpected;
    return statFromC(st);
}

pub fn fileLength(_: ?*anyopaque, file: File) File.LengthError!u64 {
    var st: c.Stat = undefined;
    if (fstat(file.handle, &st) != 0) return error.Unexpected;
    return @intCast(st.size);
}

pub fn fileClose(_: ?*anyopaque, files: []const File) void {
    for (files) |f| _ = c.close(f.handle);
}

pub fn fileReadPositional(_: ?*anyopaque, file: File, data: []const []u8, offset: u64) File.ReadPositionalError!usize {
    var total: usize = 0;
    var off = offset;
    for (data) |slice| {
        if (slice.len == 0) continue;
        const n = pread(file.handle, slice.ptr, slice.len, @intCast(off));
        if (n < 0) return error.InputOutput;
        const un: usize = @intCast(n);
        total += un;
        off += un;
        if (un < slice.len) break;
    }
    return total;
}

pub fn fileSeekBy(_: ?*anyopaque, file: File, rel: i64) File.SeekError!void {
    if (lseek(file.handle, rel, c.SEEK.CUR) < 0) return error.Unseekable;
}

pub fn fileSeekTo(_: ?*anyopaque, file: File, abs: u64) File.SeekError!void {
    if (lseek(file.handle, @intCast(abs), c.SEEK.SET) < 0) return error.Unseekable;
}

pub fn fileMemoryMapCreate(_: ?*anyopaque, file: File, opts: File.MemoryMap.CreateOptions) File.MemoryMap.CreateError!File.MemoryMap {
    const prot: c.PROT = .{ .READ = opts.protection.read, .WRITE = opts.protection.write };
    const flags: c.MAP = .{ .TYPE = .PRIVATE };
    const ptr = c.mmap(null, opts.len, prot, flags, file.handle, @intCast(opts.offset));
    if (ptr == c.MAP_FAILED) return error.OutOfMemory;
    const aligned: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(ptr));
    return .{
        .file = file,
        .offset = opts.offset,
        .memory = aligned[0..opts.len],
        .section = {},
    };
}

pub fn fileMemoryMapDestroy(_: ?*anyopaque, mm: *File.MemoryMap) void {
    if (mm.memory.len > 0) _ = c.munmap(mm.memory.ptr, mm.memory.len);
    mm.memory = &.{};
}

pub fn fileMemoryMapRead(_: ?*anyopaque, _: *File.MemoryMap) File.ReadPositionalError!void {}
pub fn fileMemoryMapWrite(_: ?*anyopaque, _: *File.MemoryMap) File.WritePositionalError!void {}

pub fn operate(_: ?*anyopaque, op: Io.Operation) Io.Cancelable!Io.Operation.Result {
    switch (op) {
        .file_read_streaming => |r| {
            var total: usize = 0;
            for (r.data) |slice| {
                if (slice.len == 0) continue;
                const n = read(r.file.handle, slice.ptr, slice.len);
                if (n < 0) return .{ .file_read_streaming = error.InputOutput };
                const un: usize = @intCast(n);
                total += un;
                if (un < slice.len) break;
            }
            if (total == 0) return .{ .file_read_streaming = error.EndOfStream };
            return .{ .file_read_streaming = total };
        },
        else => @panic("ios_io: unsupported Io.Operation"),
    }
}

pub fn asyncEager(_: ?*anyopaque, result: []u8, _: std.mem.Alignment, context: []const u8, _: std.mem.Alignment, start: *const fn (*const anyopaque, *anyopaque) void) ?*Io.AnyFuture {
    start(context.ptr, result.ptr);
    return null;
}

pub fn groupAsyncEager(_: ?*anyopaque, _: *Io.Group, context: []const u8, _: std.mem.Alignment, start: *const fn (*const anyopaque) void) void {
    start(context.ptr);
}

pub fn nowFn(_: ?*anyopaque, clock: Io.Clock) Io.Timestamp {
    var ts: c.timespec = undefined;
    const cid: c.clockid_t = switch (clock) {
        .real => .REALTIME,
        .awake, .boot, .cpu_process, .cpu_thread => .MONOTONIC,
    };
    _ = c.clock_gettime(cid, &ts);
    return .{ .nanoseconds = @as(i96, ts.sec) * 1_000_000_000 + @as(i96, ts.nsec) };
}

pub fn sleepFn(_: ?*anyopaque, timeout: Io.Timeout) Io.Cancelable!void {
    const ns: i96 = switch (timeout) {
        .none => return,
        .duration => |d| d.raw.nanoseconds,
        .deadline => |dl| dl.raw.nanoseconds - nowFn(null, dl.clock).nanoseconds,
    };
    if (ns <= 0) return;
    const req: c.timespec = .{
        .sec = @intCast(@divTrunc(ns, 1_000_000_000)),
        .nsec = @intCast(@rem(ns, 1_000_000_000)),
    };
    _ = nanosleep(&req, null);
}

pub fn randomFn(_: ?*anyopaque, buf: []u8) void {
    if (buf.len > 0) arc4random_buf(buf.ptr, buf.len);
}

pub fn randomSecureFn(_: ?*anyopaque, buf: []u8) Io.RandomSecureError!void {
    if (buf.len > 0) arc4random_buf(buf.ptr, buf.len);
}
