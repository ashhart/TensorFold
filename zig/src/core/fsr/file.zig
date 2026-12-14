//! Phase-one Metal cold storage: no mapped payload and mandatory Darwin (macOS, iOS) cache-bypass setup.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
pub const File = struct {
    fd: platform.c.fd_t,
    size: u64,

    pub fn open(path: [:0]const u8) !File {
        if (comptime !builtin.os.tag.isDarwin()) return error.FsrNeedsMacOS;
        const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        errdefer _ = platform.c.close(fd);
        return borrow(fd);
    }

    /// `open` without the cache bypass, an owner's A/B switch: reads go through the OS file cache, the same bytes.
    pub fn openCached(path: [:0]const u8) !File {
        if (comptime !builtin.os.tag.isDarwin()) return error.FsrNeedsMacOS;
        const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        errdefer _ = platform.c.close(fd);
        return .{ .fd = fd, .size = try sizeOf(fd) };
    }

    /// The checkpoint owner closes borrowed descriptors only after every arena reader has joined.
    pub fn borrow(fd: platform.c.fd_t) !File {
        if (comptime !builtin.os.tag.isDarwin()) return error.FsrNeedsMacOS;
        try bypass(platform.c, fd);
        return .{ .fd = fd, .size = try sizeOf(fd) };
    }

    pub fn close(f: File) void {
        _ = platform.c.close(f.fd);
    }

    fn sizeOf(fd: platform.c.fd_t) !u64 {
        const size = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        if (size < 0) return error.StatFailed;
        return @intCast(size);
    }

    pub fn fileSize(f: File, which: usize) !u64 {
        if (which != 0) return error.NoFile;
        const actual = try sizeOf(f.fd);
        if (actual != f.size) return error.CheckpointChanged;
        return actual;
    }

    pub fn readAt(f: File, which: usize, out: []u8, offset: u64) !usize {
        if (which != 0) return error.NoFile;
        if (offset > std.math.maxInt(i64)) return error.InvalidTensorSpan;
        while (true) {
            const n = platform.c.pread(f.fd, out.ptr, out.len, @intCast(offset));
            if (n >= 0) return @intCast(n);
            if (platform.c._errno().* != @backingInt(platform.posix.E.INTR)) return error.ReadFailed;
        }
    }
};

/// Refuse if the kernel cannot enable bypass. Readahead hints are not a cache-bypass substitute.
pub fn bypass(comptime C: type, fd: C.fd_t) !void {
    if (comptime !builtin.os.tag.isDarwin()) return error.FsrNeedsMacOS;
    return requireCacheBypass(C, fd);
}

pub fn requireCacheBypass(comptime C: type, fd: C.fd_t) !void {
    if (C.fcntl(fd, C.F.NOCACHE, @as(c_int, 1)) < 0) return error.CacheBypassFailed;
}

test "FSR cache bypass is mandatory, with the exact F_NOCACHE command" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const C = struct {
        pub const fd_t = c_int;
        pub const F = struct {
            pub const NOCACHE = 48;
        };
        var failed = false;
        var calls: usize = 0;
        pub fn fcntl(fd: c_int, command: c_int, value: c_int) c_int {
            std.debug.assert(fd == 7 and command == 48 and value == 1);
            calls += 1;
            return if (failed) -1 else 0;
        }
    };
    try bypass(C, 7);
    C.failed = true;
    try std.testing.expectError(error.CacheBypassFailed, bypass(C, 7));
    try std.testing.expectEqual(@as(usize, 2), C.calls);
}

test "FSR real uncached fixture reads exact bytes and refuses a file truncated after open" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "weights", .data = "stored-components" });
    const path = try tmp.dir.realPathFileAlloc(io, "weights", a);
    defer a.free(path);
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(z);
    const file = try File.open(z);
    defer file.close();
    var bytes: [6]u8 = undefined;
    const r = @import("reader.zig");
    try r.read(file, .{ .file = 0, .offset = 7, .length = bytes.len }, &bytes);
    try std.testing.expectEqualStrings("compon", &bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "weights", .data = "short" });
    try std.testing.expectError(error.CheckpointChanged, r.read(file, .{ .file = 0, .offset = 0, .length = bytes.len }, &bytes));
}

test "FSR openCached reads the bytes open reads, through the file cache, and refuses a truncated file the same way" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "weights", .data = "stored-components" });
    const path = try tmp.dir.realPathFileAlloc(io, "weights", a);
    defer a.free(path);
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(z);
    const r = @import("reader.zig");
    var read: [2][6]u8 = undefined;
    const files = [_]File{ try File.open(z), try File.openCached(z) };
    defer for (files) |file| file.close();
    for (files, &read) |file, *bytes| try r.read(file, .{ .file = 0, .offset = 7, .length = bytes.len }, bytes);
    try std.testing.expectEqualStrings("compon", &read[0]);
    try std.testing.expectEqualSlices(u8, &read[0], &read[1]);
    try std.testing.expectEqual(files[0].size, files[1].size);
    try std.testing.expectError(error.OpenFailed, File.openCached("/nonexistent/fsr/weights"));
    try tmp.dir.writeFile(io, .{ .sub_path = "weights", .data = "short" });
    for (files, &read) |file, *bytes| {
        try std.testing.expectError(error.CheckpointChanged, r.read(file, .{ .file = 0, .offset = 0, .length = bytes.len }, bytes));
    }
}
