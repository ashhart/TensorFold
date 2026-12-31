//! Phase-one cold storage: no mapped payload and mandatory cache bypass (Darwin F_NOCACHE, Linux and Android O_DIRECT).
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const linux = builtin.os.tag == .linux; // Android too
pub const supported = builtin.os.tag.isDarwin() or linux;
/// Linux: what a direct read's offset, length and memory align to; a device with larger sectors is refused.
pub const direct_block = 4096;
/// Linux: most bytes one direct read returns; it lives on the reading thread's stack.
pub const direct_chunk = 256 * 1024;

pub const File = struct {
    fd: platform.c.fd_t,
    size: u64,

    pub fn open(path: [:0]const u8) !File {
        if (comptime !supported) return error.FsrNeedsMacOS;
        const how: platform.c.O = .{ .ACCMODE = .RDONLY, .CLOEXEC = true };
        const fd = if (comptime linux) try openDirect(platform.c, path) else platform.c.open(path, how);
        if (fd < 0) return error.OpenFailed;
        errdefer _ = platform.c.close(fd);
        return borrow(fd);
    }

    /// `open` without the cache bypass, an owner's A/B switch: reads go through the OS file cache, the same bytes.
    pub fn openCached(path: [:0]const u8) !File {
        if (comptime !supported) return error.FsrNeedsMacOS;
        const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        errdefer _ = platform.c.close(fd);
        return .{ .fd = fd, .size = try sizeOf(fd) };
    }

    /// The owner closes `fd` after every reader has joined; on Linux it opens it O_DIRECT and aligns its own reads.
    pub fn borrow(fd: platform.c.fd_t) !File {
        if (comptime !supported) return error.FsrNeedsMacOS;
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
        if (comptime linux) return readDirect(platform.c, f.fd, out, offset);
        while (true) {
            const n = platform.c.pread(f.fd, out.ptr, out.len, @intCast(offset));
            if (n >= 0) return @intCast(n);
            if (platform.c._errno().* != @backingInt(platform.posix.E.INTR)) return error.ReadFailed;
        }
    }
};

/// Refuse if the kernel cannot enable bypass. Readahead hints are not a cache-bypass substitute.
pub fn bypass(comptime C: type, fd: C.fd_t) !void {
    if (comptime !supported) return error.FsrNeedsMacOS;
    if (comptime linux) return requireDirect(C, fd);
    return requireCacheBypass(C, fd);
}

pub fn requireCacheBypass(comptime C: type, fd: C.fd_t) !void {
    if (C.fcntl(fd, C.F.NOCACHE, @as(c_int, 1)) < 0) return error.CacheBypassFailed;
}

/// Asks for O_DIRECT in the open itself, because a FUSE server never hears of a flag set later.
pub fn openDirect(comptime C: type, path: [:0]const u8) !C.fd_t {
    const fd = C.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true });
    if (fd >= 0) return fd;
    return if (errnoOf() == .INVAL) error.CacheBypassFailed else error.OpenFailed;
}

/// Sets O_DIRECT and compares full-size direct reads with ordinary ones: some FUSE storage answers with zeros.
pub fn requireDirect(comptime C: type, fd: C.fd_t) !void {
    const flags = C.fcntl(fd, C.F.GETFL, @as(c_int, 0));
    if (flags < 0) return error.CacheBypassFailed;
    const direct: c_int = @bitCast(@as(u32, @bitCast(C.O{ .DIRECT = true })));
    if (C.fcntl(fd, C.F.SETFL, flags | direct) < 0) return error.CacheBypassFailed;
    errdefer _ = C.fcntl(fd, C.F.SETFL, flags);
    const actual = C.fcntl(fd, C.F.GETFL, @as(c_int, 0));
    if (actual < 0 or actual & direct == 0) return error.CacheBypassFailed;
    // The ordinary reads get their own descriptor, so a reader already on `fd` never loses O_DIRECT.
    var name: [32]u8 = undefined;
    const self = std.fmt.bufPrintSentinel(&name, "/proc/self/fd/{d}", .{fd}, 0) catch unreachable;
    const plain = C.open(self, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (plain < 0) return error.OpenFailed;
    defer _ = C.close(plain);
    const end = C.lseek(plain, 0, C.SEEK.END); // Never move the owner's file position during a probe.
    if (end < 0) return error.StatFailed;
    const size: u64 = @intCast(end);
    const last = std.mem.alignForward(u64, size -| direct_chunk, direct_block);
    var buffer: [direct_chunk]u8 align(direct_block) = undefined;
    var sums: [2][3]u64 = undefined;
    // Direct first, so that pages the ordinary reads cache cannot answer it.
    for ([_]C.fd_t{ fd, plain }, &sums) |source, *pass| {
        for ([_]u64{ 0, std.mem.alignBackward(u64, size / 2, direct_block), last }, pass) |at, *sum| {
            const want: usize = @intCast(@min(buffer.len, size -| at));
            if (try fill(C, source, &buffer, at, want) < want) return error.DirectReadMismatch;
            sum.* = std.hash.Wyhash.hash(0, buffer[0..want]);
        }
    }
    if (!std.mem.eql(u64, &sums[0], &sums[1])) return error.DirectReadMismatch;
}

fn errnoOf() platform.posix.E {
    return @fromBackingInt(@as(u16, @intCast(platform.c._errno().*)));
}

/// Aligned reads from `from` until `want` bytes are in or the file ends; asks for all of `buffer`. EINVAL is a refusal.
fn fill(comptime C: type, fd: C.fd_t, buffer: []align(direct_block) u8, from: u64, want: usize) !usize {
    var got: usize = 0;
    while (got < want) { // a short read goes on from its last whole block, so every read stays aligned
        const at = std.mem.alignBackward(usize, got, direct_block);
        const n = C.pread(fd, buffer.ptr + at, buffer.len - at, @intCast(from + at));
        if (n < 0) switch (errnoOf()) {
            .INTR => continue,
            .INVAL => return error.CacheBypassFailed,
            else => return error.ReadFailed,
        };
        if (at + @as(usize, @intCast(n)) <= got) break; // no further than before: the file ends here
        got = at + @as(usize, @intCast(n));
    }
    return got;
}

/// Bytes at `offset` through an aligned buffer, as pread: a short count, or 0 at the end.
pub fn readDirect(comptime C: type, fd: C.fd_t, out: []u8, offset: u64) !usize {
    var buffer: [direct_chunk]u8 align(direct_block) = undefined;
    const from = std.mem.alignBackward(u64, offset, direct_block);
    const lead: usize = @intCast(offset - from);
    const ask = @min(buffer.len, std.mem.alignForward(usize, lead + out.len, direct_block));
    const n = @min(try fill(C, fd, buffer[0..ask], from, lead + 1) -| lead, out.len);
    @memcpy(out[0..n], buffer[lead..][0..n]);
    return n;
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
    if (comptime !supported) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "weights", .data = "stored-components" });
    const path = try tmp.dir.realPathFileAlloc(io, "weights", a);
    defer a.free(path);
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(z);
    try @import("direct_test_support.zig").needDirect(z);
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
    if (comptime !supported) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "weights", .data = "stored-components" });
    const path = try tmp.dir.realPathFileAlloc(io, "weights", a);
    defer a.free(path);
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(z);
    try @import("direct_test_support.zig").needDirect(z);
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
