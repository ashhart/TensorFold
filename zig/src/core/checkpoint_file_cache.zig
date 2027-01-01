//! Best-effort release of copied checkpoint pages, with or without a live shard mapping.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");

/// Only after all readers joined and any deferred copies finished; this never touches the copied Metal buffers.
pub fn release(fd: anytype) void { // a C fd or a File handle (a pointer on Windows): only macOS reads it
    if (builtin.os.tag == .macos) {
        const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        if (end <= 0) return;
        const len = std.math.cast(usize, end) orelse return;
        const map = std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0) catch return;
        defer std.posix.munmap(map);
        invalidateShared(map);
    } else if (builtin.os.tag == .linux) {
        if (fd < 0) return;
        _ = std.os.linux.fadvise(fd, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
    }
}

fn invalidateShared(bytes: []align(std.heap.page_size_min) const u8) void {
    // std.posix.msync treats EBUSY as unreachable; a cache hint must tolerate locked pages and I/O errors.
    _ = platform.c.msync(bytes.ptr, bytes.len, platform.c.MSF.SYNC | platform.c.MSF.INVALIDATE);
}

/// Invalidate UBC through the read-only MAP_SHARED shard mapping, without unmapping it.
pub fn releaseExcept(map: []align(std.heap.page_size_min) u8, file: std.Io.File, keep: []const []const u8, scratch: std.mem.Allocator) void {
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return;
    dropExcept(map, keep, scratch, std.heap.pageSize(), file, evictGap);
}

fn evictGap(file: std.Io.File, map: []align(std.heap.page_size_min) u8, lo: usize, hi: usize) void {
    if (builtin.os.tag == .macos) {
        invalidateShared(@alignCast(map[lo..hi]));
    } else if (builtin.os.tag == .linux) {
        _ = std.os.linux.madvise(map.ptr + lo, hi - lo, std.os.linux.MADV.DONTNEED);
        @import("checkpoint_drop.zig").range(file, lo, hi - lo); // Suppressed while TP peers load.
    }
}

fn dropExcept(map: anytype, keep: []const []const u8, scratch: std.mem.Allocator, page: usize, context: anytype, comptime evict: anytype) void {
    var local: [8][2]usize = undefined;
    // If we cannot track all retained pages, skip the hint rather than evict any of them.
    const spans = if (keep.len <= local.len) local[0..keep.len] else scratch.alloc([2]usize, keep.len) catch return;
    defer if (spans.len > local.len) scratch.free(spans);
    const base = @intFromPtr(map.ptr);
    const end = base + map.len;
    var n: usize = 0;
    for (keep) |bytes| {
        const start = @intFromPtr(bytes.ptr);
        const lo = @max(base, start);
        const hi = @min(end, start +| bytes.len);
        if (lo >= hi) continue;
        spans[n] = .{
            std.mem.alignBackward(usize, lo - base, page),
            @min(map.len, std.mem.alignForward(usize, hi - base, page)),
        };
        n += 1;
    }
    std.mem.sort([2]usize, spans[0..n], {}, struct {
        fn less(_: void, x: [2]usize, y: [2]usize) bool {
            return x[0] < y[0];
        }
    }.less);
    var at: usize = 0;
    for (spans[0..n]) |span| {
        if (at < span[0]) evict(context, map, at, span[0]);
        at = @max(at, span[1]);
    }
    if (at < map.len) evict(context, map, at, map.len);
}

/// macOS: page-aligned reads on this descriptor bypass the file cache (F_NOCACHE); soft no-op on failure.
pub fn bypass(fd: platform.c.fd_t) bool {
    if (builtin.os.tag == .macos) return platform.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1)) == 0;
    return false;
}

extern "c" fn mincore(addr: *const anyopaque, len: usize, vec: [*]u8) c_int;

fn cached(fd: platform.c.fd_t, len: usize) !usize {
    const map = try std.posix.mmap(null, len, .{}, .{ .TYPE = .SHARED }, fd, 0);
    defer std.posix.munmap(map);
    const vec = try std.testing.allocator.alloc(u8, (len + std.heap.pageSize() - 1) / std.heap.pageSize());
    defer std.testing.allocator.free(vec);
    try std.testing.expectEqual(@as(c_int, 0), mincore(map.ptr, len, vec.ptr));
    var n: usize = 0;
    for (vec) |v| n += v & 1;
    return n;
}

test "copied shard pages leave the file cache without changing the copy or stored bytes" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = try a.alloc(u8, (4 << 20) + 17);
    defer a.free(data);
    for (data, 0..) |*v, i| v.* = @truncate(i *% 1772 +% 1039);
    try tmp.dir.writeFile(io, .{ .sub_path = "shard.bin", .data = data });
    const path = try tmp.dir.realPathFileAlloc(io, "shard.bin", a);
    defer a.free(path);
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const fd = platform.c.open(z, .{ .ACCMODE = .RDONLY });
    try std.testing.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fsync(fd));
    const copy = try a.alloc(u8, data.len);
    defer a.free(copy);
    try std.testing.expectEqual(@as(isize, @intCast(copy.len)), platform.c.pread(fd, copy.ptr, copy.len, 0));
    try std.testing.expect(try cached(fd, data.len) > 0);
    release(fd);
    try std.testing.expectEqual(@as(usize, 0), try cached(fd, data.len));
    try std.testing.expectEqualSlices(u8, data, copy);
    const stored = try tmp.dir.readFileAlloc(io, "shard.bin", a, .limited(data.len + 1));
    defer a.free(stored);
    try std.testing.expectEqualSlices(u8, data, stored);
    release(-1); // Failure of a hint cannot become a checkpoint-open failure.
}

test "bypassed shard reads never enter the file cache; a plain descriptor's still do" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = try a.alloc(u8, 4 << 20); // a whole number of 16 KiB pages, so the reads are aligned
    defer a.free(data);
    for (data, 0..) |*v, i| v.* = @truncate(i *% 1772 +% 1039);
    try tmp.dir.writeFile(io, .{ .sub_path = "shard.bin", .data = data });
    const path = try tmp.dir.realPathFileAlloc(io, "shard.bin", a);
    defer a.free(path);
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const fd = platform.c.open(z, .{ .ACCMODE = .RDONLY });
    try std.testing.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    const plain = platform.c.open(z, .{ .ACCMODE = .RDONLY });
    try std.testing.expect(plain >= 0);
    defer _ = platform.c.close(plain);
    release(fd); // drop the writer's pages so each descriptor's read fills the cache itself
    try std.testing.expectEqual(@as(usize, 0), try cached(fd, data.len));
    try std.testing.expect(bypass(fd));
    const copy = try a.alloc(u8, data.len);
    defer a.free(copy);
    try std.testing.expectEqual(@as(isize, @intCast(copy.len)), platform.c.pread(fd, copy.ptr, copy.len, 0));
    try std.testing.expectEqual(@as(usize, 0), try cached(fd, data.len));
    try std.testing.expectEqualSlices(u8, data, copy);
    try std.testing.expectEqual(@as(isize, @intCast(copy.len)), platform.c.pread(plain, copy.ptr, copy.len, 0));
    try std.testing.expect(try cached(plain, data.len) > 0);
}

test "empty shards need no mapping to release their cache" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(io, "empty", .{});
    defer file.close(io);
    release(file.handle);
    try std.testing.expectEqual(@as(u64, 0), try file.length(io));
}

test "linux POSIX_FADV_DONTNEED release preserves file bytes and ignores invalid fds" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = "linux-fadv-dontneed-shard-payload";
    try tmp.dir.writeFile(io, .{ .sub_path = "shard.bin", .data = data });
    const file = try tmp.dir.openFile(io, "shard.bin", .{});
    defer file.close(io);
    release(file.handle);
    release(@as(i32, -1));
    const stored = try tmp.dir.readFileAlloc(io, "shard.bin", a, .limited(data.len + 1));
    defer a.free(stored);
    try std.testing.expectEqualSlices(u8, data, stored);
}

test "release excludes whole kept pages, including at unaligned edges" {
    const Record = struct {
        gaps: std.ArrayList([2]usize) = .empty,
        fn add(self: *@This(), _: []const u8, lo: usize, hi: usize) void {
            self.gaps.append(std.testing.allocator, .{ lo, hi }) catch @panic("test allocation failed");
        }
    };
    const page = 16;
    var storage: [10 * page]u8 = undefined;
    const map: []const u8 = storage[page..][0 .. 7 * page + 3];
    const cases = .{
        .{ &.{}, &.{.{ 0, map.len }} },
        .{ &.{map}, &.{} },
        .{ &.{ storage[0..page], storage[9 * page ..], map[7..7] }, &.{.{ 0, map.len }} },
        .{ &.{ map[5 * page + 1 ..][0..2], map[page + 1 ..][0..2], map[2 * page ..][0..page], map[page + 3 ..][0..1] }, &.{ .{ 0, page }, .{ 3 * page, 5 * page }, .{ 6 * page, map.len } } },
        .{ &.{ storage[page - 1 ..][0..2], storage[8 * page + 2 ..][0..2] }, &.{.{ page, 7 * page }} },
        .{ &@as([9][]const u8, @splat(map[page..][0..1])), &.{ .{ 0, page }, .{ 2 * page, map.len } } },
    };
    inline for (cases) |case| {
        var rec: Record = .{};
        defer rec.gaps.deinit(std.testing.allocator);
        dropExcept(map, case[0], std.testing.allocator, page, &rec, Record.add);
        try std.testing.expectEqualSlices([2]usize, case[1], rec.gaps.items);
    }
    var rec: Record = .{};
    defer rec.gaps.deinit(std.testing.allocator);
    dropExcept(map, &@as([9][]const u8, @splat(map)), std.testing.failing_allocator, page, &rec, Record.add);
    try std.testing.expectEqual(@as(usize, 0), rec.gaps.items.len);
}

test "Darwin invalidates only non-kept UBC pages of a live shared mapping" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const page = std.heap.pageSize();
    const data = try a.alloc(u8, 4 * page + 17);
    defer a.free(data);
    @memset(data, 0x5a);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "mapped", .data = data });
    const file = try tmp.dir.openFile(io, "mapped", .{});
    defer file.close(io);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fsync(file.handle));
    var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = data.len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    try std.testing.expect(map.section != null);
    try std.testing.expectEqualSlices(u8, data, map.memory);
    var pages: [5]u8 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), mincore(map.memory.ptr, data.len, &pages));
    for (pages) |flags| try std.testing.expectEqual(@as(u8, 1), flags & 1);
    releaseExcept(map.memory, file, &.{ map.memory[page + 3 ..][0..1], map.memory[3 * page + 5 ..][0..1] }, a);
    try std.testing.expectEqual(@as(c_int, 0), mincore(map.memory.ptr, data.len, &pages));
    for (pages, [_]u8{ 0, 1, 0, 1, 0 }) |flags, expected| try std.testing.expectEqual(expected, flags & 1);
    try std.testing.expectEqualSlices(u8, data, map.memory); // Evicted pages refault at the same addresses.
}
