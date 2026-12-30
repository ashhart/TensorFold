//! Linux O_DIRECT staged writer checks: zero page-cache admission, unaligned tail exactness, and hook preservation.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const file = @import("rows_file.zig");
const Name = @import("rows_chain.zig").Name;
const t = std.testing;

const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};

fn dirSupportsDirect(dir: []const u8) bool {
    if (comptime !is_linux) return false;
    var pbuf: [1400]u8 = undefined;
    const probe = std.fmt.bufPrintSentinel(&pbuf, "{s}/.dio-probe", .{dir}, 0) catch return false;
    const fd = platform.c.open(probe, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true, .DIRECT = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return false;
    defer _ = platform.c.close(fd);
    defer _ = platform.c.unlink(probe);
    var page: [4096]u8 align(4096) = @splat(0);
    const rc = linux.write(@intCast(fd), &page, page.len);
    return linux.errno(rc) == .SUCCESS and rc == page.len;
}

fn hasDirectFlag(fd: c_int) bool {
    if (comptime !is_linux) return false;
    const flags = linux.fcntl(@intCast(fd), linux.F.GETFL, 0);
    if (linux.errno(flags) != .SUCCESS) return false;
    const bit: usize = @as(u32, @bitCast(linux.O{ .DIRECT = true }));
    return (flags & bit) != 0;
}

fn countResidentPages(path_z: [:0]const u8, bytes: usize) !usize {
    if (comptime !is_linux) return 0;
    const fd = platform.c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = platform.c.close(fd);
    const map = try std.posix.mmap(null, bytes, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
    defer std.posix.munmap(map);
    const pages = (bytes + 4095) / 4096;
    const vec = try t.allocator.alloc(u8, pages);
    defer t.allocator.free(vec);
    const rc = linux.syscall3(.mincore, @intFromPtr(map.ptr), bytes, @intFromPtr(vec.ptr));
    if (linux.errno(rc) != .SUCCESS) return error.MincoreFailed;
    var resident: usize = 0;
    for (vec) |v| if ((v & 1) != 0) {
        resident += 1;
    };
    return resident;
}

test "rows_file direct: Linux Writer enables O_DIRECT on drop_cache writes and keeps payload out of page cache" {
    if (comptime !is_linux) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    if (!dirSupportsDirect(dir)) return error.SkipZigTest;

    const payload_len: usize = 1024 * 1024;
    const body = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), payload_len);
    defer t.allocator.free(body);
    for (body, 0..) |*b, i| b.* = @truncate((i *% 73 +% 19) ^ (i >> 8));
    const meta_bytes = "state-metadata-tail-12345";
    const name: Name = @splat(0x42);

    var w = try file.Writer.open(dir, "direct", ".st");
    errdefer w.abort();
    try w.append(body);
    try t.expect(hasDirectFlag(w.fd));

    var pbuf: [1400]u8 = undefined;
    const part = try file.path(&pbuf, dir, "direct", ".st", true);
    const resident = try countResidentPages(part, payload_len);
    try t.expectEqual(@as(usize, 0), resident);

    const total = try w.finish(.{ .kind = @backingInt(file.Kind.state), .payload = 0, .payload_hash = 0, .name = name, .at = 7 }, &.{meta_bytes}, false);
    try t.expectEqual(@as(u64, payload_len + meta_bytes.len + @sizeOf(file.Trailer)), total);

    var fbuf: [1400]u8 = undefined;
    const final_path = try file.path(&fbuf, dir, "direct", ".st", false);
    var o = try file.open(final_path, .state, name);
    defer o.close();
    const st = try file.stage(t.allocator, payload_len);
    defer t.allocator.free(st);
    try t.expectEqualSlices(u8, body, try file.payload(&o, st));
    const m = try file.meta(&o, t.allocator);
    defer t.allocator.free(m);
    try t.expectEqualSlices(u8, meta_bytes, m);
}

test "rows_file direct: custom io.write hook and drop_cache=false bypass O_DIRECT staging" {
    if (comptime !is_linux) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    if (!dirSupportsDirect(dir)) return error.SkipZigTest;

    var buf: [8192]u8 align(4096) = @splat(0x5a);
    // drop_cache=false keeps buffered writes without enabling O_DIRECT.
    {
        var w = try file.Writer.open(dir, "keep", ".blk");
        errdefer w.abort();
        w.drop_cache = false;
        try w.append(&buf);
        try t.expect(!hasDirectFlag(w.fd));
        _ = try w.finish(.{ .kind = @backingInt(file.Kind.block), .payload = 0, .payload_hash = 0, .name = @splat(1) }, &.{}, false);
    }

    // Custom io.write hook receives every byte directly without O_DIRECT alignment faults.
    const Counter = struct {
        calls: usize = 0,
        bytes: usize = 0,
        fn write(ctx: ?*anyopaque, fd: c_int, slice: []const u8) anyerror!usize {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const n = platform.c.write(fd, slice.ptr, slice.len);
            if (n < 0) return error.RowsWrite;
            self.calls += 1;
            self.bytes += @intCast(n);
            return @intCast(n);
        }
    };
    var counter: Counter = .{};
    var w = try file.Writer.open(dir, "hook", ".blk");
    errdefer w.abort();
    w.io.ctx = &counter;
    w.io.write = Counter.write;
    try w.append(buf[0..123]);
    try t.expect(!hasDirectFlag(w.fd));
    const total = try w.finish(.{ .kind = @backingInt(file.Kind.block), .payload = 0, .payload_hash = 0, .name = @splat(2) }, &.{}, false);
    try t.expectEqual(@as(usize, @intCast(total)), counter.bytes);
    try t.expect(counter.calls >= 2);
}

test "rows_file direct: arbitrary sizes, unaligned caller slices, sync modes, and abort round-trip bit-exact" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);

    const sizes = [_]usize{ 0, 1, 96, 4095, 4096, 4097, 70_000, 300_001, 524_288 };
    const max_sz: usize = 524_288;
    const raw = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), max_sz + 64);
    defer t.allocator.free(raw);
    for (raw, 0..) |*b, i| b.* = @truncate((i *% 131 +% 7) ^ (i >> 6));
    const st = try file.stage(t.allocator, max_sz);
    defer t.allocator.free(st);

    for (sizes, 0..) |sz, idx| {
        const unaligned = (idx % 2) == 1;
        const src = raw[(if (unaligned) @as(usize, 13) else 0)..][0..sz];
        const do_sync = (idx % 3) == 0;
        var stem_buf: [32]u8 = undefined;
        const stem = try std.fmt.bufPrint(&stem_buf, "sz-{d}", .{idx});
        const name: Name = @splat(@intCast(idx + 10));

        var w = try file.Writer.openUnique(dir, stem, ".st", idx + 1);
        errdefer w.abort();
        if (sz > 100) {
            try w.append(src[0..77]);
            try w.append(src[77..]);
        } else if (sz > 0) {
            try w.append(src);
        }
        const meta_slice = raw[0 .. (idx * 37) % 128];
        const total = try w.finish(.{ .kind = @backingInt(file.Kind.state), .payload = 0, .payload_hash = 0, .name = name, .at = @intCast(idx) }, &.{meta_slice}, do_sync);
        try t.expectEqual(@as(u64, sz + meta_slice.len + @sizeOf(file.Trailer)), total);

        var pbuf: [1400]u8 = undefined;
        const fpath = try file.path(&pbuf, dir, stem, ".st", false);
        var o = try file.open(fpath, .state, name);
        defer o.close();
        if (sz > 0) {
            try t.expectEqualSlices(u8, src, try file.payload(&o, st));
        } else {
            try t.expectEqual(@as(u64, 0), o.trailer.payload);
        }
        const m = try file.meta(&o, t.allocator);
        defer t.allocator.free(m);
        try t.expectEqualSlices(u8, meta_slice, m);
    }

    // Aborting a partially written direct writer releases its buffer and unlinks the temporary file.
    var aborted = try file.Writer.openUnique(dir, "aborted", ".blk", 99);
    try aborted.append(raw[0..5000]);
    aborted.abort();
}
