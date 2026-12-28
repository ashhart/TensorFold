//! Parallel pread, sequential fadvise, and 2-layer readahead for DeepSeek V4.1 prepared cache files.
const std = @import("std");
const builtin = @import("builtin");
const direct_io = @import("core").direct_io;

// PLI Labs measured 1.6 vs 2.5 GiB/s with four buffered vs direct readers on one x86 weight file.
pub fn reopenDirect(file: std.Io.File) ?direct_io.File {
    if (comptime builtin.os.tag != .linux) return null;
    // A concurrent writer may replace the path. Read the payload from the same inode as the header.
    var buf: [64]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&buf, "/proc/self/fd/{d}", .{file.handle}, 0) catch return null;
    var d = direct_io.File.open(path) catch return null;
    if (d.direct) return d;
    d.close();
    return null;
}

pub const min_parallel_bytes: usize = 4 << 20;
pub const min_chunk_bytes: usize = 1 << 20;
pub const max_workers: usize = 4;
const page_bytes: usize = 4096;

/// Returns worker count for reading `len` bytes, honoring `readers` (0 uses default, 1 stays serial).
pub fn effectiveWorkers(readers: usize, len: usize) usize {
    if (comptime builtin.os.tag != .linux) return 1;
    if (len < min_parallel_bytes or readers == 1) return 1;
    const requested: usize = if (readers == 0) max_workers else @min(readers, max_workers);
    return @max(@as(usize, 1), @min(requested, len / min_chunk_bytes));
}

/// Hints sequential kernel readahead for an open prepared file on Linux.
pub fn adviseSequential(file: std.Io.File) void {
    if (comptime builtin.os.tag == .linux) {
        if (file.handle >= 0) {
            _ = std.os.linux.fadvise(file.handle, 0, 0, std.os.linux.POSIX_FADV.SEQUENTIAL);
        }
    }
}

/// Reads a prepared tensor payload into `data`, using parallel page-aligned pread on Linux when beneficial.
pub fn readPayload(file: std.Io.File, payload: ?direct_io.File, io: std.Io, data: []u8, offset: u64, readers: usize) !void {
    if (comptime builtin.os.tag == .linux) {
        // Hold worker count fixed to separate the page cache effect from the older serial-to-parallel speedup.
        const nw = effectiveWorkers(readers, data.len);
        const end = std.math.add(u64, offset, data.len) catch return error.Truncated;
        if (file.handle >= 0 and end <= std.math.maxInt(i64)) {
            if (payload) |d| {
                if (offset % direct_io.alignment == 0) return readParallelLinux(d, data, offset, nw);
            }
            if (nw > 1) return readParallelLinux(file.handle, data, offset, nw);
        }
    }
    if (try file.readPositionalAll(io, data, offset) != data.len) return error.Truncated;
}

/// Prefetches the first two prepared files before layer 0 begins.
pub fn warmStart(c: anytype, layers: usize) void {
    if (layers == 0) {
        c.willNeed("top");
        return;
    }
    c.willNeed("L0");
    c.willNeed(if (layers > 1) "L1" else "top");
}

/// Prefetches two prepared files ahead of layer `i` to overlap kernel readahead with load and upload.
pub fn warmStep(c: anytype, i: usize, layers: usize) void {
    if (i + 2 < layers) {
        var buf: [16]u8 = undefined;
        c.willNeed(std.fmt.bufPrint(&buf, "L{d}", .{i + 2}) catch return);
    } else if (i + 2 == layers) {
        c.willNeed("top");
    }
}

fn readParallelLinux(fd: anytype, data: []u8, offset: u64, nw: usize) !void {
    if (comptime builtin.os.tag != .linux) unreachable;
    const readSlice = if (@TypeOf(fd) == direct_io.File) directSlice else preadSliceLinux;
    const SliceTask = struct {
        off: u64,
        dst: []u8,
    };
    const raw_chunk = (data.len + nw - 1) / nw;
    const chunk = (raw_chunk + page_bytes - 1) & ~(page_bytes - 1);
    var tasks: [max_workers]SliceTask = undefined;
    var task_count: usize = 0;
    var pos: usize = 0;
    while (pos < data.len and task_count < max_workers) : (task_count += 1) {
        const take = if (task_count + 1 == max_workers) data.len - pos else @min(chunk, data.len - pos);
        tasks[task_count] = .{ .off = offset + pos, .dst = data[pos .. pos + take] };
        pos += take;
    }
    var failed = std.atomic.Value(bool).init(false);
    var threads: [max_workers]?std.Thread = @splat(null);
    var inline_mask: [max_workers]bool = @splat(false);
    for (1..task_count) |idx| {
        threads[idx] = std.Thread.spawn(.{}, readSlice, .{ fd, tasks[idx].dst, tasks[idx].off, &failed }) catch blk: {
            inline_mask[idx] = true;
            break :blk null;
        };
    }
    readSlice(fd, tasks[0].dst, tasks[0].off, &failed);
    for (1..task_count) |idx| {
        if (inline_mask[idx]) readSlice(fd, tasks[idx].dst, tasks[idx].off, &failed);
    }
    for (1..task_count) |idx| {
        if (threads[idx]) |t| t.join();
    }
    if (failed.load(.acquire)) return error.Truncated;
}

fn directSlice(d: direct_io.File, dst: []u8, base_off: u64, failed: *std.atomic.Value(bool)) void {
    // Builder owns 16-byte aligned buffers. Only whole, aligned pages may be widened in place.
    var stage: [64 << 10]u8 align(direct_io.alignment) = undefined;
    const aligned = std.mem.isAligned(@intFromPtr(dst.ptr), direct_io.alignment);
    var done: usize = 0;
    while (done < dst.len and !failed.load(.monotonic)) {
        const left = dst.len - done;
        const whole = aligned and left >= direct_io.alignment;
        const n = if (whole) @min(direct_io.chunk, std.mem.alignBackward(usize, left, direct_io.alignment)) else @min(stage.len, left);
        const out = dst[done..][0..n];
        const buf: direct_io.Buffer = if (whole) @alignCast(out) else &stage;
        const bytes = d.read(buf, base_off + done, n) catch {
            failed.store(true, .release);
            return;
        };
        // A rounded read of the last partial page must never overwrite a neighbour or the next slice.
        if (!whole) @memcpy(out, bytes);
        done += n;
    }
}

fn preadSliceLinux(fd: i32, dst: []u8, base_off: u64, failed: *std.atomic.Value(bool)) void {
    if (comptime builtin.os.tag != .linux) unreachable;
    const linux = std.os.linux;
    var done: usize = 0;
    while (done < dst.len) {
        if (failed.load(.monotonic)) return;
        const off: i64 = @intCast(base_off + done);
        const rc = linux.pread(fd, dst[done..].ptr, dst.len - done, off);
        switch (linux.errno(rc)) {
            .SUCCESS => {
                if (rc == 0) {
                    failed.store(true, .release);
                    return;
                }
                done += rc;
            },
            .INTR => continue,
            else => {
                failed.store(true, .release);
                return;
            },
        }
    }
}

test "effectiveWorkers honors reader limits and minimum parallel threshold" {
    try std.testing.expectEqual(@as(usize, 1), effectiveWorkers(0, min_parallel_bytes - 1));
    try std.testing.expectEqual(@as(usize, 1), effectiveWorkers(1, 32 << 20));
    if (comptime builtin.os.tag == .linux) {
        try std.testing.expectEqual(@as(usize, 4), effectiveWorkers(0, 32 << 20));
        try std.testing.expectEqual(@as(usize, 2), effectiveWorkers(2, 32 << 20));
        try std.testing.expectEqual(@as(usize, 4), effectiveWorkers(8, 32 << 20));
    } else {
        try std.testing.expectEqual(@as(usize, 1), effectiveWorkers(0, 32 << 20));
    }
}

test "warmStart and warmStep prefetch every prepared tag once with a two-file window" {
    const Recorder = struct {
        count: usize = 0,
        tags: [8][8]u8 = undefined,
        lens: [8]usize = @splat(0),

        fn willNeed(r: *@This(), tag: []const u8) void {
            const idx = r.count;
            r.count += 1;
            @memcpy(r.tags[idx][0..tag.len], tag);
            r.lens[idx] = tag.len;
        }

        fn expect(r: *const @This(), want: []const []const u8) !void {
            try std.testing.expectEqual(want.len, r.count);
            for (want, 0..) |w, idx| {
                try std.testing.expectEqualStrings(w, r.tags[idx][0..r.lens[idx]]);
            }
        }
    };
    const cases = .{
        .{ 0, &[_][]const u8{"top"} },
        .{ 1, &[_][]const u8{ "L0", "top" } },
        .{ 2, &[_][]const u8{ "L0", "L1", "top" } },
        .{ 4, &[_][]const u8{ "L0", "L1", "L2", "L3", "top" } },
    };
    inline for (cases) |tc| {
        var rec: Recorder = .{};
        warmStart(&rec, tc[0]);
        for (0..tc[0]) |i| warmStep(&rec, i, tc[0]);
        try rec.expect(tc[1]);
    }
}

test "multi-MiB prepared payloads round-trip bit-exactly across parallel and serial readers" {
    const prepared = @import("prepared.zig");
    const named = @import("named.zig");
    const pack_mod = @import("pack.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    var p = pack_mod.Pack.init(a);
    defer p.deinit();
    const key: prepared.Key = .{ .rank = 0, .world = 1, .o_groups = 4, .blocks = &.{0}, .dspark = false };
    var c = try prepared.Cache.open(a, io, root, try prepared.packDigest(io, &p), key, true, true);
    defer c.deinit();
    var src: named.Builder = .{ .gpa = a, .io = io, .pack = &p };
    defer src.deinit();
    const big_len: usize = (9 << 20) + 313;
    const big = try a.alignedAlloc(u8, .@"16", big_len);
    for (big, 0..) |*byte, idx| byte.* = @truncate((idx *% 131) ^ (idx >> 7) ^ 0x5a);
    try src.out.append(a, .{
        .name = try a.dupe(u8, "big"),
        .kind = .u8,
        .shape = .{ big_len, 1, 1, 1 },
        .rank = 1,
        .bytes = big,
    });
    const small = try a.alignedAlloc(u8, .@"16", 65536);
    for (small, 0..) |*byte, idx| byte.* = @truncate((idx *% 17) +% 3);
    try src.out.append(a, .{
        .name = try a.dupe(u8, "small"),
        .kind = .u8,
        .shape = .{ small.len, 1, 1, 1 },
        .rank = 1,
        .bytes = small,
    });
    try c.put(&src, "L0");
    for ([_]bool{ false, true }) |direct| {
        c.direct = direct;
        for ([_]usize{ 4, 1, 0 }) |readers| {
            for ([_]bool{ true, false }) |verify| {
                c.verify = verify;
                var back: named.Builder = .{ .gpa = a, .io = io, .pack = &p, .readers = readers };
                defer back.deinit();
                try std.testing.expect(try c.get(&back, "L0", src.out.items));
                try std.testing.expectEqual(@as(usize, 2), back.out.items.len);
                try std.testing.expectEqualSlices(u8, src.out.items[0].bytes, back.out.items[0].bytes);
                try std.testing.expectEqualSlices(u8, src.out.items[1].bytes, back.out.items[1].bytes);
            }
        }
    }
}

test "parallel readPayload rejects a truncated tail chunk cleanly" {
    const prepared = @import("prepared.zig");
    const named = @import("named.zig");
    const pack_mod = @import("pack.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    var p = pack_mod.Pack.init(a);
    defer p.deinit();
    const key: prepared.Key = .{ .rank = 0, .world = 1, .o_groups = 4, .blocks = &.{0}, .dspark = false };
    var c = try prepared.Cache.open(a, io, root, try prepared.packDigest(io, &p), key, true, false);
    defer c.deinit();
    var src: named.Builder = .{ .gpa = a, .io = io, .pack = &p };
    defer src.deinit();
    const big = try a.alignedAlloc(u8, .@"16", 9 << 20);
    @memset(big, 0x3c);
    try src.out.append(a, .{
        .name = try a.dupe(u8, "big"),
        .kind = .u8,
        .shape = .{ big.len, 1, 1, 1 },
        .rank = 1,
        .bytes = big,
    });
    try c.put(&src, "L0");
    const path = try std.fmt.allocPrint(a, "{s}/L0.bin", .{c.root});
    defer a.free(path);
    const f = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write });
    defer f.close(io);
    const full_len = try f.length(io);
    try f.setLength(io, full_len - 1);
    const scratch = try a.alignedAlloc(u8, .@"16", big.len);
    defer a.free(scratch);
    try std.testing.expectError(error.Truncated, readPayload(f, null, io, scratch, full_len - big.len, 4));
    if (reopenDirect(f)) |d| {
        var payload = d;
        defer payload.close();
        try std.testing.expectError(error.Truncated, readPayload(f, d, io, scratch, full_len - big.len, 4));
    }
    var back: named.Builder = .{ .gpa = a, .io = io, .pack = &p, .readers = 4 };
    defer back.deinit();
    try std.testing.expect(!try c.get(&back, "L0", src.out.items));
    try std.testing.expectEqual(@as(usize, 0), back.out.items.len);
}

test "direct prepared slices preserve both guards and use the original inode after replacement" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const len = min_parallel_bytes + 37;
    const a = std.testing.allocator;
    const src = try a.alloc(u8, len);
    defer a.free(src);
    for (src, 0..) |*b, i| b.* = @truncate((i *% 17) ^ (i >> 12));
    try tmp.dir.writeFile(io, .{ .sub_path = "old", .data = src });
    const file = try tmp.dir.openFile(io, "old", .{});
    defer file.close(io);
    try tmp.dir.rename("old", tmp.dir, "saved", io);
    try tmp.dir.writeFile(io, .{ .sub_path = "old", .data = "replacement" });
    var d = reopenDirect(file) orelse return error.SkipZigTest;
    defer d.close();
    const buf = try a.alignedAlloc(u8, .fromByteUnits(page_bytes), len + page_bytes + 2);
    defer a.free(buf);
    for ([_]usize{ page_bytes, 1 }) |start| {
        @memset(buf, 0xad);
        const out = buf[start..][0..len];
        try readPayload(file, d, io, out, 0, 4);
        try std.testing.expectEqualSlices(u8, src, out);
        try std.testing.expectEqual(@as(u8, 0xad), buf[start - 1]);
        try std.testing.expectEqual(@as(u8, 0xad), buf[start + len]);
    }
}
