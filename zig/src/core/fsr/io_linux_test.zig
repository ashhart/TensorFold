//! O_DIRECT rules on a scripted kernel (every host), then the real one on Linux, and reads in flight on threads.
const std = @import("std");
const builtin = @import("builtin");
const file = @import("file.zig");
const linux_io = @import("io_linux.zig");
const io = @import("io_macos.zig");
const reader = @import("reader.zig");
const needDirect = @import("direct_test_support.zig").needDirect;
const block = file.direct_block;
const real = builtin.os.tag == .linux;

fn byteAt(at: u64) u8 {
    return @truncate((at *% 0x9E3779B97F4A7C15) >> 56);
}

/// A kernel in memory: a file of `size` patterned bytes, O_DIRECT's rules, and the faults a test asks for.
const Kernel = struct {
    pub const fd_t = c_int;
    pub const O = packed struct(u32) {
        ACCMODE: enum(u2) { RDONLY, WRONLY, RDWR } = .RDONLY,
        _: u12 = 0,
        DIRECT: bool = false,
        CLOEXEC: bool = false,
        __: u16 = 0,
    };
    pub const F = struct {
        pub const GETFL = 3;
        pub const SETFL = 4;
    };
    pub const SEEK = struct {
        pub const END = 2;
    };
    const direct_bit = 1 << 14;
    const owner = 7;
    const second = 8; // what opening /proc/self/fd/7 gives, never direct
    var size: u64 = 0;
    var flags: c_int = 0;
    var calls: usize = 0;
    var refuse_flag: bool = false;
    var ignore_flag: bool = false;
    var owner_position: i64 = 0;
    var refuse_read: bool = false;
    var refuse_open: ?std.posix.E = null;
    var opened: usize = 0;
    var closed: usize = 0;
    var dropped: bool = false; // O_DIRECT was switched off on the owner's descriptor
    var zeros_from: usize = std.math.maxInt(usize); // direct requests of at least this many bytes return zeros
    var interrupts: usize = 0;
    var shorts: []const usize = &.{}; // the most bytes each next read returns
    var direct_reads: usize = 0;
    var misaligned: bool = false;

    fn reset(bytes: u64, start: c_int) void {
        size = bytes;
        flags = start;
        calls = 0;
        refuse_flag = false;
        ignore_flag = false;
        owner_position = 0;
        refuse_read = false;
        refuse_open = null;
        opened = 0;
        closed = 0;
        dropped = false;
        zeros_from = std.math.maxInt(usize);
        interrupts = 0;
        shorts = &.{};
        direct_reads = 0;
        misaligned = false;
    }
    fn fail(e: std.posix.E) isize {
        std.c._errno().* = @backingInt(e);
        return -1;
    }
    pub fn open(path: [*:0]const u8, how: O) fd_t {
        if (refuse_open) |e| return @intCast(fail(e));
        opened += 1;
        if (std.mem.eql(u8, std.mem.span(path), "/proc/self/fd/7")) {
            std.debug.assert(!how.DIRECT);
            return second;
        }
        flags = if (how.DIRECT) direct_bit else 0;
        return owner;
    }
    pub fn close(fd: fd_t) c_int {
        std.debug.assert(fd == second);
        closed += 1;
        return 0;
    }
    pub fn fcntl(fd: fd_t, command: c_int, value: anytype) c_int {
        std.debug.assert(fd == owner);
        if (command == F.GETFL) return flags;
        const next: c_int = value;
        if (ignore_flag) return 0;
        if (refuse_flag and next & direct_bit != 0) return @intCast(fail(.INVAL));
        if (flags & direct_bit != 0 and next & direct_bit == 0) dropped = true;
        flags = next;
        return 0;
    }
    pub fn lseek(fd: fd_t, _: i64, whence: c_int) i64 {
        std.debug.assert(whence == SEEK.END);
        if (fd == owner) owner_position = @intCast(size);
        return @intCast(size);
    }
    pub fn pread(fd: fd_t, out: [*]u8, len: usize, offset: i64) isize {
        calls += 1;
        const direct = fd == owner and flags & direct_bit != 0;
        if (interrupts > 0) {
            interrupts -= 1;
            return fail(.INTR);
        }
        const at: u64 = @intCast(offset);
        if (direct) {
            direct_reads += 1;
            if (at % block != 0 or len % block != 0 or @intFromPtr(out) % block != 0) misaligned = true;
            if (refuse_read or misaligned) return fail(.INVAL);
        }
        var n: usize = @intCast(@min(len, size -| at));
        if (shorts.len > 0) {
            n = @min(n, shorts[0]);
            shorts = shorts[1..];
        }
        for (out[0..n], at..) |*b, i| b.* = if (direct and len >= zeros_from) 0 else byteAt(i);
        return @intCast(n);
    }
};

test "FSR direct open passes O_DIRECT to the open itself and names a file system without it" {
    Kernel.reset(1 << 20, 0);
    try std.testing.expectEqual(@as(c_int, Kernel.owner), try file.openDirect(Kernel, "weights"));
    try std.testing.expectEqual(@as(c_int, Kernel.direct_bit), Kernel.flags);
    Kernel.refuse_open = .INVAL;
    try std.testing.expectError(error.CacheBypassFailed, file.openDirect(Kernel, "weights"));
    Kernel.refuse_open = .NOENT;
    try std.testing.expectError(error.OpenFailed, file.openDirect(Kernel, "weights"));
}

fn expectRefusal(want: anyerror, start: c_int) !void {
    try std.testing.expectError(want, file.requireDirect(Kernel, Kernel.owner));
    try std.testing.expectEqual(start, Kernel.flags); // the owner's flags are back
    try std.testing.expectEqual(Kernel.opened, Kernel.closed);
}

test "FSR direct bypass keeps O_DIRECT only where direct reads work and return the file's bytes" {
    const other = 1 << 10; // a flag of the owner's, kept
    for ([_]u64{ 0, 1, 4096, 4097, 1 << 18, 1 << 20, (1 << 20) + 77 }) |bytes| {
        for ([_]c_int{ other, other | Kernel.direct_bit }) |start| { // also where a reader is on it already
            Kernel.reset(bytes, start);
            try file.requireDirect(Kernel, Kernel.owner);
            try std.testing.expectEqual(@as(c_int, other | Kernel.direct_bit), Kernel.flags);
            try std.testing.expect(!Kernel.dropped and !Kernel.misaligned);
            try std.testing.expectEqual(Kernel.calls, 2 * Kernel.direct_reads);
            try std.testing.expectEqual(@as(usize, if (bytes == 0) 0 else 3), Kernel.direct_reads);
            try std.testing.expect(Kernel.opened == 1 and Kernel.closed == 1);
        }
    }
    Kernel.reset(1 << 20, other);
    Kernel.refuse_flag = true; // the file system has no direct reads
    try expectRefusal(error.CacheBypassFailed, other);
    try std.testing.expectEqual(@as(usize, 0), Kernel.calls);
    Kernel.refuse_flag = false;
    Kernel.refuse_read = true; // it takes the flag and refuses the read
    try expectRefusal(error.CacheBypassFailed, other);
    try std.testing.expectEqual(@as(usize, 1), Kernel.calls);
    Kernel.reset(1 << 20, other);
    Kernel.refuse_open = .ACCES; // nothing to compare with
    try expectRefusal(error.OpenFailed, other);
}

test "FSR direct bypass refuses wrong bytes at any request size up to the largest one reads use" {
    for ([_]c_int{ 0, Kernel.direct_bit }) |start| for ([_]u64{ 100, 1 << 20, (1 << 20) + 77 }) |bytes| {
        for ([_]usize{ 1, 4096, 8192, 12288, 65536, file.direct_chunk }) |from| {
            Kernel.reset(bytes, start);
            Kernel.zeros_from = from;
            try expectRefusal(error.DirectReadMismatch, start);
        }
    };
    Kernel.reset(1 << 20, 0);
    Kernel.shorts = &.{ 4096, 65536 + 512, 100_000 }; // short direct reads that go on are not a mismatch
    try file.requireDirect(Kernel, Kernel.owner);
    Kernel.reset(1 << 20, 0);
    Kernel.shorts = &@as([6]usize, @splat(0));
    try expectRefusal(error.DirectReadMismatch, 0);
    Kernel.reset(1 << 20, 0);
    Kernel.shorts = &@as([12]usize, @splat(512)); // reads that never get past byte 512, direct and ordinary alike
    try expectRefusal(error.DirectReadMismatch, 0);
}

test "FSR direct refusal leaves the owner's offset unchanged" {
    for ([_]c_int{ 0, Kernel.direct_bit }) |start| {
        Kernel.reset(8 * block, start);
        Kernel.owner_position = 37;
        Kernel.zeros_from = 1;
        try expectRefusal(error.DirectReadMismatch, start);
        try std.testing.expectEqual(@as(i64, 37), Kernel.owner_position);
    }
}

test "FSR direct bypass rejects a successful SETFL that left O_DIRECT off" {
    Kernel.reset(8 * block, 0);
    Kernel.ignore_flag = true;
    try expectRefusal(error.CacheBypassFailed, 0);
    try std.testing.expectEqual(@as(usize, 0), Kernel.calls);
}

fn expectRead(out: []u8, offset: u64, want: usize) !void {
    @memset(out, 0xa5);
    try std.testing.expectEqual(want, try file.readDirect(Kernel, Kernel.owner, out, offset));
    for (out[0..want], offset..) |b, at| try std.testing.expectEqual(byteAt(at), b);
    try std.testing.expect(std.mem.allEqual(u8, out[want..], 0xa5) and !Kernel.misaligned);
}

test "FSR direct read aligns offset, length and memory, and bounds each read by its buffer" {
    var memory: [file.direct_chunk + 3 * block]u8 = undefined;
    Kernel.reset(1 << 20, Kernel.direct_bit);
    for ([_]usize{ 0, 1, 511, 4095 }) |shift| for ([_]u64{ 0, 1, 512, 4095, 4096, 12345 }) |offset| {
        for ([_]usize{ 1, 2, 4095, 4096, 4097, 100_000 }) |len| try expectRead(memory[shift..][0..len], offset, len);
        const lead: usize = @intCast(offset % block);
        try expectRead(memory[shift..][0 .. file.direct_chunk + 1], offset, file.direct_chunk - lead);
    };
}

test "FSR direct read ends at the file's last byte and reports the end as zero bytes" {
    var out: [2 * block]u8 = undefined;
    for ([_]u64{ 100, 4096, 10_000 }) |bytes| {
        Kernel.reset(bytes, Kernel.direct_bit);
        try expectRead(&out, bytes - 1, 1);
        try expectRead(&out, bytes - 99, 99);
        try expectRead(&out, bytes, 0);
        try expectRead(&out, bytes + 1, 0);
        try expectRead(&out, bytes + 5 * block, 0);
    }
}

test "FSR direct read repeats interrupted reads, continues short ones aligned, and names a refusal" {
    var out: [block]u8 = undefined;
    Kernel.reset(1 << 20, Kernel.direct_bit);
    Kernel.interrupts = 3;
    try expectRead(&out, 5000, block);
    try std.testing.expectEqual(@as(usize, 4), Kernel.calls);
    Kernel.reset(1 << 20, Kernel.direct_bit);
    Kernel.shorts = &.{ 512, 1024 }; // the first stops before byte 904 of the block, the second 120 past it
    try expectRead(&out, 5000, 120);
    try std.testing.expectEqual(@as(usize, 2), Kernel.calls);
    Kernel.reset(5000, Kernel.direct_bit);
    Kernel.shorts = &.{ 512, 512 }; // the same place twice counts as the end, which callers refuse as short
    try expectRead(&out, 4999, 0);
    Kernel.refuse_read = true;
    try std.testing.expectError(error.CacheBypassFailed, file.readDirect(Kernel, Kernel.owner, &out, 0));
}

/// Files whose reads wait for each other, so a group that kept fewer than `together` in flight would time out.
const Meeting = struct {
    fd: c_int = 0,
    started: *std.atomic.Value(usize),
    together: usize,
    fails: []const u64 = &.{},

    pub fn readAt(m: @This(), _: usize, out: []u8, offset: u64) !usize {
        _ = m.started.fetchAdd(1, .acq_rel);
        for (0..10_000) |_| {
            if (m.started.load(.acquire) >= m.together) break;
            std.testing.io.sleep(.fromMilliseconds(1), .awake) catch {};
        } else return error.NotInFlightTogether;
        for (m.fails) |at| if (at == offset) return if (at < 8) error.LowerFailed else error.HigherFailed;
        for (out, offset..) |*b, at| b.* = byteAt(at);
        return out.len;
    }
};

fn spread(comptime n: usize, memory: *[n][4]u8) [n]reader.Request {
    var out: [n]reader.Request = undefined;
    for (&out, memory, 0..) |*request, *dst, i|
        request.* = .{ .span = .{ .file = 0, .offset = i * 4, .length = 4 }, .destination = dst };
    return out;
}

test "FSR threaded IO keeps its width in flight, joins every read and returns the lowest failing request's error" {
    if (builtin.single_threaded) return error.SkipZigTest;
    var memory: [reader.batch_width][4]u8 = undefined;
    const work = spread(memory.len, &memory);
    inline for (.{ reader.width, 32 }) |width| {
        var started: std.atomic.Value(usize) = .init(0);
        const files = [_]Meeting{.{ .started = &started, .together = width }};
        var stats: reader.Stats = .{};
        try linux_io.group(width, @as([]const Meeting, &files), &work, &stats);
        try std.testing.expectEqual(work.len, started.load(.monotonic));
        try std.testing.expectEqual(@as(u64, work.len), stats.calls);
        try std.testing.expectEqual(@as(u64, work.len * 4), stats.bytes);
        for (memory, 0..) |bytes, i| for (bytes, i * 4..) |b, at| try std.testing.expectEqual(byteAt(at), b);
    }
    for (0..50) |_| {
        var started: std.atomic.Value(usize) = .init(0);
        const files = [_]Meeting{.{ .started = &started, .together = reader.width, .fails = &.{ 4, 12, 28 } }};
        var stats: reader.Stats = .{};
        try std.testing.expectError(error.LowerFailed, linux_io.group(reader.width, @as([]const Meeting, &files), &work, &stats));
    }
    var started: std.atomic.Value(usize) = .init(0);
    const files = [_]Meeting{.{ .started = &started, .together = 1, .fails = &.{4} }};
    var alone: reader.Stats = .{};
    try std.testing.expectError(error.LowerFailed, linux_io.group(1, @as([]const Meeting, &files), &work, &alone));
    try std.testing.expectEqual(@as(usize, 2), started.load(.monotonic)); // nothing starts after a failure
    started.store(0, .monotonic);
    var bad = work;
    bad[8].span.file = 1;
    var stats: reader.Stats = .{};
    try std.testing.expectError(error.NoFile, linux_io.group(reader.width, @as([]const Meeting, &files), &bad, &stats));
    try std.testing.expectEqual(@as(usize, 0), started.load(.monotonic));
}

const Fixture = struct {
    tmp: std.testing.TmpDir,
    data: []u8,
    path: [:0]u8,

    fn init(bytes: usize, mask: u8) !Fixture {
        const a = std.testing.allocator;
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const data = try a.alloc(u8, bytes);
        errdefer a.free(data);
        for (data, 0..) |*b, at| b.* = byteAt(at) ^ mask;
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "weights", .data = data });
        const path = try tmp.dir.realPathFileAlloc(std.testing.io, "weights", a);
        defer a.free(path);
        return .{ .tmp = tmp, .data = data, .path = try a.dupeSentinel(u8, path, 0) };
    }
    fn deinit(f: *Fixture) void {
        std.testing.allocator.free(f.path);
        std.testing.allocator.free(f.data);
        f.tmp.cleanup();
    }
};

fn isDirect(fd: std.c.fd_t) bool {
    const bit: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .DIRECT = true })));
    return std.c.fcntl(fd, std.c.F.GETFL) & bit != 0;
}

test "FSR Linux direct reads equal the file at every alignment, across the buffer and at its unaligned end" {
    if (comptime !real) return error.SkipZigTest;
    var fixture = try Fixture.init(3 * file.direct_chunk + 1234, 0);
    defer fixture.deinit();
    try needDirect(fixture.path);
    const f = try file.File.open(fixture.path);
    defer f.close();
    try std.testing.expect(isDirect(f.fd));
    const size = fixture.data.len;
    try std.testing.expectEqual(@as(u64, size), f.size);
    const memory = try std.testing.allocator.alloc(u8, size + 64);
    defer std.testing.allocator.free(memory);
    for ([_]usize{ 0, 1, 511, 4096, 5001, file.direct_chunk - 1, size - 4097, size - 1 }) |offset| {
        for ([_]usize{ 1, 4096, 4097, file.direct_chunk + 3, size }) |length| for ([_]usize{ 0, 7 }) |shift| {
            const n = @min(length, size - offset);
            const out = memory[shift..][0..n];
            @memset(out, 0xa5);
            try reader.read(f, .{ .file = 0, .offset = offset, .length = n }, out);
            try std.testing.expectEqualSlices(u8, fixture.data[offset..][0..n], out);
        };
    }
    try std.testing.expectEqual(@as(usize, 0), try f.readAt(0, memory[0..10], size));
    try std.testing.expectError(error.InvalidTensorSpan, reader.read(f, .{ .file = 0, .offset = size - 1, .length = 2 }, memory[0..2]));
}

test "FSR Linux refuses a file system without direct reads by name and leaves the owner's descriptor alone" {
    if (comptime !real) return error.SkipZigTest;
    try std.testing.expectError(error.CacheBypassFailed, file.File.open("/proc/version"));
    const fd = std.c.open("/proc/version", .{ .ACCMODE = .RDONLY });
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    try std.testing.expectError(error.CacheBypassFailed, file.File.borrow(fd));
    try std.testing.expect(!isDirect(fd));
    var byte: [1]u8 = undefined;
    try std.testing.expectEqual(@as(isize, 1), std.c.pread(fd, &byte, 1, 1));
}

/// Pages of `path` the OS file cache holds.
fn cachedPages(fd: std.c.fd_t, size: usize) !usize {
    const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
    defer std.posix.munmap(map);
    const vec = try std.testing.allocator.alloc(u8, size / std.heap.pageSize() + 1);
    defer std.testing.allocator.free(vec);
    @memset(vec, 0);
    if (std.os.linux.errno(std.os.linux.mincore(map.ptr, size, vec.ptr)) != .SUCCESS) return error.MincoreFailed;
    var n: usize = 0;
    for (vec) |page| n += page & 1;
    return n;
}

fn expectShards(work: []const reader.Request, shards: [2][]const u8) !void {
    for (work) |request| {
        const span = request.span;
        const at: usize = @intCast(span.offset);
        try std.testing.expectEqualSlices(u8, shards[span.file][at..][0..span.length], request.destination);
    }
}

test "FSR Linux batched reads fill unaligned requests from two files and leave the file cache empty" {
    if (comptime !real) return error.SkipZigTest;
    const size = (4 << 20) + 321;
    var first = try Fixture.init(size, 0);
    defer first.deinit();
    var second = try Fixture.init(size, 0xff);
    defer second.deinit();
    try needDirect(first.path);
    try needDirect(second.path);
    const shards = [2][]const u8{ first.data, second.data };
    const a = try file.File.open(first.path);
    defer a.close();
    const b = try file.File.open(second.path);
    defer b.close();
    const cached_a = try file.File.openCached(first.path);
    defer cached_a.close();
    const cached_b = try file.File.openCached(second.path);
    defer cached_b.close();
    const plain = [_]file.File{ cached_a, cached_b };
    for (plain) |f| {
        try std.testing.expect(!isDirect(f.fd));
        try std.testing.expectEqual(@as(c_int, 0), std.c.fsync(f.fd));
        _ = std.os.linux.fadvise(f.fd, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
        if (try cachedPages(f.fd, size) != 0) return error.SkipZigTest; // memory-backed: the cache is the storage
    }
    const memory = try std.testing.allocator.alloc(u8, size);
    defer std.testing.allocator.free(memory);
    var work: [reader.batch_width]reader.Request = undefined;
    const step = size / work.len;
    for (&work, 0..) |*request, i| {
        const n = if (i + 1 == work.len) size - i * step else step;
        request.* = .{ .span = .{ .file = i % 2, .offset = i * step, .length = n }, .destination = memory[i * step ..][0..n] };
    }
    inline for (.{ reader.width, 32 }) |width| {
        @memset(memory, 0xa5);
        var stats: reader.Stats = .{};
        try io.readManyWide(width, @as([]const file.File, &.{ a, b }), &work, &stats);
        try std.testing.expectEqual(@as(u64, size), stats.bytes);
        try expectShards(&work, shards);
        for (plain) |f| try std.testing.expectEqual(@as(usize, 0), try cachedPages(f.fd, size));
    }
    @memset(memory, 0xa5);
    var stats: reader.Stats = .{};
    try io.readMany(@as([]const file.File, &plain), &work, &stats);
    try expectShards(&work, shards);
    for (plain) |f| try std.testing.expect(try cachedPages(f.fd, size) > 0);
}
