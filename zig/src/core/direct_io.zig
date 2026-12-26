//! Positional reads that skip the page cache: O_DIRECT on Linux/Windows, F_NOCACHE on macOS.

const std = @import("std");
const platform = @import("sys");
const builtin = @import("builtin");
const file_cache = @import("checkpoint_file_cache.zig");

/// Direct-read alignment: block size on Linux/Windows, VM page size on macOS (F_NOCACHE needs it).
pub const alignment = if (builtin.os.tag == .macos) 16384 else 4096;

/// Maximum staging bytes per direct loader reader.
pub const chunk = 8 << 20;

/// Only TF_LOAD_DIRECT=0 disables direct loader reads.
pub fn enabled() bool {
    return platform.environment.loadDirect();
}

pub const Buffer = []align(alignment) u8;

/// Bytes a read of `len` bytes at `offset` occupies once widened to aligned ends.
pub fn span(offset: u64, len: usize) usize {
    const lo = std.mem.alignBackward(u64, offset, alignment);
    return @intCast(std.mem.alignForward(u64, offset + len, alignment) - lo);
}

/// The largest read whose span always fits a buffer of `bytes` (whatever its offset).
pub fn fits(bytes: usize) usize {
    return bytes - 2 * alignment;
}

pub const File = struct {
    fd: platform.c.fd_t,
    direct: bool,
    /// macOS F_NOCACHE: aligned reads bypass the file cache; a failed fcntl leaves this false.
    nocache: bool,

    /// `path` read-only, O_DIRECT where allowed; macOS hints F_NOCACHE only for TF_LOAD_DIRECT=1, read before opening.
    pub fn open(path: [:0]const u8) !File {
        return openWith(path, builtin.os.tag == .macos and try platform.environment.loadDirectMetal());
    }

    /// As `open`, with the macOS cache hint chosen by the caller (`hint` false: no fcntl, main's plain descriptor).
    pub fn openWith(path: [:0]const u8, hint: bool) !File {
        if (builtin.os.tag == .linux or builtin.os.tag == .windows) {
            const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true });
            if (fd >= 0) return .{ .fd = fd, .direct = true, .nocache = false };
        }
        const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.FileNotFound;
        return .{ .fd = fd, .direct = false, .nocache = hint and file_cache.bypass(fd) };
    }

    /// Plain page-cache open (no O_DIRECT, no F_NOCACHE): fallback when direct I/O is off or unsupported.
    pub fn openBuffered(path: [:0]const u8) !File {
        const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.FileNotFound;
        return .{ .fd = fd, .direct = false, .nocache = false };
    }

    pub fn close(f: *File) void {
        _ = platform.c.close(f.fd);
        f.* = undefined;
    }

    /// `len` bytes at `offset`, read as their aligned span into `buf`; the result is the requested bytes within it.
    pub fn read(f: File, buf: Buffer, offset: u64, len: usize) ![]u8 {
        var ignored: u8 = 0;
        return readAt(f, buf, offset, len, &ignored, sysPread, null);
    }

    /// Like `read`, setting `fell_back.* = true` if Linux cleared O_DIRECT on `f.fd` after EINVAL.
    pub fn readChecked(f: File, buf: Buffer, offset: u64, len: usize, fell_back: *bool) ![]u8 {
        var ignored: u8 = 0;
        return readAt(f, buf, offset, len, &ignored, sysPread, fell_back);
    }

    /// Like `readChecked`, calling `pread` instead of the OS pread for host fallback and short-read tests.
    pub fn readVia(f: File, buf: Buffer, offset: u64, len: usize, ctx: *anyopaque, pread: PreadFn, fell_back: ?*bool) ![]u8 {
        return readAt(f, buf, offset, len, ctx, pread, fell_back);
    }
};

pub const PreadFn = *const fn (*anyopaque, platform.c.fd_t, [*]u8, usize, u64) isize;

fn sysPread(_: *anyopaque, fd: platform.c.fd_t, buf: [*]u8, len: usize, offset: u64) isize {
    return platform.c.pread(fd, buf, len, @intCast(offset));
}

fn readAt(f: File, buf: Buffer, offset: u64, len: usize, ctx: *anyopaque, pread: PreadFn, fell_back: ?*bool) ![]u8 {
    const lo = std.mem.alignBackward(u64, offset, alignment);
    const want: usize = @intCast(offset + len - lo);
    const whole = span(offset, len);
    if (whole > buf.len) return error.BufferTooSmall;
    // F_NOCACHE takes any offset: a short read there goes on from where it stopped, and only a zero read is the end
    var aligned = f.direct;
    var got: usize = 0;
    while (got < want) {
        // A short O_DIRECT read is retried from the last aligned boundary so the next pread stays aligned.
        const at: usize = if (aligned) std.mem.alignBackward(usize, got, alignment) else got;
        const ask = whole - at;
        const n = pread(ctx, f.fd, buf.ptr + at, ask, lo + @as(u64, @intCast(at)));
        if (n < 0) {
            const e = platform.c.errno(n);
            if (e == .INTR) continue;
            // a file system that took the O_DIRECT open can still refuse its reads: the file goes through the cache
            if (builtin.os.tag == .linux and e == .INVAL and aligned) {
                try buffered(f.fd);
                if (fell_back) |fb| fb.* = true;
                aligned = false;
                continue;
            }
            std.log.err("read of {d} bytes at {d} failed: {t}", .{ ask, lo + at, e });
            return error.ReadFailed;
        }
        if (n == 0) return error.EndOfFile;
        if (n > @as(isize, @intCast(ask))) return error.ReadFailed;
        const next = at + @as(usize, @intCast(n));
        // only an aligned retry can make no progress: it read the same tail again, so the file ends inside the span
        if (next <= got) return error.EndOfFile;
        got = next;
    }
    return buf[@intCast(offset - lo)..][0..len];
}

/// Clears O_DIRECT on `fd` for this read and every later one; Linux only (macOS's std.c.O has no DIRECT field).
fn buffered(fd: std.c.fd_t) !void {
    const direct_flag: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .DIRECT = true })));
    const flags = std.c.fcntl(fd, std.c.F.GETFL);
    if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags & ~direct_flag) < 0) return error.ReadFailed;
}

test "span and fits" {
    try std.testing.expectEqual(@as(usize, alignment), span(0, 1));
    try std.testing.expect(span(alignment - 1, 2) <= 2 * alignment);
    try std.testing.expectEqual(@as(usize, alignment), span(alignment, alignment));
    try std.testing.expectEqual(@as(usize, 3 * alignment), span(100, 2 * alignment));
    try std.testing.expect(span(alignment - 1, fits(1 << 20)) <= 1 << 20);
}

test "direct reads return the same bytes as buffered reads" {
    if (builtin.os.tag != .linux and builtin.os.tag != .windows) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var f = try File.open("/proc/self/exe");
    defer f.close();
    // The reference uses the page cache, so its unaligned reads do not inherit O_DIRECT.
    var plain: File = .{ .fd = platform.c.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }), .direct = false, .nocache = false };
    try std.testing.expect(plain.fd >= 0);
    defer plain.close();
    const buf = try gpa.alignedAlloc(u8, .fromByteUnits(alignment), 1 << 20);
    defer gpa.free(buf);
    const want = try gpa.alloc(u8, 1 << 19);
    defer gpa.free(want);
    for ([_][2]usize{ .{ 0, 1 }, .{ 1, 4095 }, .{ 4095, 2 }, .{ 12345, 100000 }, .{ 8192, 1 << 19 } }) |c| {
        const n = platform.c.pread(plain.fd, want.ptr, c[1], @intCast(c[0]));
        try std.testing.expectEqual(@as(isize, @intCast(c[1])), n);
        try std.testing.expectEqualSlices(u8, want[0..c[1]], try f.read(buf, c[0], c[1]));
    }
    try std.testing.expectError(error.BufferTooSmall, f.read(buf, 1, 1 << 20));
}

test "F_NOCACHE reads return the same bytes as cached reads" {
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
    var f = try File.openWith(z, true); // the enabled policy asked for, not inherited from the process
    defer f.close();
    try std.testing.expect(f.nocache);
    const buf = try a.alignedAlloc(u8, .fromByteUnits(alignment), data.len + 2 * alignment);
    defer a.free(buf);
    const want = try a.alloc(u8, data.len);
    defer a.free(want);
    const plain = platform.c.open(z, .{ .ACCMODE = .RDONLY });
    try std.testing.expect(plain >= 0);
    defer _ = platform.c.close(plain);
    try std.testing.expectEqual(@as(isize, @intCast(data.len)), platform.c.pread(plain, want.ptr, want.len, 0));
    try std.testing.expectEqualSlices(u8, want, try f.read(buf, 0, data.len));
}

/// Refuses its first read with EINVAL, as a file system that accepts an O_DIRECT open but not the read does.
const Refuse = struct {
    refused: bool = false,

    fn pread(ctx: *anyopaque, fd: std.c.fd_t, buf: [*]u8, len: usize, offset: u64) isize {
        const r: *Refuse = @ptrCast(@alignCast(ctx));
        if (!r.refused) {
            r.refused = true;
            std.c._errno().* = @backingInt(std.c.E.INVAL);
            return -1;
        }
        return std.c.pread(fd, buf, len, @intCast(offset));
    }
};

test "a direct read the file system refuses is read again through the page cache" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var f = try File.open("/proc/self/exe");
    defer f.close();
    if (!f.direct) return error.SkipZigTest;
    var plain: File = .{ .fd = std.c.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }), .direct = false, .nocache = false };
    try std.testing.expect(plain.fd >= 0);
    defer plain.close();
    const buf = try gpa.alignedAlloc(u8, .fromByteUnits(alignment), 1 << 20);
    defer gpa.free(buf);
    const want = try gpa.alloc(u8, 100000);
    defer gpa.free(want);
    try std.testing.expectEqual(@as(isize, @intCast(want.len)), std.c.pread(plain.fd, want.ptr, want.len, 12345));
    var refuse: Refuse = .{};
    var fell_back = false;
    try std.testing.expectEqualSlices(u8, want, try readAt(f, buf, 12345, want.len, &refuse, Refuse.pread, &fell_back));
    try std.testing.expect(refuse.refused and fell_back);
    const direct_flag: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .DIRECT = true })));
    try std.testing.expectEqual(@as(c_int, 0), std.c.fcntl(f.fd, std.c.F.GETFL) & direct_flag);
    // later reads through the descriptor, now buffered, still return the file's bytes
    try std.testing.expectEqualSlices(u8, want[1..][0..4095], try f.read(buf, 12346, 4095));
}

const Script = struct {
    plan: []const usize,
    offs: [8]u64 = undefined,
    i: usize = 0,
    calls: usize = 0,
    bad: bool = false,
    /// The call (from 0) that fails with EINTR instead of reading, if any.
    intr: ?usize = null,

    fn pread(ctx: *anyopaque, _: platform.c.fd_t, buf: [*]u8, len: usize, offset: u64) isize {
        const s: *Script = @ptrCast(@alignCast(ctx));
        if (s.calls < s.offs.len) s.offs[s.calls] = offset;
        s.calls += 1;
        if (s.intr == s.calls - 1) {
            std.c._errno().* = @backingInt(std.c.E.INTR);
            return -1;
        }
        if (offset % alignment != 0 or len % alignment != 0 or @intFromPtr(buf) % alignment != 0) s.bad = true;
        const step = if (s.i < s.plan.len) s.plan[s.i] else len;
        if (s.i < s.plan.len) s.i += 1;
        const n = @min(step, len);
        var k: usize = 0;
        while (k < n) : (k += 1) buf[k] = @intCast((offset + k) % 251);
        return @intCast(n);
    }
};

fn direct(script: *Script, out: []u8, offset: u64) !void {
    var storage: [4 * alignment]u8 align(alignment) = undefined;
    const f: File = .{ .fd = -1, .direct = true, .nocache = false };
    const got = try readAt(f, &storage, offset, out.len, script, Script.pread, null);
    @memcpy(out, got);
}

test "a short direct read is retried from the aligned boundary" {
    var script: Script = .{ .plan = &.{ 100, 2 * alignment } };
    var got: [alignment]u8 = undefined;
    try direct(&script, &got, 0);
    try std.testing.expect(!script.bad);
    try std.testing.expectEqual(@as(usize, 2), script.calls);
    try std.testing.expectEqual(@as(u64, 0), script.offs[0]);
    try std.testing.expectEqual(@as(u64, 0), script.offs[1]);
    for (got, 0..) |b, i| try std.testing.expectEqual(@as(u8, @intCast(i % 251)), b);
    var boundary: Script = .{ .plan = &.{ alignment, alignment } };
    var wide: [2 * alignment]u8 = undefined;
    try direct(&boundary, &wide, 0);
    try std.testing.expect(!boundary.bad);
    try std.testing.expectEqual(@as(u64, 0), boundary.offs[0]);
    try std.testing.expectEqual(@as(u64, alignment), boundary.offs[1]);
    try std.testing.expectEqual(@as(u8, @intCast(alignment % 251)), wide[alignment]);
}

test "a direct read past the end of the file is a short file, not a failed read" {
    // Linux O_DIRECT on a 100-byte file: the aligned retry returns the same 100 bytes (seen on ext4)
    var tail: Script = .{ .plan = &.{ 100, 100 } };
    var got: [101]u8 = undefined;
    try std.testing.expectError(error.EndOfFile, direct(&tail, &got, 0));
    try std.testing.expect(!tail.bad);
    try std.testing.expectEqual(@as(usize, 2), tail.calls);
}

fn uncached(script: *Script, out: []u8, offset: u64, hinted: bool) !void {
    var storage: [4 * alignment]u8 align(alignment) = undefined;
    const f: File = .{ .fd = -1, .direct = false, .nocache = hinted };
    const got = try readAt(f, &storage, offset, out.len, script, Script.pread, null);
    @memcpy(out, got);
}

test "an F_NOCACHE read cut short twice goes on from where each stopped and completes" {
    for ([_]bool{ true, false }) |hinted| { // a failed hint reads the same way as a plain descriptor
        var script: Script = .{ .plan = &.{ 100, 100 } };
        var got: [alignment]u8 = undefined;
        try uncached(&script, &got, 0, hinted);
        try std.testing.expectEqual(@as(usize, 3), script.calls);
        try std.testing.expectEqualSlices(u64, &.{ 0, 100, 200 }, script.offs[0..3]);
        for (got, 0..) |b, i| try std.testing.expectEqual(@as(u8, @intCast(i % 251)), b);
        // a short read past an aligned boundary, then a tail and an unaligned start
        var past: Script = .{ .plan = &.{ alignment + 5, 3 } };
        var wide: [2 * alignment + 7]u8 = undefined;
        try uncached(&past, &wide, 9, hinted);
        try std.testing.expectEqualSlices(u64, &.{ 0, alignment + 5, alignment + 8 }, past.offs[0..3]);
        for (wide, 9..) |b, i| try std.testing.expectEqual(@as(u8, @intCast(i % 251)), b);
    }
}

test "an F_NOCACHE read ends only at a zero read, and an interrupted one is read again" {
    var truncated: Script = .{ .plan = &.{ 100, 0 } };
    var got: [alignment]u8 = undefined;
    try std.testing.expectError(error.EndOfFile, uncached(&truncated, &got, 0, true));
    try std.testing.expectEqual(@as(usize, 2), truncated.calls);
    var interrupted: Script = .{ .plan = &.{ 100, 0 }, .intr = 1 };
    try std.testing.expectError(error.EndOfFile, uncached(&interrupted, &got, 0, true));
    try std.testing.expectEqualSlices(u64, &.{ 0, 100, 100 }, interrupted.offs[0..3]);
    var resumed: Script = .{ .plan = &.{100}, .intr = 0 };
    try uncached(&resumed, &got, 0, true);
    try std.testing.expectEqualSlices(u64, &.{ 0, 0, 100 }, resumed.offs[0..3]);
    for (got, 0..) |b, i| try std.testing.expectEqual(@as(u8, @intCast(i % 251)), b);
}

test "macOS opens without F_NOCACHE unless the caller asks for it, and closes either descriptor once" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    for ([_]bool{ false, true }) |hint| {
        var f = try File.openWith("/bin/sh", hint);
        try std.testing.expectEqual(hint, f.nocache);
        const fd = f.fd;
        f.close();
        try std.testing.expect(platform.c.fcntl(fd, std.c.F.GETFD) < 0);
    }
}
