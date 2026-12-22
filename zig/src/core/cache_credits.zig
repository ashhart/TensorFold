const std = @import("std");
const Io = std.Io;
const File = Io.File;
const max_units = 64;
const mib = 1 << 20;

pub const Layout = struct {
    unit: u64,
    units: usize,
    minimum: usize,

    pub fn parse(text: []const u8) !Layout {
        var words = std.mem.tokenizeAny(u8, text, " \t\r\n");
        if (!std.mem.eql(u8, words.next() orelse return error.InvalidLayout, "TFPOOL1")) return error.InvalidLayout;
        var values: [3]usize = undefined;
        for (&values) |*v| {
            const token = words.next() orelse return error.InvalidLayout;
            if (std.mem.findNone(u8, token, "0123456789") != null) return error.InvalidLayout;
            v.* = std.fmt.parseInt(usize, token, 10) catch return error.InvalidLayout;
        }
        const size, const units, const floor = values;
        if (words.next() != null or size == 0 or size > 4096 or units == 0 or units > max_units or floor == 0 or floor > units)
            return error.InvalidLayout;
        return .{ .unit = size * @as(u64, mib), .units = units, .minimum = floor };
    }

    pub fn count(l: Layout, bytes: u64) usize {
        return @intCast(@min(l.units, (bytes -| 1) / l.unit + 1));
    }
};

const Unit = struct {
    file: File,
    taken: bool = false,
};

fn regular(dir: Io.Dir, io: Io, name: []const u8) !File {
    if (comptime @import("builtin").os.tag == .windows) return error.UnsupportedPoolPlatform;
    const fd = try std.posix.openat(dir.handle, name, .{
        .ACCMODE = .RDONLY,
        .CLOEXEC = true,
        .NOFOLLOW = true,
        .NONBLOCK = true,
    }, 0);
    const file: File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    errdefer file.close(io);
    const stat = try file.stat(io);
    if (stat.kind != .file or stat.nlink != 1) return error.InvalidPoolFile;
    return file;
}

pub const Credits = struct {
    io: Io,
    config: File,
    demand: File,
    layout: Layout,
    units: [max_units]Unit = undefined,
    held: usize = 0,

    pub fn open(io: Io, dir: Io.Dir) !Credits {
        const file = try regular(dir, io, "layout");
        errdefer file.close(io);
        if (!try file.tryLock(io, .shared)) return error.PoolBusy;
        var data: [96]u8 = undefined;
        const n = try file.readPositionalAll(io, &data, 0);
        if (n == data.len) return error.InvalidLayout;
        const layout = try Layout.parse(data[0..n]);
        const signal = try regular(dir, io, "demand");
        errdefer signal.close(io);
        var c: Credits = .{ .io = io, .config = file, .demand = signal, .layout = layout };
        var opened: usize = 0;
        errdefer for (c.units[0..opened]) |u| u.file.close(io);
        for (c.units[0..layout.units], 0..) |*u, i| {
            var buf: [16]u8 = undefined;
            u.* = .{ .file = try regular(dir, io, try std.fmt.bufPrint(&buf, "unit-{d}", .{i})) };
            opened += 1;
        }
        return c;
    }

    pub fn close(c: *Credits) void {
        for (c.units[0..c.layout.units]) |u| u.file.close(c.io);
        c.demand.close(c.io);
        c.config.close(c.io);
        c.* = undefined;
    }

    pub fn bytes(c: *const Credits) u64 {
        return c.held * c.layout.unit;
    }

    pub fn trim(c: *Credits, keep: usize) void {
        var i = c.layout.units;
        while (c.held > keep) {
            i -= 1;
            const u = &c.units[i];
            if (!u.taken) continue;
            u.file.unlock(c.io);
            u.taken = false;
            c.held -= 1;
        }
    }

    pub fn grow(c: *Credits, target: usize) !bool {
        std.debug.assert(target <= c.layout.units);
        const before = c.held;
        errdefer c.trim(before);
        for (c.units[0..c.layout.units]) |*u| {
            if (c.held >= target) break;
            if (u.taken or !try u.file.tryLock(c.io, .exclusive)) continue;
            u.taken = true;
            c.held += 1;
        }
        return c.held >= target;
    }

    pub fn wanted(c: *Credits) !bool {
        if (!try c.demand.tryLock(c.io, .shared)) return true;
        c.demand.unlock(c.io);
        return false;
    }

    pub fn obtain(c: *Credits, target: usize, wait_ms: u32) !bool {
        if (try c.grow(target)) return true;
        if (wait_ms == 0) return false;
        const start = Io.Clock.awake.now(c.io);
        const end = @as(i96, wait_ms) * std.time.ns_per_ms;
        var signalled = false;
        defer if (signalled) c.demand.unlock(c.io);
        while (start.durationTo(Io.Clock.awake.now(c.io)).toNanoseconds() < end) {
            if (!signalled) {
                // wanted() briefly takes the shared lock: retry exclusive demand acquisition inside the wait window.
                if (try c.demand.tryLock(c.io, .exclusive)) {
                    signalled = true;
                } else {
                    try Io.sleep(c.io, .fromMilliseconds(1), .awake);
                    if (try c.grow(target)) return true;
                    continue;
                }
            }
            try Io.sleep(c.io, .fromMilliseconds(4), .awake);
            if (try c.grow(target)) return true;
        }
        return false;
    }
};

const t = std.testing;

fn setup(dir: Io.Dir, layout: []const u8, n: usize) !void {
    try dir.writeFile(t.io, .{ .sub_path = "layout", .data = layout });
    try dir.writeFile(t.io, .{ .sub_path = "demand", .data = "" });
    for (0..n) |i| {
        var buf: [16]u8 = undefined;
        try dir.writeFile(t.io, .{ .sub_path = try std.fmt.bufPrint(&buf, "unit-{d}", .{i}), .data = "" });
    }
}

test "cache credits: reject malformed or excessive dimensions and round conservatively" {
    for ([_][]const u8{ "", "TFPOOL2 1 2 1", "TFPOOL1 0 1 1", "TFPOOL1 4 65 1", "TFPOOL1 4 5 0", "TFPOOL1 4 2 3", "TFPOOL1 1 2 1 extra", "TFPOOL1 9999999999999999999999 1 1", "TFPOOL1 4 2 -1" }) |s|
        try t.expectError(error.InvalidLayout, Layout.parse(s));
    const l = try Layout.parse("TFPOOL1 16 12 4\n");
    try t.expectEqual(7, l.count(111 * mib));
    try t.expectEqual(7, l.count(112 * mib));
    try t.expectEqual(8, l.count(112 * mib + 1));
    try t.expectEqual(12, l.count(std.math.maxInt(u64)));
}

test "cache credits: partial grants, advisory demand, retry and owner exit" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try setup(tmp.dir, "TFPOOL1 16 12 4", 12);
    var first = try Credits.open(t.io, tmp.dir);
    defer first.close();
    {
        var second = try Credits.open(t.io, tmp.dir);
        defer second.close();
        try t.expect(try first.obtain(8, 0));
        try t.expect(!try second.obtain(8, 0));
        try t.expectEqual(192 * mib, first.bytes() + second.bytes());
        try t.expect(!try first.wanted());
        try t.expect(try second.demand.tryLock(t.io, .exclusive));
        try t.expect(try first.wanted());
        second.demand.unlock(t.io);
        first.trim(4);
        try t.expect(try second.obtain(8, 0));
        try t.expect(!try first.obtain(5, 5));
        try t.expect(!try second.wanted());
        try t.expectEqual(192 * mib, first.bytes() + second.bytes());
    }
    try t.expect(try first.obtain(12, 0));
}

test "cache credits: incomplete files never form a smaller pool" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try setup(tmp.dir, "TFPOOL1 1 4 2", 3);
    try t.expectError(error.FileNotFound, Credits.open(t.io, tmp.dir));
}

test {
    _ = @import("cache_credits_test.zig");
}
