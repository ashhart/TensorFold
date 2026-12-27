//! One conversation's older attention keys and values on SSD, bit for bit: 4-token blocks, cloned with the file.
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;
const folder = @import("horizon_folder.zig");

/// Tokens in a block: what the indexer selects by.
pub const BLOCK = 4;
/// Blocks whose iovecs are made at once, two a head and block; one call takes `per_call` of them.
pub const CALL = 256;

pub const Error = error{ HorizonOpen, HorizonClone, HorizonRead, HorizonWrite, HorizonUnlink, HorizonUnsupported };

/// `row`: bytes of one head's key (or value) at one token; `cap`: the conversation's most tokens.
pub const Shape = struct {
    layers: usize,
    heads: usize,
    row: usize,
    cap: usize,

    pub fn blockBytes(s: Shape) usize {
        return 2 * s.heads * BLOCK * s.row;
    }

    pub fn blocks(s: Shape) usize {
        return (s.cap + BLOCK - 1) / BLOCK;
    }

    pub fn bytes(s: Shape) usize {
        return s.layers * s.blocks() * s.blockBytes();
    }
};

/// Head-major rows in memory: head h's row r at (h * stride + r) * Shape.row, keys and values alike.
pub const Rows = struct { keys: [*]u8, vals: [*]u8, stride: usize };

extern "c" fn fclonefileat(src: c_int, dir: c_int, name: [*:0]const u8, flags: u32) c_int;

pub const File = struct {
    fd: c_int,
    dir: c_int, // borrowed
    shape: Shape,

    /// A new sparse file in `dir` without a name, so it goes with its last descriptor, also after a crash.
    pub fn create(dir: c_int, shape: Shape) Error!File {
        if (comptime !folder.posix) return error.HorizonUnsupported;
        for (0..folder.TRIES) |_| {
            var buf: folder.Name = undefined;
            const name = folder.next(&buf);
            const fd = c.openat(dir, name, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true, .NOFOLLOW = true }, @as(c.mode_t, 0o600));
            if (fd < 0 and c.errno(fd) == .EXIST) continue;
            if (fd < 0) return error.HorizonOpen;
            errdefer _ = c.close(fd);
            const marked = folder.mark(fd); // first: a start knows one that is left behind
            try folder.unname(dir, name, fd);
            if (!marked or c.ftruncate(fd, @intCast(shape.bytes())) != 0) return error.HorizonOpen;
            return .{ .fd = fd, .dir = dir, .shape = shape };
        }
        return error.HorizonOpen;
    }

    /// A second file with this one's blocks, sharing their storage until either writes (APFS). No name either.
    pub fn clone(f: File) Error!File {
        if (comptime builtin.os.tag != .macos) return error.HorizonUnsupported;
        if (!folder.mark(f.fd)) return error.HorizonClone; // a clone takes it over: a start knows one left behind
        const was = folder.Data.at(f.fd, "") orelse return error.HorizonClone;
        for (0..folder.TRIES) |_| {
            var buf: folder.Name = undefined;
            const name = folder.next(&buf);
            const rc = fclonefileat(f.fd, f.dir, name, 0);
            if (rc == 0) return .{ .fd = try folder.claim(f.dir, name, was.since(f.fd, f.dir, name)), .dir = f.dir, .shape = f.shape };
            if (c.errno(rc) != .EXIST) return error.HorizonClone; // nothing was made, so nothing is removed
        }
        return error.HorizonOpen;
    }

    /// Releases the spilled blocks: the file becomes empty and gives its storage back.
    pub fn truncate(f: File) Error!void {
        if (!folder.empty(f.fd)) return error.HorizonWrite;
    }

    pub fn close(f: File) void {
        if (comptime folder.posix) _ = c.close(f.fd);
    }

    fn offset(f: File, layer: usize, block: usize) usize {
        return (layer * f.shape.blocks() + block) * f.shape.blockBytes();
    }

    /// Blocks [block, block + n) of `layer` from the rows starting at `row`.
    pub fn write(f: File, layer: usize, block: usize, n: usize, from: Rows, row: usize) Error!void {
        var done: usize = 0;
        while (done < n) {
            const k = @min(n - done, CALL);
            var iov: [CALL * 8]c.iovec_const = undefined;
            const m = f.vectors(c.iovec_const, &iov, from, row + done * BLOCK, k);
            const want = k * f.shape.blockBytes();
            var at: usize = 0;
            while (at < m) : (at += per_call) {
                const part = iov[at..@min(m, at + per_call)];
                try move(want * part.len / m, pwrites, f.fd, part, f.offset(layer, block + done) + at * BLOCK * f.shape.row, error.HorizonWrite);
            }
            done += k;
        }
    }

    /// Blocks [block, block + n) of `layer` into the rows starting at `row`.
    pub fn read(f: File, layer: usize, block: usize, n: usize, to: Rows, row: usize) Error!void {
        var done: usize = 0;
        while (done < n) {
            const k = @min(n - done, CALL);
            var iov: [CALL * 8]c.iovec = undefined;
            const m = f.vectors(c.iovec, &iov, to, row + done * BLOCK, k);
            const want = k * f.shape.blockBytes();
            var at: usize = 0;
            while (at < m) : (at += per_call) {
                const part = iov[at..@min(m, at + per_call)];
                try move(want * part.len / m, preads, f.fd, part, f.offset(layer, block + done) + at * BLOCK * f.shape.row, error.HorizonRead);
            }
            done += k;
        }
    }

    const per_call = 1024; // IOV_MAX

    /// A block on file: each head's keys, then each head's values.
    fn vectors(f: File, comptime V: type, out: *[CALL * 8]V, rows: Rows, row: usize, n: usize) usize {
        std.debug.assert(f.shape.heads <= 4);
        const len = BLOCK * f.shape.row;
        var i: usize = 0;
        for (0..n) |b| for ([_][*]u8{ rows.keys, rows.vals }) |base| for (0..f.shape.heads) |h| {
            out[i] = .{ .base = base + (h * rows.stride + row + b * BLOCK) * f.shape.row, .len = len };
            i += 1;
        };
        return i;
    }

    fn preads(fd: c_int, iov: []const c.iovec, at: usize) isize {
        return if (comptime !folder.posix) -1 else c.preadv(fd, iov.ptr, @intCast(iov.len), @intCast(at));
    }

    fn pwrites(fd: c_int, iov: []const c.iovec_const, at: usize) isize {
        return if (comptime !folder.posix) -1 else c.pwritev(fd, iov.ptr, @intCast(iov.len), @intCast(at));
    }

    /// Whole calls only: a short one (a full disk, a cut file) is an error, never a partly filled row.
    fn move(want: usize, comptime call: anytype, fd: c_int, iov: anytype, at: usize, err: Error) Error!void {
        while (true) {
            const n = call(fd, iov, at);
            if (n < 0 and c.errno(n) == .INTR) continue;
            if (n < 0 or @as(usize, @intCast(n)) != want) return err;
            return;
        }
    }
};

const Mem = struct {
    keys: []u8,
    vals: []u8,
    stride: usize,

    fn init(shape: Shape, stride: usize, seed: ?u64) !Mem {
        const a = std.testing.allocator;
        const n = shape.heads * stride * shape.row;
        const keys = try a.alloc(u8, n);
        errdefer a.free(keys);
        const m: Mem = .{ .keys = keys, .vals = try a.alloc(u8, n), .stride = stride };
        if (seed) |s| {
            var rng: std.Random.DefaultPrng = .init(s);
            rng.random().bytes(m.keys);
            rng.random().bytes(m.vals);
        } else {
            @memset(m.keys, 0xAA);
            @memset(m.vals, 0xAA);
        }
        return m;
    }

    fn deinit(m: Mem) void {
        std.testing.allocator.free(m.keys);
        std.testing.allocator.free(m.vals);
    }

    fn rows(m: Mem) Rows {
        return .{ .keys = m.keys.ptr, .vals = m.vals.ptr, .stride = m.stride };
    }
};

fn sameRows(shape: Shape, a: Mem, at: usize, b: Mem, bt: usize, n: usize) !void {
    for (0..shape.heads) |h| for ([_][2][]u8{ .{ a.keys, b.keys }, .{ a.vals, b.vals } }) |p|
        try std.testing.expectEqualSlices(u8, p[0][(h * a.stride + at) * shape.row ..][0 .. n * shape.row], p[1][(h * b.stride + bt) * shape.row ..][0 .. n * shape.row]);
}

test "horizon file: blocks come back bit for bit across layers, strides and calls past the iovec limit" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_]usize{ 1, 2, 4 }) |heads| {
        const shape: Shape = .{ .layers = 3, .heads = heads, .row = 16, .cap = 4096 };
        const f = try File.create(tmp.dir.handle, shape);
        defer f.close();
        const live = try Mem.init(shape, 3000, 7 + heads);
        defer live.deinit();
        for (0..3) |l| try f.write(l, 11 * l, 700, live.rows(), 100 * l);
        const back = try Mem.init(shape, shape.cap, null);
        defer back.deinit();
        for (0..3) |l| {
            try f.read(l, 11 * l, 700, back.rows(), 44 * l);
            try sameRows(shape, live, 100 * l, back, 44 * l, 2800);
        }
    }
}

test "horizon file: a clone keeps the blocks it was taken with, from a file that has no name" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const shape: Shape = .{ .layers = 2, .heads = 2, .row = 32, .cap = 1024 };
    const one = try Mem.init(shape, 1024, 1);
    defer one.deinit();
    const two = try Mem.init(shape, 1024, 2);
    defer two.deinit();
    const back = try Mem.init(shape, 1024, null);
    defer back.deinit();
    const f = try File.create(tmp.dir.handle, shape);
    var open = true;
    defer if (open) f.close();
    try f.write(1, 0, 256, one.rows(), 0);
    const g = try f.clone();
    defer g.close();
    for ([_]File{ f, g }) |own| {
        var st: c.Stat = undefined;
        try std.testing.expectEqual(@as(c_int, 0), c.fstat(own.fd, &st));
        try std.testing.expectEqual(@as(c.mode_t, 0o600), st.mode & 0o777); // no other user reads what was said
    }
    try f.write(1, 0, 256, two.rows(), 0);
    try g.read(1, 0, 256, back.rows(), 0);
    try sameRows(shape, one, 0, back, 0, 1024);
    try f.read(1, 0, 256, back.rows(), 0);
    try sameRows(shape, two, 0, back, 0, 1024);
    f.close();
    open = false;
    try g.read(1, 3, 5, back.rows(), 12);
    try sameRows(shape, one, 12, back, 12, 20);
    var it = tmp.dir.iterate();
    try std.testing.expectEqual(null, try it.next(std.testing.io)); // nothing left by name
}

test "horizon file: a folder that keeps every name gets no file and no clone, and nothing with rows stays in it" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const level = folder.quiet();
    defer std.testing.log_level = level;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const shape: Shape = .{ .layers = 1, .heads = 2, .row = 16, .cap = 64 };
    const m = try Mem.init(shape, 64, 5);
    defer m.deinit();
    const f = try File.create(tmp.dir.handle, shape);
    defer f.close();
    try f.write(0, 0, 4, m.rows(), 0);
    try folder.keepNames(tmp.dir.handle, true);
    defer folder.keepNames(tmp.dir.handle, false) catch {};
    try std.testing.expectError(error.HorizonUnlink, File.create(tmp.dir.handle, shape));
    try folder.expectSaid(&.{ "the new file horizon-", "(PERM)", "holds no attention keys or values" });
    try std.testing.expectError(error.HorizonUnlink, f.clone());
    try folder.expectSaid(&.{ "the clone horizon-", "(PERM) and is empty now" });
    try std.testing.expectEqual(@as(usize, 2), try leftEmpty(tmp.dir));
    const back = try Mem.init(shape, 64, null);
    defer back.deinit();
    try f.read(0, 0, 4, back.rows(), 0);
    try sameRows(shape, m, 0, back, 0, 16); // the file the clone was taken from keeps its rows
    try folder.keepNames(tmp.dir.handle, false);
    const io = std.testing.io;
    for ([_][]const u8{ "horizon-99999999-0.kv", "horizon-99999999-1.kv" }) |gone| { // as if their server ended
        var it = tmp.dir.iterate();
        while (try it.next(io)) |entry| if (!std.mem.startsWith(u8, entry.name, "horizon-99999999-")) {
            try tmp.dir.rename(entry.name, tmp.dir, gone, io);
            break;
        };
    }
    folder.sweep(std.testing.allocator, io, tmp.dir.handle);
    try std.testing.expectEqual(@as(usize, 0), try leftEmpty(tmp.dir)); // a later start knows both as a server's
}

/// How many files `dir` holds, each of them empty.
fn leftEmpty(dir: std.Io.Dir) !usize {
    var n: usize = 0;
    var it = dir.iterate();
    while (try it.next(std.testing.io)) |entry| : (n += 1)
        try std.testing.expectEqual(@as(u64, 0), (try dir.statFile(std.testing.io, entry.name, .{})).size);
    return n;
}

/// A shape and its rows for tests of one small file.
const small: Shape = .{ .layers = 1, .heads = 1, .row = 16, .cap = 64 };

/// Whether the file `name` in `dir` holds the first 16 of `m`'s rows.
fn expectRows(dir: std.Io.Dir, name: []const u8, m: Mem) !void {
    const it = try dir.openFile(std.testing.io, name, .{});
    defer it.close(std.testing.io);
    const back = try Mem.init(small, 64, null);
    defer back.deinit();
    try (File{ .fd = it.handle, .dir = dir.handle, .shape = small }).read(0, 0, 4, back.rows(), 0);
    try sameRows(small, m, 0, back, 0, 16);
}

test "horizon file: a clone that can't be opened is deleted by the name it was made under, or refused when it stays" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const level = folder.quiet();
    defer std.testing.log_level = level;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const m = try Mem.init(small, 64, 6);
    defer m.deinit();
    const f = try File.create(tmp.dir.handle, small);
    defer f.close();
    try f.write(0, 0, 4, m.rows(), 0);
    for ([_]bool{ false, true }) |keep| {
        if (keep) try folder.keepNames(tmp.dir.handle, true);
        defer if (keep) folder.keepNames(tmp.dir.handle, false) catch {};
        {
            const none = try folder.NoMore.at(f.fd);
            defer none.lift();
            try std.testing.expectError(if (keep) error.HorizonUnlink else error.HorizonOpen, f.clone());
        }
        if (!keep) try std.testing.expectEqual(@as(usize, 0), try leftEmpty(tmp.dir));
    }
    try folder.expectSaid(&.{ "the clone horizon-", "neither opened nor deleted (PERM) and still holds attention keys and values", "is the server's before you delete it" });
    var it = tmp.dir.iterate();
    const name = (try it.next(std.testing.io)).?.name;
    try std.testing.expect(std.mem.startsWith(u8, name, "horizon-") and std.mem.endsWith(u8, name, ".kv"));
    try expectRows(tmp.dir, name, m); // so no message may call it empty
    try std.testing.expectEqual(null, try it.next(std.testing.io));
}

test "horizon file: clones made in a row are all taken, though the call can give the file a new data ID" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const shape: Shape = .{ .layers = 2, .heads = 2, .row = 512, .cap = 1024 };
    const m = try Mem.init(shape, 1024, 14);
    defer m.deinit();
    const back = try Mem.init(shape, 1024, null);
    defer back.deinit();
    const f = try File.create(tmp.dir.handle, shape);
    defer f.close();
    for (0..2) |l| try f.write(l, 0, 192, m.rows(), 0);
    const page = try std.posix.mmap(null, shape.blockBytes(), .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, f.fd, 0);
    defer std.posix.munmap(page);
    var held: [4]?File = @splat(null);
    defer for (held) |h| if (h) |g| g.close();
    for (&held, 0..) |*g, n| {
        page[0] ^= @intFromBool(n > 1); // the last two calls first store a change that is only in memory
        g.* = try f.clone();
    }
    const was = folder.Data.at(f.fd, "").?;
    try f.write(0, 192, 4, m.rows(), 768); // a change to a file that shares its data
    const name = "horizon-99999999-0.kv";
    try std.testing.expectEqual(@as(c_int, 0), fclonefileat(f.fd, f.dir, name, 0));
    const now = was.since(f.fd, f.dir, name);
    try std.testing.expect(now.id != was.id);
    const last: File = .{ .fd = try folder.claim(f.dir, name, now), .dir = f.dir, .shape = shape };
    defer last.close();
    for ([_]File{ held[3].?, last }) |g| for (0..2) |l| {
        try g.read(l, 0, 192, back.rows(), 0);
        try sameRows(shape, m, 0, back, 0, 768);
    };
}

/// What `name` in `dir` stands for, and when that was last touched in any way; null when nothing has the name.
fn touched(dir: std.Io.Dir, name: [:0]const u8) ?[6]i64 {
    var st: c.Stat = undefined;
    if (c.fstatat(dir.handle, name, &st, c.AT.SYMLINK_NOFOLLOW) != 0) return null;
    return .{ @bitCast(st.ino), st.size, st.nlink, st.mode, st.ctime().sec, st.ctime().nsec };
}

test "horizon file: what has a clone's name instead of it is not read, changed or deleted, and the clone is given up" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const level = folder.quiet();
    defer std.testing.log_level = level;
    const io = std.testing.io;
    const m = try Mem.init(small, 64, 8);
    defer m.deinit();
    const Put = enum { nothing, link, text, as_long, changed, copy, uncounted };
    const name = "horizon-99999999-0.kv";
    for (std.enums.values(Put)) |put| for ([_]c.mode_t{ 0o600, 0o400 }) |mode| for ([_]bool{ false, true }) |linked| for ([_]bool{ false, true }) |new_id| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const f = try File.create(tmp.dir.handle, small);
        defer f.close();
        try f.write(0, 0, 4, m.rows(), 0);
        const held = try f.clone();
        defer held.close();
        var was = folder.Data.at(f.fd, "").?;
        if (was.files == null and (put == .copy or put == .uncounted)) continue; // older macOS doesn't count them
        if (put == .uncounted) was.files = null; // as if the first look had failed to
        if (new_id) try f.write(0, 4, 4, m.rows(), 16); // as if the call had given it one
        try std.testing.expectEqual(@as(c_int, 0), fclonefileat(f.fd, f.dir, name, 0));
        try tmp.dir.rename(name, tmp.dir, "moved", io);
        switch (put) {
            .nothing => {},
            .link => try tmp.dir.symLink(io, "moved", name, .{}),
            .text => try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "another's" }),
            .as_long => try tmp.dir.writeFile(io, .{ .sub_path = name, .data = &@as([small.bytes()]u8, @splat('a')) }),
            .changed, .copy, .uncounted => {
                const moved = try tmp.dir.openFile(io, "moved", .{});
                defer moved.close(io);
                try std.testing.expectEqual(@as(c_int, 0), fclonefileat(moved.handle, f.dir, name, 0));
                if (put == .changed) {
                    const its = try tmp.dir.openFile(io, name, .{ .mode = .read_write });
                    defer its.close(io);
                    try its.writePositionalAll(io, "a", 0);
                }
            },
        }
        if (put != .nothing and put != .link) {
            try std.testing.expectEqual(@as(c_int, 0), c.fchmodat(f.dir, name, mode, 0)); // 0o400: read only
            if (linked) try tmp.dir.hardLink(name, tmp.dir, "second", io, .{});
        }
        const before = touched(tmp.dir, name);
        try std.testing.expectError(error.HorizonUnlink, folder.claim(f.dir, name, was.since(f.fd, f.dir, name)));
        try folder.expectSaid(&.{ "the clone made as " ++ name ++ " was given up", switch (put) {
            .nothing => "it was moved",
            .copy => "another program copied it",
            .uncounted => "did not say both times how many files hold its data",
            else => "another file has its name, or it was changed",
        }, "may stay in the folder, under this or another name" });
        try std.testing.expectEqual(before, touched(tmp.dir, name));
        try expectRows(tmp.dir, "moved", m);
    };
}

test "horizon file: a clone with a second name is emptied and refused, or left as it is when it can't be opened" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const level = folder.quiet();
    defer std.testing.log_level = level;
    const io = std.testing.io;
    const m = try Mem.init(small, 64, 10);
    defer m.deinit();
    const name = "horizon-99999999-0.kv";
    for ([_]bool{ true, false }) |opens| {
        if (!opens and c.geteuid() == 0) continue; // root opens any file
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const f = try File.create(tmp.dir.handle, small);
        defer f.close();
        try f.write(0, 0, 4, m.rows(), 0);
        const was = folder.Data.at(f.fd, "").?;
        try std.testing.expectEqual(@as(c_int, 0), fclonefileat(f.fd, f.dir, name, 0));
        try tmp.dir.hardLink(name, tmp.dir, "second", io, .{});
        if (!opens) try std.testing.expectEqual(@as(c_int, 0), c.fchmodat(f.dir, name, 0o400, 0));
        try std.testing.expectError(error.HorizonUnlink, folder.claim(f.dir, name, was));
        if (opens) {
            try folder.expectSaid(&.{ "the clone " ++ name, "has another name) and is empty now" });
            try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, name, .{}));
            try std.testing.expectEqual(@as(u64, 0), (try tmp.dir.statFile(io, "second", .{})).size);
        } else {
            try folder.expectSaid(&.{ "the clone made as " ++ name ++ " was given up (it has another name)", "may stay in the folder" });
            for ([_][]const u8{ name, "second" }) |both| try expectRows(tmp.dir, both, m);
        }
    }
}

test "horizon file: a clone that a dead server left by name goes at the next start, unless it was changed since" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const level = folder.quiet();
    defer std.testing.log_level = level;
    const io = std.testing.io;
    const m = try Mem.init(small, 64, 12);
    defer m.deinit();
    const name = "horizon-99999999-0.kv"; // past any pid
    for ([_]bool{ false, true }) |changed| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const f = try File.create(tmp.dir.handle, small);
        defer f.close();
        try f.write(0, 0, 4, m.rows(), 0);
        const g = try f.clone(); // which marks the file as it is now
        defer g.close();
        try std.testing.expectEqual(@as(c_int, 0), fclonefileat(f.fd, f.dir, name, 0));
        if (changed) {
            const its = try tmp.dir.openFile(io, name, .{ .mode = .read_write });
            defer its.close(io);
            try its.writePositionalAll(io, std.mem.sliceAsBytes(m.keys[0..64]), 0); // the bytes it had
        }
        try f.write(0, 4, 4, m.rows(), 16); // the server went on
        folder.sweep(std.testing.allocator, io, tmp.dir.handle);
        if (!changed) try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, name, .{})) else {
            try folder.expectSaid(&.{ name, "changed after a server made it" });
            try expectRows(tmp.dir, name, m);
        }
    }
}

test "horizon file: a name in use is another's: it is passed over, and its file stays as it was" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const shape: Shape = .{ .layers = 1, .heads = 1, .row = 16, .cap = 64 };
    try take(tmp.dir, folder.TRIES - 1);
    const f = try File.create(tmp.dir.handle, shape); // on its last try
    defer f.close();
    try take(tmp.dir, folder.TRIES);
    try std.testing.expectError(error.HorizonOpen, File.create(tmp.dir.handle, shape));
    var made: usize = 2 * folder.TRIES - 1;
    if (comptime builtin.os.tag == .macos) {
        try take(tmp.dir, folder.TRIES - 1);
        (try f.clone()).close();
        try take(tmp.dir, folder.TRIES);
        try std.testing.expectError(error.HorizonOpen, f.clone());
        made *= 2;
    }
    var it = tmp.dir.iterate();
    while (try it.next(std.testing.io)) |entry| : (made -= 1) {
        var text: [16]u8 = undefined;
        try std.testing.expectEqualStrings("another's", try tmp.dir.readFile(std.testing.io, entry.name, &text));
    }
    try std.testing.expectEqual(@as(usize, 0), made);
}

/// Gives the next `n` names to files that hold "another's".
fn take(dir: std.Io.Dir, n: usize) !void {
    var buf: folder.Name = undefined;
    const name = folder.next(&buf);
    const dash = std.mem.lastIndexOfScalar(u8, name, '-').?;
    const at = try std.fmt.parseInt(u64, name[dash + 1 .. name.len - ".kv".len], 10);
    for (1..n + 1) |k| {
        var other: folder.Name = undefined;
        const path = try std.fmt.bufPrint(&other, "{s}-{d}.kv", .{ name[0..dash], at + k });
        try dir.writeFile(std.testing.io, .{ .sub_path = path, .data = "another's" });
    }
}

test "horizon file: one that can't get its size is refused, and leaves no name" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const shape: Shape = .{ .layers = 1, .heads = 1, .row = 16, .cap = 64 };
    {
        const full = try folder.Full.at(shape.bytes() - 1);
        defer full.lift();
        try std.testing.expectError(error.HorizonOpen, File.create(tmp.dir.handle, shape));
    }
    (try File.create(tmp.dir.handle, shape)).close();
    var it = tmp.dir.iterate();
    try std.testing.expectEqual(null, try it.next(std.testing.io));
}

test "horizon file: a read past the end fails" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const shape: Shape = .{ .layers = 1, .heads = 2, .row = 16, .cap = 64 };
    const f = try File.create(tmp.dir.handle, shape);
    defer f.close();
    const m = try Mem.init(shape, 64, null);
    defer m.deinit();
    try std.testing.expectError(error.HorizonRead, f.read(0, 15, 2, m.rows(), 0));
}

test "horizon file: a released spill file is empty and writable again" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const shape: Shape = .{ .layers = 1, .heads = 1, .row = 16, .cap = 64 };
    const f = try File.create(tmp.dir.handle, shape);
    defer f.close();
    const m = try Mem.init(shape, 64, 3);
    defer m.deinit();
    try f.write(0, 0, 2, m.rows(), 0);
    try std.testing.expect(try length(f) > 0);
    try f.truncate();
    try std.testing.expectEqual(@as(u64, 0), try length(f));
    const back = try Mem.init(shape, 64, null);
    defer back.deinit();
    try std.testing.expectError(error.HorizonRead, f.read(0, 0, 1, back.rows(), 0)); // the old blocks are gone
    try f.write(0, 0, 1, m.rows(), 0);
    try f.read(0, 0, 1, back.rows(), 0);
    try sameRows(shape, m, 0, back, 0, 4);
}

pub fn length(f: File) !u64 {
    const file: std.Io.File = .{ .handle = f.fd, .flags = .{ .nonblocking = false } };
    return file.length(std.testing.io);
}

test "horizon file: truncating a spill file leaves a saved clone intact" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const shape: Shape = .{ .layers = 1, .heads = 2, .row = 16, .cap = 64 };
    const f = try File.create(tmp.dir.handle, shape);
    defer f.close();
    const m = try Mem.init(shape, 64, 9);
    defer m.deinit();
    try f.write(0, 0, 4, m.rows(), 0);
    const saved = try f.clone();
    defer saved.close();
    try f.truncate();
    const back = try Mem.init(shape, 64, null);
    defer back.deinit();
    try saved.read(0, 0, 4, back.rows(), 0);
    try sameRows(shape, m, 0, back, 0, 16);
    try std.testing.expectError(error.HorizonRead, f.read(0, 0, 1, back.rows(), 0));
}
