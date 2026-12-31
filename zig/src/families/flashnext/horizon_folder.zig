//! The folder behind `--horizon-kv`: its checks, which files in it are ours, and what a killed server left there.
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;

/// False on Windows, which has none of the file calls used here: the files compile there, and no folder opens.
pub const posix = builtin.os.tag != .windows;
/// Room for the longest name `next` prints and its closing zero.
pub const Name = [64]u8;
/// Names tried for one file: a name in use is somebody else's, so it is passed over and never removed.
pub const TRIES = 32;
/// The extended attribute of every file made here: its length and time of change then. A clone takes them over.
const MARK = "dev.tensorfold.horizon-kv";

extern "c" fn fsetxattr(fd: c_int, name: [*:0]const u8, value: [*]const u8, size: usize, position: u32, options: c_int) c_int;
extern "c" fn fgetxattr(fd: c_int, name: [*:0]const u8, value: [*]u8, size: usize, position: u32, options: c_int) isize;

var names: std.atomic.Value(u64) = .init(0);

/// macOS `struct statfs`, of which only the file system's type name is read.
const Statfs = extern struct { head: [72]u8, name: [16]u8, tail: [2080]u8 };

/// Whether the folder behind `dir` is on APFS, whose clones share storage.
pub fn apfs(dir: c_int) bool {
    if (comptime builtin.os.tag != .macos) return false;
    const symbol = if (builtin.cpu.arch == .x86_64) "fstatfs$INODE64" else "fstatfs";
    const fstatfs = @extern(*const fn (c_int, *Statfs) callconv(.c) c_int, .{ .name = symbol });
    var fs: Statfs = undefined;
    return fstatfs(dir, &fs) == 0 and std.mem.eql(u8, std.mem.sliceTo(&fs.name, 0), "apfs");
}

/// Whether this user owns the folder behind `dir` and its mode lets nobody else make or remove files in it.
pub fn private(dir: c_int) bool {
    const it = Facts.at(dir, "") orelse return false;
    return it.uid == c.geteuid() and it.mode & 0o022 == 0;
}

/// Which file a descriptor or a name stands for, and how many names that file has.
const Facts = struct {
    dev: u64,
    ino: u64,
    links: u64,
    uid: u64,
    mode: u64,

    /// Of `name` in `dir`, where a link is the link itself; of what is open at `dir` when `name` is empty.
    fn at(dir: c_int, name: [:0]const u8) ?Facts {
        if (comptime builtin.os.tag == .linux) {
            const linux = std.os.linux;
            const flags: u32 = if (name.len == 0) linux.AT.EMPTY_PATH else linux.AT.SYMLINK_NOFOLLOW;
            var s: linux.Statx = undefined;
            if (linux.errno(linux.statx(dir, name, flags, linux.STATX.BASIC_STATS, &s)) != .SUCCESS) return null;
            return .{ .dev = @as(u64, s.dev_major) << 32 | s.dev_minor, .ino = s.ino, .links = s.nlink, .uid = s.uid, .mode = s.mode };
        }
        var s: c.Stat = undefined;
        if ((if (name.len == 0) c.fstat(dir, &s) else c.fstatat(dir, name, &s, c.AT.SYMLINK_NOFOLLOW)) != 0) return null;
        return .{ .dev = @as(u32, @bitCast(s.dev)), .ino = s.ino, .links = s.nlink, .uid = s.uid, .mode = s.mode };
    }

    fn same(a: Facts, b: Facts) bool {
        return a.dev == b.dev and a.ino == b.ino;
    }

    /// A regular file of this user's own with one name.
    fn single(it: Facts) bool {
        return it.mode & c.S.IFMT == c.S.IFREG and it.uid == c.geteuid() and it.links == 1;
    }
};

/// `horizon-<pid>-<n>.kv` for a new file; this process never gives an `n` twice.
pub fn next(buf: *Name) [:0]const u8 {
    return print(buf, c.getpid(), names.fetchAdd(1, .monotonic));
}

fn print(buf: *Name, pid: c.pid_t, n: u64) [:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "horizon-{d}-{d}.kv", .{ pid, n }, 0) catch unreachable;
}

/// Which data a file holds: APFS gives a clone its source's `id`, and a new one to whichever then changes.
pub const Data = struct {
    id: u64,
    files: ?u32, // how many files hold all of it now, where the system counts them (macOS 14 on)

    const List = extern struct { count: u16 = 5, reserved: u16 = 0, returned: u32 = 1 << 31, volume: u32 = 0, folder: u32 = 0, file: u32 = 0, more: u32 };
    const ID = 0x100;
    const FILES = 0x1000;
    extern "c" fn fgetattrlist(fd: c_int, list: *const List, to: *anyopaque, size: usize, options: u32) c_int;
    extern "c" fn getattrlistat(dir: c_int, name: [*:0]const u8, list: *const List, to: *anyopaque, size: usize, options: c_ulong) c_int;

    /// Of `name` in `dir`, where a link is the link itself; of what is open at `dir` when `name` is empty.
    pub fn at(dir: c_int, name: [:0]const u8) ?Data {
        if (comptime builtin.os.tag != .macos) return null;
        return most(dir, name, ID | FILES);
    }

    /// What the clone just made as `name` must match: `was`, or a new data ID that the call gave `source` first.
    pub fn since(was: Data, source: c_int, dir: c_int, name: [:0]const u8) Data {
        const there = at(dir, name) orelse return was;
        if (there.id == was.id) return was;
        const now = at(source, "") orelse return was;
        return .{ .id = now.id, .files = if (was.files == null) null else 1 }; // no other file held it before
    }

    /// All of `what`, or the ID alone on a system that doesn't know the rest; null when the look failed.
    fn most(dir: c_int, name: [:0]const u8, what: u32) ?Data {
        return ask(dir, name, what) catch |err| if (err == error.Unsupported) ask(dir, name, ID) catch null else null;
    }

    fn ask(dir: c_int, name: [:0]const u8, what: u32) error{ Unsupported, Failed }!Data {
        var got: extern struct { length: u32, returned: [5]u32, id: u64 align(4), files: u32 } = undefined;
        const list: List = .{ .more = what };
        const EXTENDED = 0x20;
        const NOFOLLOW = 0x1;
        while (true) {
            const rc = if (name.len == 0) fgetattrlist(dir, &list, &got, @sizeOf(@TypeOf(got)), EXTENDED) else getattrlistat(dir, name, &list, &got, @sizeOf(@TypeOf(got)), EXTENDED | NOFOLLOW);
            if (rc == 0) break;
            switch (c.errno(rc)) {
                .INTR => {},
                .INVAL => return error.Unsupported,
                else => return error.Failed,
            }
        }
        if (got.returned[4] & ID == 0) return error.Failed;
        return .{ .id = got.id, .files = if (got.returned[4] & FILES != 0) got.files else null };
    }

    /// Why the file at `name` in `dir` isn't shown to be the one clone made of this data since; null when it is.
    fn unlike(was: Data, dir: c_int, name: [:0]const u8) ?[]const u8 {
        return was.against(at(dir, name) orelse return "it was moved or can't be looked at");
    }

    /// A copy that was changed since is in neither count: only one that still holds the same data shows.
    fn against(was: Data, now: Data) ?[]const u8 {
        if (now.id != was.id) return "another file has its name, or it was changed";
        const once = "the system did not say both times how many files hold its data";
        const before = was.files orelse return if (now.files == null) null else once;
        const files = now.files orelse return once;
        return if (files > @max(before, 1) + 1) "another program copied it" else null;
    }
};

const Mark = extern struct {
    size: i64,
    sec: i64,
    nsec: i64,

    fn of(fd: c_int) ?Mark {
        var s: c.Stat = undefined;
        if (c.fstat(fd, &s) != 0) return null;
        const at = s.mtime();
        return .{ .size = s.size, .sec = at.sec, .nsec = at.nsec };
    }
};

/// Marks the file open at `fd` as ours, and as it is now; false when it can't.
pub fn mark(fd: c_int) bool {
    if (comptime builtin.os.tag != .macos) return true; // no clones there, so nothing with rows ever has a name
    const now = Mark.of(fd) orelse return false;
    return fsetxattr(fd, MARK, std.mem.asBytes(&now), @sizeOf(Mark), 0, 0) == 0;
}

/// Why the file open at `fd` isn't shown to be as a server left it; null when it is, or a marked one is empty.
fn foreign(fd: c_int) ?[]const u8 {
    var was: Mark = undefined;
    if (fgetxattr(fd, MARK, std.mem.asBytes(&was), @sizeOf(Mark), 0, 0) != @sizeOf(Mark)) return "it has no server's mark";
    const now = Mark.of(fd) orelse return "it can't be looked at";
    return if (now.size == 0 or std.meta.eql(was, now)) null else "it was changed after a server made it";
}

/// Takes the name of the new file open at `fd` away. One that keeps a name is refused before it holds a row.
pub fn unname(dir: c_int, name: [:0]const u8, fd: c_int) error{HorizonUnlink}!void {
    const why = detach(dir, name, fd) orelse return;
    warn("the new file {s} could not be deleted ({s}): it is not used and holds no attention keys or values", .{ name, why });
    return error.HorizonUnlink;
}

/// Deletes `name` while it stands for the file open at `fd`: null once that file has no name, else why it has one.
fn detach(dir: c_int, name: [:0]const u8, fd: c_int) ?[]const u8 {
    while (true) {
        const own = Facts.at(fd, "") orelse return "it can't be looked at";
        if (own.links == 0) return null;
        const there = Facts.at(dir, name);
        if (there == null or !own.same(there.?)) return "it was moved or has another name";
        const rc = c.unlinkat(dir, name, 0);
        if (rc != 0 and c.errno(rc) != .INTR) return @tagName(c.errno(rc));
    }
}

/// Cuts the file open at `fd` to no bytes, which gives its storage back; false when it can't.
pub fn empty(fd: c_int) bool {
    if (comptime !posix) return false;
    while (true) {
        const rc = c.ftruncate(fd, 0);
        if (rc == 0) return true;
        if (c.errno(rc) != .INTR) return false;
    }
}

/// Opens the clone of `was` just made as `name` and takes its name away; what isn't shown to be it is left alone.
pub fn claim(dir: c_int, name: [:0]const u8, was: Data) error{ HorizonOpen, HorizonUnlink }!c_int {
    const fd = c.openat(dir, name, .{ .ACCMODE = .RDWR, .CLOEXEC = true, .NOFOLLOW = true, .NONBLOCK = true }, @as(c.mode_t, 0));
    if (fd < 0) return discard(dir, name, was);
    errdefer _ = c.close(fd);
    if (was.unlike(fd, "")) |why| return lost(name, why);
    const kept = detach(dir, name, fd);
    if (was.unlike(fd, "")) |why| return lost(name, why); // again before use: it could be opened by name until now
    const why = kept orelse return fd;
    warn("the clone {s} could not be deleted ({s}) and {s}", .{ name, why, if (empty(fd)) "is empty now" else HOLDS });
    return error.HorizonUnlink;
}

const HOLDS = "still holds attention keys and values. " ++ BY_HAND;
/// The name in a warning may be another program's file by the time somebody acts on it.
const BY_HAND = "Make sure a file is the server's before you delete it by hand";

/// Deletes the clone made as `name`, which can't be opened, as long as it is shown to be that clone.
fn discard(dir: c_int, name: [:0]const u8, was: Data) error{ HorizonOpen, HorizonUnlink } {
    while (true) {
        if (was.unlike(dir, name)) |why| return lost(name, why);
        const it = Facts.at(dir, name) orelse return lost(name, "it was moved");
        if (!it.single()) return lost(name, "it has another name");
        const rc = c.unlinkat(dir, name, 0);
        if (rc == 0) return error.HorizonOpen;
        if (c.errno(rc) == .INTR) continue;
        warn("the clone {s} could be neither opened nor deleted ({t}) and " ++ HOLDS, .{ name, c.errno(rc) });
        return error.HorizonUnlink;
    }
}

fn lost(name: []const u8, why: []const u8) error{HorizonUnlink} {
    warn("the clone made as {s} was given up ({s}): attention keys and values may stay in the folder, under this or another name. " ++ BY_HAND, .{ name, why });
    return error.HorizonUnlink;
}

/// The last warning, kept for tests.
var said: [if (builtin.is_test) 512 else 0]u8 = @splat(0);

fn warn(comptime text: []const u8, args: anytype) void {
    if (comptime builtin.is_test) _ = std.fmt.bufPrintSentinel(&said, text, args, 0) catch unreachable;
    std.log.warn("--horizon-kv: " ++ text, args);
}

/// Deletes unchanged files that ended servers left by name. Any other such file stays, with a warning.
pub fn sweep(gpa: std.mem.Allocator, io: std.Io, dir: c_int) void {
    if (comptime builtin.os.tag != .macos) return;
    var found: std.ArrayList(Name) = .empty; // read to the end first: deleting can hide the names not read yet
    defer found.deinit(gpa);
    look(gpa, io, dir, &found) catch |err| warn("could not look for files left by servers that are gone: {t}", .{err});
    for (found.items) |*buf| {
        const name = std.mem.sliceTo(@as([*:0]const u8, @ptrCast(buf)), 0);
        if (leave(dir, name)) |why| {
            warn("{s} stays in the folder ({s}): delete it by hand if it is a server's, as it may hold attention keys and values", .{ name, why });
        } else std.log.info("--horizon-kv: deleted {s}, left by a server that is gone", .{name});
    }
}

fn look(gpa: std.mem.Allocator, io: std.Io, dir: c_int, found: *std.ArrayList(Name)) !void {
    const folder: std.Io.Dir = .{ .handle = dir };
    var d = try folder.openDir(io, ".", .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        var buf: Name = undefined;
        if (abandoned(&buf, entry.name) != null) try found.append(gpa, buf);
    }
}

/// Why `name` stays: it is deleted, never written to, once shown to be as a server left it, with no other name.
fn leave(dir: c_int, name: [:0]const u8) ?[]const u8 {
    const fd = c.openat(dir, name, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOFOLLOW = true, .NONBLOCK = true }, @as(c.mode_t, 0));
    if (fd < 0) return "it can't be opened";
    defer _ = c.close(fd);
    const it = Facts.at(fd, "") orelse return "it can't be looked at";
    if (!it.single()) return "it is no file of this user's own with one name";
    return foreign(fd) orelse detach(dir, name, fd);
}

/// `name` in `buf` when `next` printed it in a process that is gone; null for every other name.
fn abandoned(buf: *Name, name: []const u8) ?[:0]const u8 {
    if (!std.mem.startsWith(u8, name, "horizon-") or !std.mem.endsWith(u8, name, ".kv")) return null;
    var parts = std.mem.splitScalar(u8, name["horizon-".len .. name.len - ".kv".len], '-');
    const pid = std.fmt.parseInt(c.pid_t, parts.first(), 10) catch return null;
    const n = std.fmt.parseInt(u64, parts.rest(), 10) catch return null;
    const same = print(buf, pid, n); // unlike a name with a sign or a zero in front
    if (pid <= 0 or !std.mem.eql(u8, name, same)) return null;
    const running = c.kill(pid, @fromBackingInt(@intCast(0))) == 0 or c.errno(-1) != .SRCH;
    return if (running) null else same;
}

const testing = std.testing;

/// For tests: files can be made in the folder but not deleted from it, until this is called with false.
pub fn keepNames(dir: c_int, on: bool) !void {
    const fchflags = @extern(*const fn (c_int, u32) callconv(.c) c_int, .{ .name = "fchflags" });
    const UF_APPEND = 0x4;
    try testing.expectEqual(@as(c_int, 0), fchflags(dir, if (on) UF_APPEND else 0));
}

/// For tests that provoke warnings: only errors are printed until the level this returns is set again.
pub fn quiet() std.log.Level {
    defer testing.log_level = .err;
    return testing.log_level;
}

/// For tests: the warning since the last call has each of `words` in it.
pub fn expectSaid(words: []const []const u8) !void {
    const text = std.mem.sliceTo(&said, 0);
    for (words) |w| if (std.mem.indexOf(u8, text, w) == null) return testing.expectEqualStrings(w, text);
    said[0] = 0;
}

/// For tests: this process's files end at `most` bytes until `lift`: a write past it fails, as in a full folder.
pub const Full = struct {
    limit: std.posix.rlimit,
    signal: std.posix.Sigaction,

    pub fn at(most: usize) !Full {
        var f: Full = .{ .limit = try std.posix.getrlimit(.FSIZE), .signal = undefined };
        const ignore: std.posix.Sigaction = .{ .handler = .{ .handler = std.posix.SIG.IGN }, .mask = std.posix.sigemptyset(), .flags = 0 };
        std.posix.sigaction(.XFSZ, &ignore, &f.signal);
        errdefer std.posix.sigaction(.XFSZ, &f.signal, null);
        try std.posix.setrlimit(.FSIZE, .{ .cur = @intCast(most), .max = f.limit.max });
        return f;
    }

    pub fn lift(f: *const Full) void {
        std.posix.setrlimit(.FSIZE, f.limit) catch unreachable;
        std.posix.sigaction(.XFSZ, &f.signal, null);
    }
};

/// For tests: this process can open no more files until `lift`.
pub const NoMore = struct {
    limit: std.posix.rlimit,

    pub fn at(fd: c_int) !NoMore {
        const n: NoMore = .{ .limit = try std.posix.getrlimit(.NOFILE) };
        const free = c.dup(fd); // the lowest one that is free
        try testing.expect(free >= 0 and c.close(free) == 0);
        try std.posix.setrlimit(.NOFILE, .{ .cur = @intCast(free), .max = n.limit.max });
        return n;
    }

    pub fn lift(n: *const NoMore) void {
        const most = 10240; // macOS takes no more here, though it may have started this process without a limit
        std.posix.setrlimit(.NOFILE, .{ .cur = @min(n.limit.cur, most), .max = n.limit.max }) catch unreachable;
    }
};

test "horizon folder: a name counts as left behind when it was printed here by a process that is gone" {
    var buf: Name = undefined;
    for ([_][]const u8{ "horizon-99999999-0.kv", "horizon-99999999-18446744073709551615.kv" }) |name| // not a pid
        try testing.expectEqualStrings(name, abandoned(&buf, name).?);
    for ([_][]const u8{
        "horizon-1-0.kv",          "horizon-0-0.kv",                           "horizon--1-0.kv",           "horizon-+99999999-0.kv",    "horizon-099999999-0.kv", "horizon-99999999-00.kv",
        "horizon-99999999-1_0.kv", "horizon-99999999-18446744073709551616.kv", "horizon-99999999-0-1.kv",   "horizon-99999999-.kv",      "horizon-99999999.kv",    "horizon--.kv",
        "horizon-.kv",             "horizon-kv",                               "horizon-99999999-0.kv.bak", "old-horizon-99999999-0.kv", "horizon-99999999-0",     "",
    }) |name| try testing.expectEqual(null, abandoned(&buf, name));
    var own: Name = undefined;
    try testing.expectEqual(null, abandoned(&buf, next(&own)));
}

test "horizon folder: a clone is refused over another data ID, a file too many, or a count made only once" {
    const Case = struct { ?u32, ?u32, ?[]const u8 };
    for ([_]Case{
        .{ null, null, null }, // a system that counts no files. 3 to 2 below: others may go
        .{ 0, 1, null }, .{ 0, 2, null }, .{ 1, 1, null }, .{ 1, 2, null }, .{ 3, 4, null }, .{ 3, 2, null }, //
        .{ 0, 3, "copied it" },     .{ 1, 3, "copied it" },     .{ 3, 5, "copied it" }, //
        .{ null, 1, "both times" }, .{ null, 3, "both times" }, .{ 1, null, "both times" },
    }) |case| {
        const was: Data = .{ .id = 7, .files = case[0] };
        const why = was.against(.{ .id = 7, .files = case[1] });
        if (case[2]) |words| try testing.expect(std.mem.indexOf(u8, why.?, words) != null) else try testing.expectEqual(null, why);
        try testing.expect(std.mem.startsWith(u8, was.against(.{ .id = 8, .files = case[1] }).?, "another file"));
    }
}

test "horizon folder: a system without the count gives the data ID alone, and a look that failed gives nothing" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = tmp.dir.handle;
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "f", .data = "rows" });
    const known = Data.at(dir, "f").?;
    const unknown = Data.ID | 1 << 31; // no system has the second
    try testing.expectError(error.Unsupported, Data.ask(dir, "f", unknown));
    try testing.expectEqual(Data{ .id = known.id, .files = null }, Data.most(dir, "f", unknown).?);
    for ([_][:0]const u8{ "missing", "" }, [_]c_int{ dir, -1 }) |name, at| {
        try testing.expectError(error.Failed, Data.ask(at, name, Data.ID));
        try testing.expectEqual(null, Data.at(at, name));
    }
}

/// For tests: `data` as `name` in `dir`: somebody's `own`, `left` by a server, then changed, or badly marked.
pub fn plant(dir: std.Io.Dir, name: []const u8, data: []const u8, how: enum { own, left, rewritten, longer, emptied, short, long }) !void {
    const io = testing.io;
    const f = try dir.createFile(io, name, .{ .read = true });
    defer f.close(io);
    const part = if (how == .longer) data[0 .. data.len - 1] else data;
    try f.writePositionalAll(io, part, 0);
    const bad: ?usize = switch (how) {
        .own => return,
        .short => @sizeOf(Mark) - 1,
        .long => @sizeOf(Mark) + 1,
        else => null,
    };
    if (bad) |size| return testing.expectEqual(@as(c_int, 0), fsetxattr(f.handle, MARK, &@as([64]u8, @splat(7)), size, 0, 0));
    try testing.expect(mark(f.handle));
    const was = Mark.of(f.handle).?;
    switch (how) {
        .rewritten => while (std.meta.eql(was, Mark.of(f.handle).?)) try f.writePositionalAll(io, data, 0), // time
        .longer => {
            try f.writePositionalAll(io, data[part.len..], part.len);
            const back: c.timespec = .{ .sec = was.sec, .nsec = was.nsec };
            try testing.expectEqual(@as(c_int, 0), c.futimens(f.handle, &.{ back, back })); // length alone differs
        },
        .emptied => try testing.expect(empty(f.handle)),
        else => {},
    }
}

fn expectText(dir: std.Io.Dir, name: []const u8, text: []const u8) !void {
    var buf: [16]u8 = undefined;
    try testing.expectEqualStrings(text, try dir.readFile(testing.io, name, &buf));
}

test "horizon folder: a start deletes what servers that are gone left, and leaves every other file as it was" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const level = quiet();
    defer testing.log_level = level;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var own: Name = undefined;
    const marked = [_][]const u8{ next(&own), "horizon-1-0.kv", "horizon-99999999-00.kv", "horizon-99999999-2.kv.bak", "notes.txt", "linked.txt" };
    for (marked) |name| try plant(tmp.dir, name, "stays", .left); // of running servers, or under other names
    try plant(tmp.dir, "horizon-99999999-1.kv", "stays", .own);
    try plant(tmp.dir, "horizon-99999999-2.kv", "stays", .short);
    try plant(tmp.dir, "horizon-99999999-3.kv", "stays", .long);
    try plant(tmp.dir, "horizon-99999999-9.kv", "stays", .rewritten);
    try plant(tmp.dir, "horizon-99999999-10.kv", "stays", .longer);
    try plant(tmp.dir, "horizon-99999999-11.kv", "rows", .emptied);
    try plant(tmp.dir, "plain.txt", "stays", .own);
    try tmp.dir.hardLink("linked.txt", tmp.dir, "horizon-99999999-4.kv", io, .{});
    try tmp.dir.hardLink("plain.txt", tmp.dir, "horizon-99999999-5.kv", io, .{});
    try tmp.dir.symLink(io, "notes.txt", "horizon-99999999-6.kv", .{});
    try tmp.dir.createDir(io, "horizon-99999999-7.kv", .default_dir);
    const mkfifoat = @extern(*const fn (c_int, [*:0]const u8, c.mode_t) callconv(.c) c_int, .{ .name = "mkfifoat" });
    try testing.expectEqual(@as(c_int, 0), mkfifoat(tmp.dir.handle, "horizon-99999999-8.kv", 0o600)); // no writer
    const others = marked.len + 1 + 10;
    for (100..400) |n| {
        var buf: Name = undefined;
        try plant(tmp.dir, print(&buf, 99999999, n), "rows", .left);
    }
    sweep(testing.allocator, io, tmp.dir.handle);
    for (marked ++ [_][]const u8{"plain.txt"}) |name| try expectText(tmp.dir, name, "stays");
    for ([_]u64{ 1, 2, 3, 4, 5, 6, 9, 10 }) |n| {
        var buf: Name = undefined;
        try expectText(tmp.dir, print(&buf, 99999999, n), "stays");
    }
    var left: usize = 0;
    var it = tmp.dir.iterate();
    while (try it.next(io)) |_| left += 1;
    try testing.expectEqual(others, left);
    for ([_][2][]const u8{ .{ "horizon-99999999-1.kv", "no server's mark" }, .{ "horizon-99999999-2.kv", "no server's mark" }, .{ "horizon-99999999-3.kv", "no server's mark" }, .{ "horizon-99999999-4.kv", "with one name" }, .{ "horizon-99999999-6.kv", "can't be opened" }, .{ "horizon-99999999-7.kv", "no file of this user's own" }, .{ "horizon-99999999-9.kv", "changed after" }, .{ "horizon-99999999-10.kv", "changed after" } }) |case| {
        const why = leave(tmp.dir.handle, try std.fmt.bufPrintSentinel(&own, "{s}", .{case[0]}, 0)).?;
        try testing.expect(std.mem.indexOf(u8, why, case[1]) != null);
    }
    try expectSaid(&.{ "horizon-99999999-", "stays in the folder", "may hold attention keys and values" });
}

test "horizon folder: a start never writes to a file it can't delete" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    if (c.geteuid() == 0) return error.SkipZigTest; // root deletes from a folder it may not write in
    const level = quiet();
    defer testing.log_level = level;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var outside = testing.tmpDir(.{});
    defer outside.cleanup();
    try plant(outside.dir, "notes.txt", "stays", .left);
    try outside.dir.hardLink("notes.txt", tmp.dir, "horizon-99999999-0.kv", io, .{});
    try plant(tmp.dir, "horizon-99999999-1.kv", "rows", .left);
    const dir = tmp.dir.handle;
    try testing.expectEqual(@as(c_int, 0), c.fchmod(dir, 0o500));
    defer _ = c.fchmod(dir, 0o700);
    sweep(testing.allocator, io, dir);
    try testing.expectEqualStrings("ACCES", leave(dir, "horizon-99999999-1.kv").?);
    try expectText(tmp.dir, "horizon-99999999-1.kv", "rows");
    try expectText(outside.dir, "notes.txt", "stays");
    try testing.expectEqual(@as(c_int, 0), c.fchmod(dir, 0o700));
    sweep(testing.allocator, io, dir);
    try testing.expectError(error.FileNotFound, tmp.dir.access(io, "horizon-99999999-1.kv", .{}));
    try expectText(outside.dir, "notes.txt", "stays");
}

test "horizon folder: a new file whose name can't be deleted is refused" {
    if (c.geteuid() == 0) return error.SkipZigTest;
    const level = quiet();
    defer testing.log_level = level;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true }); // open for reading: Linux changes the mode of no other handle
    defer tmp.cleanup();
    const name = "horizon-99999999-0.kv";
    const dir = tmp.dir.handle;
    const f = try tmp.dir.createFile(io, name, .{ .read = true });
    defer f.close(io);
    try f.writePositionalAll(io, "rows", 0);
    try testing.expectEqual(@as(c_int, 0), c.fchmod(dir, 0o500));
    defer _ = c.fchmod(dir, 0o700);
    try testing.expectError(error.HorizonUnlink, unname(dir, name, f.handle));
    try expectSaid(&.{ name, "could not be deleted (ACCES)", "holds no attention keys or values" });
    try expectText(tmp.dir, name, "rows");
    try testing.expectEqual(@as(c_int, 0), c.fchmod(dir, 0o700));
    try unname(dir, name, f.handle);
    try unname(dir, name, f.handle); // already gone
    try testing.expectError(error.FileNotFound, tmp.dir.access(io, name, .{}));
    try testing.expectError(error.HorizonUnlink, unname(dir, name, -1)); // a missing name alone is no proof
}

test "horizon folder: a new file moved or linked away from its name is refused, and what has the name stays" {
    const level = quiet();
    defer testing.log_level = level;
    const io = testing.io;
    for ([_]enum { moved, replaced, linked }{ .moved, .replaced, .linked }) |how| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const name = "horizon-99999999-0.kv";
        const f = try tmp.dir.createFile(io, name, .{ .read = true });
        defer f.close(io);
        try f.writePositionalAll(io, "rows", 0);
        if (how == .linked) try tmp.dir.hardLink(name, tmp.dir, "moved", io, .{}) else try tmp.dir.rename(name, tmp.dir, "moved", io);
        if (how == .replaced) try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "another's" });
        try testing.expectError(error.HorizonUnlink, unname(tmp.dir.handle, name, f.handle));
        try expectSaid(&.{ name, "it was moved or has another name" });
        try expectText(tmp.dir, "moved", "rows");
        if (how == .replaced) try expectText(tmp.dir, name, "another's") else try testing.expectError(error.FileNotFound, tmp.dir.access(io, name, .{}));
    }
}

test "horizon folder: one that others may write in, or of another user, is not private" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_]c.mode_t{ 0o700, 0o750, 0o755 }) |mode| {
        try testing.expectEqual(@as(c_int, 0), c.fchmod(tmp.dir.handle, mode));
        try testing.expect(private(tmp.dir.handle));
    }
    for ([_]c.mode_t{ 0o720, 0o702, 0o777, 0o1777 }) |mode| {
        try testing.expectEqual(@as(c_int, 0), c.fchmod(tmp.dir.handle, mode));
        try testing.expect(!private(tmp.dir.handle));
    }
    if (c.geteuid() == 0) return;
    const top = c.open("/", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(c.mode_t, 0));
    defer _ = c.close(top);
    try testing.expect(top >= 0 and !private(top));
}
