//! Shared prefix segments' files: private folders, whole writes, read-only mappings, dead publishers' leftovers.
const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi.zig");
const c = @import("sys").c;

const windows = builtin.os.tag == .windows;
const vm_page = std.heap.page_size_min;
/// A whole file mapped for reading only.
pub const Bytes = []align(vm_page) const u8;
pub const Error = error{ SharedPlatform, SharedFolder, SharedNotPrivate, SharedLock, SharedFile, SharedFull, SharedMap };
/// Room for the longest name below and its closing zero.
pub const Name = [48]u8;

/// The one folder in which both the lock and each identity's folder live; the caller closes it.
pub fn root(path: [:0]const u8) Error!c_int {
    if (windows) return error.SharedPlatform;
    return step(c.AT.FDCWD, path);
}

/// The folder of one identity under `top`, made if it is missing; the caller closes it.
pub fn folder(top: c_int, identity: *const abi.Name) Error!c_int {
    if (windows) return error.SharedPlatform;
    var buf: [17]u8 = undefined;
    return step(top, std.fmt.bufPrintSentinel(&buf, "{s}", .{std.fmt.bytesToHex(identity[0..8].*, .lower)}, 0) catch unreachable);
}

/// Opens a folder, made private if it is missing. One that is a link, another user's or open to others is refused.
fn step(at: c_int, name: [:0]const u8) Error!c_int {
    const rc = c.mkdirat(at, name, 0o700);
    if (rc != 0 and c.errno(rc) != .EXIST) return error.SharedFolder;
    const fd = c.openat(at, name, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd < 0) return error.SharedFolder;
    errdefer _ = c.close(fd);
    _ = try private(fd, 0o040000, 0o077);
    return fd;
}

/// The length of an open file of type `kind` that this user owns and whose mode has none of the bits `without`.
fn private(fd: c_int, kind: u32, without: u32) Error!u64 {
    if (builtin.os.tag == .linux) {
        var sx: std.os.linux.Statx = undefined;
        // 0x1000 is AT_EMPTY_PATH: the open file itself
        if (c.statx(fd, "", 0x1000, .{ .TYPE = true, .MODE = true, .UID = true, .SIZE = true }, &sx) != 0) return error.SharedFile;
        return owned(sx.mode, sx.uid, kind, without, sx.size);
    }
    var st: c.Stat = undefined;
    if (c.fstat(fd, &st) != 0 or st.size < 0) return error.SharedFile;
    return owned(st.mode, st.uid, kind, without, @intCast(st.size));
}

fn owned(mode: u32, uid: u32, kind: u32, without: u32, size: u64) Error!u64 {
    if (mode & 0o170000 != kind or mode & without != 0 or uid != c.geteuid()) return error.SharedNotPrivate;
    return size;
}

/// Takes an open file's lock, trying `tries` times a millisecond apart: false while someone else holds it.
pub fn lock(fd: c_int, tries: usize) Error!bool {
    if (windows) return error.SharedPlatform;
    var left = tries;
    while (left > 0) {
        const rc = c.flock(fd, c.LOCK.EX | c.LOCK.NB);
        if (rc == 0) return true;
        const why = c.errno(rc);
        if (why == .INTR) continue;
        if (why != .AGAIN) return error.SharedLock;
        left -= 1;
        if (left > 0) _ = c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
    }
    return false;
}

/// A random number that is not 0: a segment's owner.
pub fn draw() Error!u64 {
    if (windows) return error.SharedPlatform;
    const fd = c.open("/dev/urandom", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd < 0) return error.SharedFile;
    defer _ = c.close(fd);
    var n: u64 = 0;
    if (c.read(fd, std.mem.asBytes(&n), 8) != 8 or n == 0) return error.SharedFile;
    return n;
}

pub fn indexName(buf: *Name, owner: u64) [:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "{x:0>16}.idx", .{owner}, 0) catch unreachable;
}

pub fn extentName(buf: *Name, owner: u64, serial: u64) [:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "{x:0>16}.{x:0>16}.ext", .{ owner, serial }, 0) catch unreachable;
}

/// The name a file has while it is written; no reader looks for one.
pub fn partName(buf: *Name, whole: [:0]const u8) [:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "{s}.part", .{whole}, 0) catch unreachable;
}

pub const File = struct { owner: u64, index: bool };

/// Whose file a name says it is, and whether it is a finished index; null for any other name.
pub fn parse(name: []const u8) ?File {
    const whole = if (std.mem.endsWith(u8, name, ".part")) name[0 .. name.len - 5] else name;
    if (whole.len == 20 and std.mem.endsWith(u8, whole, ".idx")) {
        return .{ .owner = number(whole[0..16]) orelse return null, .index = whole.len == name.len };
    }
    if (whole.len != 37 or whole[16] != '.' or !std.mem.endsWith(u8, whole, ".ext")) return null;
    _ = number(whole[17..33]) orelse return null;
    return .{ .owner = number(whole[0..16]) orelse return null, .index = false };
}

fn number(text: *const [16]u8) ?u64 {
    for (text) |ch| if (!std.ascii.isDigit(ch) and !(ch >= 'a' and ch <= 'f')) return null;
    return std.fmt.parseInt(u64, text, 16) catch null;
}

pub fn create(dir: c_int, name: [:0]const u8) Error!c_int {
    if (windows) return error.SharedPlatform;
    const fd = c.openat(dir, name, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0o600));
    if (fd < 0) return if (c.errno(fd) == .NOSPC) error.SharedFull else error.SharedFile;
    return fd;
}

/// Writes through the file, not a mapping: on a full mount this call fails, and no store kills the process.
pub fn write(fd: c_int, bytes: []const u8, at: u64) Error!void {
    if (windows) return error.SharedPlatform;
    var done: usize = 0;
    while (done < bytes.len) {
        const n = c.pwrite(fd, bytes[done..].ptr, bytes.len - done, @intCast(at + done));
        if (n > 0) {
            done += @intCast(n);
            continue;
        }
        const why = if (n < 0) c.errno(n) else .IO;
        if (why == .INTR) continue;
        return if (why == .NOSPC) error.SharedFull else error.SharedFile;
    }
}

/// Gives a whole file its name. `sealed` drops its owner's right to write too: an extent never changes again.
pub fn finish(dir: c_int, fd: c_int, part: [:0]const u8, whole: [:0]const u8, sealed: bool) Error!void {
    if (windows) return error.SharedPlatform;
    if (sealed and c.fchmod(fd, 0o400) != 0) return error.SharedFile;
    if (c.renameat(dir, part, dir, whole) != 0) return error.SharedFile;
}

pub fn remove(dir: c_int, name: [:0]const u8) void {
    if (!windows) _ = c.unlinkat(dir, name, 0);
}

pub fn close(fd: c_int) void {
    _ = c.close(fd);
}

/// A finished file mapped for reading, or null for none by that name. `sealed`: its owner may not write it either.
pub fn map(dir: c_int, name: [:0]const u8, sealed: bool) Error!?Bytes {
    if (windows) return error.SharedPlatform;
    const fd = c.openat(dir, name, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd < 0) return if (c.errno(fd) == .NOENT) null else error.SharedFile;
    defer _ = c.close(fd);
    const size = try private(fd, 0o100000, if (sealed) 0o277 else 0o077);
    if (size == 0 or size > abi.most_extent) return error.SharedFile;
    return std.posix.mmap(null, @intCast(size), .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0) catch return error.SharedMap;
}

/// The publisher's own index, already written whole, mapped for its stores.
pub fn mapOwn(fd: c_int, size: u64) Error![]align(vm_page) u8 {
    if (windows) return error.SharedPlatform;
    return std.posix.mmap(null, @intCast(size), .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0) catch return error.SharedMap;
}

pub fn unmap(bytes: Bytes) void {
    if (!windows) std.posix.munmap(bytes);
}

/// Calls `each` with every name in a folder. Its own descriptor keeps one listing's place apart from another's.
pub fn list(dir: c_int, ctx: anytype, comptime each: fn (@TypeOf(ctx), [:0]const u8) void) Error!void {
    if (windows) return error.SharedPlatform;
    const fd = c.openat(dir, ".", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd < 0) return error.SharedFolder;
    const d = c.fdopendir(fd) orelse {
        _ = c.close(fd);
        return error.SharedFolder;
    };
    defer _ = c.closedir(d);
    while (c.readdir(d)) |ent| each(ctx, std.mem.span(@as([*:0]const u8, @ptrCast(&ent.name))));
}

/// Removes what dead publishers left under `top`, in every identity's folder. Call it with `top` locked.
pub fn sweep(top: c_int) Error!void {
    try list(top, top, sweepFolder);
}

fn sweepFolder(top: c_int, name: [:0]const u8) void {
    if (windows) return;
    if (name.len != 16 or number(name[0..16]) == null) return;
    const dir = c.openat(top, name, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (dir < 0) return;
    defer _ = c.close(dir);
    var s: Sweep = .{ .dir = dir };
    list(dir, &s, Sweep.one) catch return;
}

const Sweep = struct {
    dir: c_int,
    owner: u64 = 0,
    live: bool = false,

    fn one(s: *Sweep, name: [:0]const u8) void {
        const f = parse(name) orelse return;
        if (f.owner != s.owner) s.* = .{ .dir = s.dir, .owner = f.owner, .live = alive(s.dir, f.owner) };
        if (!s.live) remove(s.dir, name);
    }
};

/// A publisher holds its index's lock while it runs, and the kernel frees it at death. In doubt it is alive.
fn alive(dir: c_int, owner: u64) bool {
    if (windows) return true;
    var buf: Name = undefined;
    const fd = c.openat(dir, indexName(&buf, owner), .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true }, @as(c.mode_t, 0));
    if (fd < 0) return c.errno(fd) != .NOENT;
    defer _ = c.close(fd);
    return !(lock(fd, 1) catch return true);
}

test "shm prefix: only names this library writes are taken for its files" {
    var a: Name = undefined;
    var b: Name = undefined;
    const index = indexName(&a, 0xab);
    try std.testing.expectEqualStrings("00000000000000ab.idx", index);
    try std.testing.expectEqual(File{ .owner = 0xab, .index = true }, parse(index).?);
    try std.testing.expectEqual(File{ .owner = 0xab, .index = false }, parse(partName(&b, index)).?);
    const extent = extentName(&a, std.math.maxInt(u64), 7);
    try std.testing.expectEqualStrings("ffffffffffffffff.0000000000000007.ext", extent);
    try std.testing.expectEqual(File{ .owner = std.math.maxInt(u64), .index = false }, parse(extent).?);
    try std.testing.expectEqual(@as(usize, 42), partName(&b, extent).len);
    for ([_][]const u8{ "", ".part", "x.idx", "00000000000000AB.idx", "00000000000000ab.idx.old", "00000000000000ab.0000000000000007", "00000000000000ab-0000000000000007.ext", "00000000000000ab.000000000000000g.ext" }) |name| {
        try std.testing.expectEqual(@as(?File, null), parse(name));
    }
}
