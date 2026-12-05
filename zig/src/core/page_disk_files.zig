//! Checked page and cut files, published atomically; called only by the page tier's I/O worker.
const std = @import("std");
const sys = @import("sys");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");
const dirs = @import("lanes").learned_dirs;
const disk = @import("lanes").learned_disk;
pub const a = std.heap.page_allocator;
pub const magic: u32 = 0x50474431;
pub const Limits = struct { cap: u64, daily: u64, floor: u64, staging: u64 = 1 << 30, reads: u64 = 16 << 30, reclaim_others: bool = false };
pub const Reason = enum { no_page, key_mismatch, budget, corrupt, io };
pub const Data = struct {
    bytes: file.Stage,
    len: usize,
    meta: []u8,
    at: u32,
    pub fn deinit(d: *Data) void {
        a.free(d.bytes);
        a.free(d.meta);
    }
};

pub fn mkdir(path: [:0]const u8) !void {
    if (@import("builtin").os.tag == .windows) return error.PageDiskPlatform;
    var fd = sys.c.open(if (std.fs.path.isAbsolute(path)) "/" else ".", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0));
    if (fd < 0) return error.PageDiskDirectory;
    defer _ = sys.c.close(fd);
    var names = std.mem.tokenizeScalar(u8, path, '/');
    while (names.next()) |name| {
        const component = try a.dupeSentinel(u8, name, 0);
        defer a.free(component);
        const rc = sys.c.mkdirat(fd, component, 0o700);
        if (rc != 0 and sys.c.errno(rc) != .EXIST) return error.PageDiskDirectory;
        const next = sys.c.openat(fd, component, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0));
        if (next < 0) return error.PageDiskDirectory;
        _ = sys.c.close(fd);
        fd = next;
    }
}
pub fn rootLock(root: [:0]const u8) !c_int {
    var buf: [1400]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/page-tier.lock", .{root}, 0);
    const fd = sys.c.open(path, .{ .ACCMODE = .RDWR, .CREAT = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0o600));
    if (fd < 0) return error.PageDiskLock;
    errdefer _ = sys.c.close(fd);
    if (sys.c.flock(fd, sys.c.LOCK.EX) != 0) return error.PageDiskLock;
    return fd;
}
pub fn unlock(fd: c_int) void {
    _ = sys.c.flock(fd, sys.c.LOCK.UN);
    _ = sys.c.close(fd);
}
fn hex(name: []const u8) bool {
    for (name) |ch| if (!std.ascii.isDigit(ch) and !(ch >= 'a' and ch <= 'f')) return false;
    return name.len != 0;
}
fn temporary(name: []const u8) bool {
    if (name.len < 32 + 5 + 1 + 5 or !hex(name[0..32]) or !std.mem.endsWith(u8, name, ".part")) return false;
    const tail = name[32 .. name.len - 5];
    const off: usize = if (std.mem.startsWith(u8, tail, ".pblk.")) 6 else if (std.mem.startsWith(u8, tail, ".pst.")) 5 else return false;
    return tail.len > off and tail.len - off <= 16 and hex(tail[off..]);
}
pub fn prepare(root: [:0]const u8, dir: [:0]const u8) !void {
    try mkdir(dir);
    const lock = try rootLock(root);
    defer unlock(lock);
    const fd = sys.c.open(root, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0));
    if (fd < 0) return error.PageDiskDirectory;
    const d = sys.c.fdopendir(fd) orelse {
        _ = sys.c.close(fd);
        return error.PageDiskDirectory;
    };
    defer _ = sys.c.closedir(d);
    while (sys.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (name.len != 16 or !hex(name)) continue;
        const subfd = sys.c.openat(fd, @ptrCast(&ent.name), .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0));
        if (subfd < 0) return error.PageDiskDirectory;
        const sub = sys.c.fdopendir(subfd) orelse {
            _ = sys.c.close(subfd);
            return error.PageDiskDirectory;
        };
        defer _ = sys.c.closedir(sub);
        while (sys.c.readdir(sub)) |entry| {
            if (entry.type != sys.c.DT.REG or !temporary(std.mem.sliceTo(&entry.name, 0))) continue;
            const rc = sys.c.unlinkat(subfd, @ptrCast(&entry.name), 0);
            if (rc != 0 and sys.c.errno(rc) != .NOENT) return error.PageDiskDirectory;
        }
    }
}
pub fn read(dir: []const u8, name: chain.Name, kind: file.Kind, page: u32, max: u64) !Data {
    var path: [1400]u8 = undefined;
    const p = try file.path(&path, dir, &chain.hex(name), if (kind == .block) ".pblk" else ".pst", false);
    const probe = sys.c.open(p, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0));
    if (probe < 0) return if (sys.c.errno(probe) == .NOENT) error.NoPage else error.PageDiskRead;
    _ = sys.c.close(probe);
    var o = file.open(p, kind, null) catch return error.Corrupt;
    defer o.close();
    if (!std.mem.eql(u8, &name, &o.trailer.name) or o.trailer.block != page or o.trailer.flags != magic) return error.KeyMismatch;
    if (o.trailer.payload > max or o.trailer.meta > max - o.trailer.payload) return error.Budget;
    const bytes = try file.stage(a, o.trailer.payload);
    errdefer a.free(bytes);
    const data = file.payload(&o, bytes) catch return error.Corrupt;
    const meta = file.meta(&o, a) catch return error.Corrupt;
    return .{ .bytes = bytes, .len = data.len, .meta = meta, .at = o.trailer.at };
}
pub fn reason(err: anyerror) Reason {
    return switch (err) {
        error.NoPage => .no_page,
        error.KeyMismatch => .key_mismatch,
        error.Budget => .budget,
        error.Corrupt, error.RowsRead, error.RowsHash => .corrupt,
        else => .io,
    };
}
const Day = extern struct { day: u64, bytes: u64 };
fn day() u64 {
    var t: sys.c.timespec = undefined;
    if (sys.c.clock_gettime(sys.c.CLOCK.REALTIME, &t) != 0 or t.sec < 0) return 0;
    return @as(u64, @intCast(t.sec)) / 86400;
}

pub fn write(root: [:0]const u8, dir: [:0]const u8, limits: Limits, name: chain.Name, kind: file.Kind, page: u32, at: u32, payload: []const u8, meta: []const u8, nonce: u64) !void {
    if (@import("builtin").os.tag == .windows) return error.PageDiskPlatform;
    // The root lock also protects the shared daily counter and cap across page-tier processes.
    var path: [1400]u8 = undefined;
    const fd = try rootLock(root);
    defer unlock(fd);
    if (read(dir, name, kind, page, payload.len + meta.len)) |old_| {
        var old = old_;
        defer old.deinit();
        if (old.len == payload.len and old.at == at and std.mem.eql(u8, old.bytes[0..old.len], payload) and std.mem.eql(u8, old.meta, meta)) return;
    } else |_| {}
    const needed = try std.math.add(u64, payload.len + meta.len, @sizeOf(file.Trailer));
    // --learn-gib counts the identity's own directory; --learn-reclaim-others counts every identity under the root.
    const on_disk = if (limits.reclaim_others) try dirs.total(root) else try dirs.bytes(dir);
    if (needed > limits.cap -| on_disk) return error.Budget;
    var admission: disk.Admission = .{ .floor = limits.floor };
    if (admission.reserve(dir, needed) != .ready) return error.Budget;
    const used_path = try std.fmt.bufPrintSentinel(&path, "{s}/written", .{root}, 0);
    const used_fd = sys.c.open(used_path, .{ .ACCMODE = .RDWR, .CREAT = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(sys.c.mode_t, 0o600));
    if (used_fd < 0) return error.PageDiskBudget;
    defer _ = sys.c.close(used_fd);
    var used: Day = .{ .day = day(), .bytes = 0 };
    var previous: Day = undefined;
    const size = sys.c.lseek(used_fd, 0, sys.c.SEEK.END);
    if (size != 0) {
        if (size != @sizeOf(Day) or sys.c.pread(used_fd, std.mem.asBytes(&previous), @sizeOf(Day), 0) != @sizeOf(Day) or previous.day > used.day) return error.Budget;
        if (previous.day == used.day) used = previous;
    }
    if (needed > limits.daily -| used.bytes) return error.Budget;
    // Charge before publication: a failed/torn write may consume budget, never grant extra writes.
    used.bytes += needed;
    if (sys.c.pwrite(used_fd, std.mem.asBytes(&used), @sizeOf(Day), 0) != @sizeOf(Day) or sys.c.fsync(used_fd) != 0) return error.PageDiskBudget;
    var w = try file.Writer.openUnique(dir, &chain.hex(name), if (kind == .block) ".pblk" else ".pst", nonce);
    defer w.abort();
    try w.append(payload);
    _ = try w.finish(.{ .kind = @backingInt(kind), .flags = magic, .name = name, .payload = 0, .payload_hash = 0, .block = page, .at = at }, &.{meta}, true);
}
