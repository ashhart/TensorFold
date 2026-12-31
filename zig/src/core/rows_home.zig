//! A store's marks: the root's clock, its directory's `used` recency, and its `home-<id>` token at the root.
const std = @import("std");
const platform = @import("sys");
const Rows = @import("rows_store.zig").Rows;

/// The root's clock moved on, and the directory's `used` set to it (a sibling's reclaim takes the least recent first).
pub fn stamp(r: *const Rows) void {
    var path_buf: [1100]u8 = undefined;
    const clock_path = std.fmt.bufPrintSentinel(&path_buf, "{s}/clock", .{r.root}, 0) catch return;
    const now = readWord(clock_path) +| 1;
    writeWord(clock_path, now);
    var used: [1100]u8 = undefined;
    writeWord(std.fmt.bufPrintSentinel(&used, "{s}/used", .{r.dir}, 0) catch return, now);
}

/// A stable token in `home-<id>` (preserving an existing valid token so overlapping opens agree); 0 if unwritable.
pub fn claim(r: *const Rows) u64 {
    var buf: [1200]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&buf, "{s}/home-{x:0>16}", .{ r.root, r.keying.identity }, 0) catch return 0;
    const existing = readWord(p);
    if (existing != 0) return existing;
    var h = std.hash.Wyhash.init(0x686f6d65);
    h.update(std.mem.asBytes(&@import("rows_write.zig").nowNs()));
    h.update(std.mem.asBytes(&@intFromPtr(r)));
    h.update(r.dir);
    const token = h.final() | 1;
    publishWord(p, token);
    return readWord(p);
}

/// Whether the root is still the one this server opened (no empty mount point or other volume in its place).
pub fn here(r: *const Rows) bool {
    if (r.home == 0) return @import("rows_file.zig").dirAvailable(r.root);
    var buf: [1200]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&buf, "{s}/home-{x:0>16}", .{ r.root, r.keying.identity }, 0) catch return false;
    return readWord(p) == r.home;
}

pub fn readWord(p: [:0]const u8) u64 {
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return 0;
    defer _ = platform.c.close(fd);
    var w: u64 = 0;
    return if (platform.c.pread(fd, std.mem.asBytes(&w), 8, 0) == 8) w else 0;
}

/// Atomically publishes `w` at `p` without clobbering an existing non-zero token.
pub fn publishWord(p: [:0]const u8, w: u64) void {
    var buf: [1200]u8 = undefined;
    const part = std.fmt.bufPrintSentinel(&buf, "{s}.{x:0>16}.part", .{ p, w }, 0) catch return;
    const fd = platform.c.open(part, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return;
    const wrote = platform.c.write(fd, std.mem.asBytes(&w), 8) == 8;
    _ = platform.c.close(fd);
    defer _ = platform.c.unlink(part);
    if (!wrote) return;
    // Publish without clobbering a concurrent open's token; fall back to rename only if no valid token exists.
    if (platform.c.link(part, p) != 0 and readWord(p) == 0) _ = platform.c.rename(part, p);
}

fn writeWord(p: [:0]const u8, w: u64) void {
    var buf: [1200]u8 = undefined;
    const part = std.fmt.bufPrintSentinel(&buf, "{s}.part", .{p}, 0) catch return;
    const fd = platform.c.open(part, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return;
    defer _ = platform.c.close(fd);
    if (platform.c.write(fd, std.mem.asBytes(&w), 8) == 8) _ = platform.c.rename(part, p) else _ = platform.c.unlink(part);
}

pub const Day = struct { day: u64, bytes: u64 };

/// Bytes written under `r.root` today (UTC day, 0 when none or from an earlier day).
pub fn written(r: *const Rows) Day {
    const today = @import("rows_expiry.zig").dayNow();
    var buf: [1100]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&buf, "{s}/written", .{r.root}, 0) catch return .{ .day = today, .bytes = 0 };
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return .{ .day = today, .bytes = 0 };
    defer _ = platform.c.close(fd);
    var d: Day = undefined;
    if (platform.c.pread(fd, std.mem.asBytes(&d), @sizeOf(Day), 0) != @sizeOf(Day) or d.day != today) return .{ .day = today, .bytes = 0 };
    return d;
}

/// `bytes` written now count against today's budget.
pub fn spent(r: *Rows, bytes: u64) void {
    r.counts.written += bytes;
    r.turn += bytes;
    var d = r.written();
    d.bytes +|= bytes;
    var buf: [1100]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&buf, "{s}/written", .{r.root}, 0) catch return;
    const fd = platform.c.open(p, .{ .ACCMODE = .WRONLY, .CREAT = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return;
    defer _ = platform.c.close(fd);
    _ = platform.c.pwrite(fd, std.mem.asBytes(&d), @sizeOf(Day), 0);
}
