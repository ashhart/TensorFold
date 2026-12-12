//! Age expiry and disk accounting helpers for rows_store.Rows.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const dirs = @import("lanes").learned_dirs;
const store = @import("rows_store.zig");

/// Whether the engine's idle turn owes a sweep, independent of pending writer work.
pub fn due(r: *const store.Rows) bool {
    if (r.max_age_s == 0) return false;
    const tick = clockSeconds(platform.c.CLOCK.MONOTONIC) orelse return false;
    return tick >= r.next_expiry;
}

/// Forget this build's states older than --spill-max-age.
pub fn expire(r: *store.Rows, force: bool) void {
    if (r.max_age_s == 0) return;
    const tick = clockSeconds(platform.c.CLOCK.MONOTONIC) orelse {
        warnClock(r, "imprint: monotonic clock unavailable, skipping age expiry");
        return;
    };
    if (!force and tick < r.next_expiry) return;
    r.next_expiry = tick +| 60;
    const now = wallSeconds() orelse {
        warnClock(r, "imprint: wall clock unavailable, skipping age expiry");
        return;
    };
    expireAt(r, now);
}

/// Sweep states against the sampled wall clock.
pub fn expireAt(r: *store.Rows, now: i64) void {
    if (now < 0 or @as(u64, @intCast(now)) < r.max_age_s) {
        warnClock(r, "imprint: wall clock too close to the epoch, skipping age expiry");
        return;
    }
    const limit = now - @as(i64, @intCast(r.max_age_s));
    var gone: usize = 0;
    var i: usize = r.states.items.len;
    while (i > 0) {
        i -= 1;
        const written = r.states.items[i].written_s orelse continue;
        if (written > now) {
            warnClock(r, "imprint: future timestamp, keeping state during age expiry");
            continue;
        }
        if (written >= limit) continue;
        r.remove(i);
        gone += 1;
    }
    if (gone > 0) pc.note("imprint: {d} states past --spill-max-age forgotten", .{gone});
}

fn warnClock(r: *store.Rows, comptime message: []const u8) void {
    if (r.expiry_clock_warned) return;
    pc.note(message, .{});
    r.expiry_clock_warned = true;
}

fn clockSeconds(clock: @TypeOf(platform.c.CLOCK.REALTIME)) ?i64 {
    var t: platform.c.timespec = undefined;
    if (platform.c.clock_gettime(clock, &t) != 0 or t.sec < 0) return null;
    return @intCast(t.sec);
}

/// Wall clock, whole seconds since the epoch (null when it cannot be read).
pub fn wallSeconds() ?i64 {
    return clockSeconds(platform.c.CLOCK.REALTIME);
}

/// A file's (or with `dir`, a directory's) modification time in wall seconds; null when it cannot be read.
pub fn modified(p: [:0]const u8, dir: bool) ?i64 {
    return modifiedAt(platform.c.AT.FDCWD, p.ptr, dir);
}
/// `modified` for a name under an open directory.
pub fn modifiedAt(at: c_int, p: [*:0]const u8, dir: bool) ?i64 {
    const fd = platform.c.openat(at, p, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .DIRECTORY = dir, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = platform.c.close(fd);
    if (@import("builtin").os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        if (platform.c.statx(fd, "", linux.AT.EMPTY_PATH, .{ .MTIME = true }, &sx) != 0 or !sx.mask.MTIME) return null;
        return sx.mtime.sec;
    }
    var st: platform.c.Stat = undefined;
    if (platform.c.fstat(fd, &st) != 0) return null;
    return @intCast(st.mtime().sec);
}

/// Bytes `room(bytes)` would remove to stay under the cap (0: none).
pub fn overCap(r: *const store.Rows, bytes: u64) u64 {
    const others = if (r.reclaim_others) dirs.totalOthersAt(r.root_fd, r.dir) catch return 0 else 0;
    return (others +| r.held() +| bytes) -| r.cap;
}

/// Whole days since the epoch.
pub fn dayNow() u64 {
    var t: platform.c.timespec = undefined;
    if (platform.c.clock_gettime(platform.c.CLOCK.REALTIME, &t) != 0 or t.sec < 0) return 0;
    return @intCast(@divTrunc(t.sec, 86400));
}

pub fn makePath(gpa: std.mem.Allocator, dir: [:0]const u8) !void {
    const tmp = try gpa.dupeSentinel(u8, dir, 0);
    defer gpa.free(tmp);
    for (tmp[1..], 1..) |ch, i| if (ch == '/') {
        tmp[i] = 0;
        _ = platform.c.mkdir(tmp.ptr, 0o700);
        tmp[i] = '/';
    };
    const rc = platform.c.mkdir(tmp.ptr, 0o700);
    if (rc != 0 and platform.c.errno(rc) != .EXIST) return error.RowsDir;
}

/// Free other identities' directories under `r.root` for `over` bytes, least recently opened first.
pub fn reclaimOthers(r: *store.Rows, over: u64) ?u64 {
    const Old = struct { id: u64, used: u64 };
    var olds: std.ArrayList(Old) = .empty;
    defer olds.deinit(r.gpa);
    var cursor: ?u64 = null;
    while (dirs.nextAt(r.root_fd, r.dir, cursor) catch null) |id| {
        olds.append(r.gpa, .{ .id = id, .used = dirs.usedAt(r.root_fd, id) catch 0 }) catch return null;
        cursor = id;
    }
    std.mem.sort(Old, olds.items, {}, struct {
        fn older(_: void, x: Old, y: Old) bool {
            return x.used < y.used;
        }
    }.older);
    var left = over;
    for (olds.items) |o| {
        if (left == 0) break;
        const b = r.over.step(u64, dirs.otherBytesAt(r.root_fd, r.dir, o.id), o.id) orelse continue;
        @import("rows_write.zig").fence(r);
        r.over.step(void, dirs.removeOtherAt(r.root_fd, r.dir, o.id), o.id) orelse continue;
        left -|= b;
    }
    return left;
}
