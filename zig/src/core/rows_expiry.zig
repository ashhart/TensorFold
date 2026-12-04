//! Age expiry and cross-build forget helpers for `rows_store.Rows` (--spill-max-age, DELETE /v1/imprint).
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const dirs = @import("lanes").learned_dirs;
const chain = @import("rows_chain.zig");
const store = @import("rows_store.zig");

/// Remove every other build's set under `r.root`, and drop any reads held ahead.
pub fn forgetOthers(r: *store.Rows) u64 {
    var others: u64 = 0;
    var cursor: ?u64 = null;
    while (dirs.next(r.root, r.dir, cursor) catch null) |id| {
        cursor = id;
        others +|= dirs.otherBytes(r.root, r.dir, id) catch 0;
        dirs.removeOther(r.root, r.dir, id) catch {};
    }
    if (r.fetch) |f| f.sweep(r, struct {
        fn none(_: *store.Rows, _: chain.Name) bool {
            return false;
        }
    }.none);
    return others;
}

/// Forget states and other builds' sets older than --spill-max-age (at open or once a minute).
pub fn expire(r: *store.Rows, force: bool) void {
    if (r.max_age_s == 0) return;
    const now = wallSeconds() orelse {
        if (!r.expiry_clock_warned) pc.note("imprint: wall clock unavailable, skipping age expiry", .{});
        r.expiry_clock_warned = true;
        return;
    };
    if (!force and now < r.next_expiry) return;
    r.next_expiry = now +| 60;
    const limit = now - @as(i64, @intCast(@min(r.max_age_s, @as(u64, @intCast(now)))));
    var gone: usize = 0;
    var i: usize = r.states.items.len;
    while (i > 0) {
        i -= 1;
        const written = r.states.items[i].written_s orelse continue;
        if (written >= limit) continue;
        r.remove(i);
        gone += 1;
    }
    var sets: usize = 0;
    var cursor: ?u64 = null;
    while (dirs.next(r.root, r.dir, cursor) catch null) |id| {
        cursor = id;
        var buf: [1100]u8 = undefined;
        const p = std.fmt.bufPrintSentinel(&buf, "{s}/{x:0>16}", .{ r.root, id }, 0) catch continue;
        const mtime = modified(p, true) orelse continue;
        if (mtime >= limit) continue;
        dirs.removeOther(r.root, r.dir, id) catch continue;
        sets += 1;
    }
    if (gone + sets > 0) pc.note("imprint: {d} states and {d} other builds' sets past --spill-max-age forgotten", .{ gone, sets });
}

/// Wall clock, whole seconds since the epoch (null when it cannot be read).
pub fn wallSeconds() ?i64 {
    var t: platform.c.timespec = undefined;
    if (platform.c.clock_gettime(platform.c.CLOCK.REALTIME, &t) != 0 or t.sec < 0) return null;
    return @intCast(t.sec);
}

/// A file's (or with `dir`, a directory's) modification time in wall seconds; null when it cannot be read.
pub fn modified(p: [:0]const u8, dir: bool) ?i64 {
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .DIRECTORY = dir, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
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
    const others = dirs.totalOthers(r.root, r.dir) catch return 0;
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
