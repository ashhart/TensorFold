//! What a Mac family's load may hold: weights, scratch and every stream's caches under a limit below the panic line.
const std = @import("std");

/// The default share of RAM: past about 80% wired, macOS stalls until its watchdog restarts the Mac.
pub const default_share = 0.75;
/// Kept free inside the limit for the command buffers, the keepalive and the host.
pub const margin: u64 = 2 << 30;

/// The limit: `ram` times the share, or `text`'s GB capped at the GPU's working set; more GB than `ram` is refused.
pub fn limit(ram: u64, working_set: u64, text: ?[]const u8) error{BadLoadLimit}!u64 {
    const t = std.mem.trim(u8, text orelse "", " \t");
    if (t.len == 0) return @intFromFloat(@as(f64, @floatFromInt(ram)) * default_share);
    const gb = std.fmt.parseFloat(f64, t) catch return error.BadLoadLimit;
    // compared as floats, so a value at or past 2^64 never reaches @intFromFloat
    const bytes = gb * 1e9;
    if (!std.math.isFinite(gb) or gb <= 0 or !std.math.isFinite(bytes) or bytes >= 0x1p64 or
        bytes > @as(f64, @floatFromInt(ram))) return error.BadLoadLimit;
    return @min(@as(u64, @intFromFloat(bytes)), @min(ram, working_set));
}

/// Bytes for caches: `most` less what stays resident and `keep`.
pub fn cachesFrom(most: u64, resident: u64, keep: u64) u64 {
    const needed = resident +| keep;
    return if (most > needed) most - needed else 0;
}

/// The limit: `ram` times the share, or `text`'s GB capped at `@min(ram, working_set)` without refusing huge values.
pub fn limitCapped(ram: u64, working_set: u64, text: ?[]const u8) error{BadLoadLimit}!u64 {
    const t = std.mem.trim(u8, text orelse "", " \t");
    if (t.len == 0) return @intFromFloat(@as(f64, @floatFromInt(ram)) * default_share);
    const gb = std.fmt.parseFloat(f64, t) catch return error.BadLoadLimit;
    if (!std.math.isFinite(gb) or gb <= 0) return error.BadLoadLimit;
    const cap = @min(ram, working_set);
    const bytes = gb * 1e9; // compared as a float first: a huge limit would overflow the integer
    return if (bytes >= @as(f64, @floatFromInt(cap))) cap else @intFromFloat(bytes);
}

/// Bytes for caches: the limit less what stays resident and the margin.
pub fn caches(ram: u64, working_set: u64, text: ?[]const u8, resident: u64) error{BadLoadLimit}!u64 {
    return cachesFrom(try limit(ram, working_set, text), resident, margin);
}

/// One budget for every cache a load holds: each stream's, the drafter's slots (taken or kept) and their growth copies.
pub const Ledger = struct {
    limit: u64,
    held: u64 = 0,

    pub fn fits(l: *const Ledger, bytes: u64) bool {
        return bytes <= l.limit and l.held <= l.limit - bytes;
    }

    pub fn take(l: *Ledger, bytes: u64) void {
        std.debug.assert(l.fits(bytes));
        l.held += bytes;
    }

    pub fn give(l: *Ledger, bytes: u64) void {
        l.held -= bytes;
    }

    pub fn left(l: *const Ledger) u64 {
        return l.limit - l.held;
    }
};

/// A stream's admission inside the limit: peak checked, kept states (and an unfitting restore) trimmed, then made.
pub fn admitStream(l: *Ledger, need: u64, h: anytype) !void {
    var peak = h.growth();
    if (!l.fits(need + peak)) {
        h.shed(need + peak);
        peak = h.growth();
    }
    if (!l.fits(need + peak)) return error.LaneMemory;
    const room = l.left() - need - peak;
    if (h.restoreBytes() > room) h.dropRestore();
    h.trim(room);
    l.take(need);
    errdefer l.give(need);
    try h.prepare();
}

/// The longest context one stream's caches (`cacheBytes(ctx, n)` for `n` tokens) fit in `bytes`, at most `most`.
pub fn longest(ctx: anytype, comptime cacheBytes: anytype, bytes: u64, most: usize) usize {
    if (most == 0 or @as(u64, cacheBytes(ctx, 1)) > bytes) return 0;
    var lo: usize = 1;
    var hi: usize = most;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        if (@as(u64, cacheBytes(ctx, mid)) <= bytes) lo = mid else hi = mid - 1;
    }
    return lo;
}

/// A fake prompt store, drafter slot and allocation recorder: the most the ledger and the kept states held at once.
const Fake = struct {
    const gib: u64 = 1 << 30;
    l: *Ledger,
    kept: u64, // kept prompt states but the restore entry
    restore: u64, // the entry this stream resumes from (0: none)
    old: u64, // the drafter slot's cache before it grows
    grown: u64, // its cache after
    copy: u64, // the old state's copy while it moves
    fail: bool = false,
    peak: u64 = 0,

    fn note(f: *Fake) void {
        f.peak = @max(f.peak, f.l.held + f.kept + f.restore);
    }
    fn growth(f: *Fake) u64 {
        return f.grown + f.copy;
    }
    fn shed(_: *Fake, _: u64) void {}
    fn restoreBytes(f: *Fake) u64 {
        return f.restore;
    }
    fn dropRestore(f: *Fake) void {
        f.restore = 0;
    }
    fn trim(f: *Fake, bytes: u64) void {
        f.kept = @min(f.kept, bytes -| f.restore);
        f.note();
    }
    fn prepare(f: *Fake) !void {
        f.l.take(f.grown);
        f.note();
        if (f.fail) {
            f.l.give(f.grown);
            return error.OutOfMemory;
        }
        f.l.take(f.copy);
        f.note();
        f.l.give(f.copy);
        f.l.give(f.old);
    }
};

test "load budget: admission trims kept prompt states before it allocates, so its peak stays inside the budget" {
    const g = Fake.gib;
    // 8 GiB, slot 1 and kept states 3 held; allocating the stream's 3 + 2.5 before the trim would reach 9.5 GiB
    var l: Ledger = .{ .limit = 8 * g };
    l.take(g);
    var f: Fake = .{ .l = &l, .kept = 2 * g, .restore = g, .old = g, .grown = 2 * g, .copy = g / 2 };
    try admitStream(&l, 3 * g, &f);
    try std.testing.expect(f.peak <= l.limit);
    try std.testing.expectEqual(g, f.restore); // the protected entry stayed
    try std.testing.expectEqual(5 * g, l.held); // the stream's 3 and the grown slot's 2
    // a restore entry that cannot stay beside the stream's peak is dropped, not kept past the budget
    var l2: Ledger = .{ .limit = 8 * g };
    l2.take(g);
    var f2: Fake = .{ .l = &l2, .kept = g, .restore = 2 * g, .old = g, .grown = 2 * g, .copy = g / 2 };
    try admitStream(&l2, 3 * g, &f2);
    try std.testing.expect(f2.peak <= l2.limit);
    try std.testing.expectEqual(@as(u64, 0), f2.restore);
}

test "load budget: a failed drafter growth gives every byte back, and its peak stays inside the budget" {
    const g = Fake.gib;
    var l: Ledger = .{ .limit = 8 * g };
    l.take(g);
    var f: Fake = .{ .l = &l, .kept = 2 * g, .restore = g, .old = g, .grown = 2 * g, .copy = g / 2, .fail = true };
    try std.testing.expectError(error.OutOfMemory, admitStream(&l, 3 * g, &f));
    try std.testing.expect(f.peak <= l.limit);
    try std.testing.expectEqual(g, l.held); // the stream's caches and the growth given back; the old slot still held
    // a peak that cannot fit at all waits before anything is trimmed or made
    var f2: Fake = .{ .l = &l, .kept = 2 * g, .restore = g, .old = g, .grown = 6 * g, .copy = g };
    try std.testing.expectError(error.LaneMemory, admitStream(&l, 3 * g, &f2));
    try std.testing.expectEqual(@as(u64, 2 * g), f2.kept);
    try std.testing.expectEqual(@as(u64, 0), f2.peak);
}

test "load budget: a share of RAM less the weights, a set limit capped at the working set, bad or huge text refused" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u64, 192 * gib - 24 * gib - margin), try caches(256 * gib, 240 * gib, null, 24 * gib));
    try std.testing.expectEqual(@as(u64, 0), try caches(256 * gib, 240 * gib, null, 191 * gib));
    try std.testing.expectEqual(@as(u64, 64 * gib - 24 * gib - margin), try caches(256 * gib, 240 * gib, "68.719476736", 24 * gib));
    try std.testing.expectEqual(@as(u64, 240 * gib - 24 * gib - margin), try caches(256 * gib, 240 * gib, "270", 24 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "lots", 24 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "900", 24 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "1e30", 24 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "inf", 24 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "-1", 24 * gib));
}

test "load budget: the longest context is the last whose caches fit" {
    const per = struct {
        fn bytes(row: u64, n: usize) usize {
            return @intCast(row * n);
        }
        fn bytes64(row: u64, n: usize) u64 {
            return row * n;
        }
    };
    try std.testing.expectEqual(@as(usize, 4096), longest(@as(u64, 1024), per.bytes, 4096 * 1024, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), longest(@as(u64, 1024), per.bytes64, 4096 * 1024, 1 << 20));
    try std.testing.expectEqual(@as(usize, 512), longest(@as(u64, 1024), per.bytes, 4096 * 1024, 512));
    try std.testing.expectEqual(@as(usize, 0), longest(@as(u64, 1024), per.bytes, 1000, 512));
    try std.testing.expectEqual(@as(usize, 0), longest(@as(u64, 1024), per.bytes, 4096 * 1024, 0));
}

test "load budget: limit, caches, and Ledger.fits handle u64 boundary and overflow inputs safely" {
    try std.testing.expectError(
        error.BadLoadLimit,
        limit(std.math.maxInt(u64), std.math.maxInt(u64), "18446744073.709551616"),
    );
    try std.testing.expectEqual(@as(u64, 0), try caches(64 << 30, 64 << 30, null, std.math.maxInt(u64)));
    const l: Ledger = .{ .limit = 100, .held = 1 };
    try std.testing.expect(!l.fits(std.math.maxInt(u64)));
}
