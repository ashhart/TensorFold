//! Spill-store safety tests: a state over the cap is refused before anything goes for it; the
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const fake = @import("rows_fake.zig");
const waits = @import("rows_test_wait.zig");
const a = std.testing.allocator;

fn rootFor(tag: []const u8, sync: bool) ![]u8 {
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
    return std.fmt.allocPrint(a, "{s}/tf-neon-s11-{s}-{any}-{d}", .{ tmp, tag, sync, platform.c.getpid() });
}

/// A store over the fake family, two states of `tokens` kept (at 300 and 600) and written.
const Rig = struct {
    f: fake.Fake = .{ .gpa = a },
    s: pc.Store = undefined,
    r: *rows.Rows = undefined,
    root: []u8 = &.{},
    tokens: [1200]u32 = undefined,

    fn open(x: *Rig, tag: []const u8, sync: bool, cap: u64) !void {
        x.root = try rootFor(tag, sync);
        for (&x.tokens, 0..) |*t, i| t.* = @intCast(i + 1);
        x.f.prompt = &x.tokens;
        x.s = pc.Store.init(a, x.f.snapshots(), .{ .lookahead = 1, .min_gap = 1, .min_prompt = 0 }, 1 << 30);
        x.r = try rows.attach(a, &x.s, .{ .root = x.root, .identity = 7, .cap = cap, .daily = 1 << 40, .floor = 0, .lookahead = 1, .spill = .off, .sync_writes = sync });
    }

    fn keep(x: *Rig, at: u32) !void {
        x.f.at = at;
        try std.testing.expect(x.s.keep(&x.tokens, at, null, &.{}, &.{}));
        try waits.published(x.r);
    }

    fn close(x: *Rig) void {
        x.s.deinit(); // the store first: its deinit stops the disk writer (as the other tests defer it)
        x.r.deinit();
        @import("prompt_imprint_test.zig").rmTree(x.root);
        a.free(x.root);
    }
};

fn exists(p: [:0]const u8) bool {
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return false;
    _ = platform.c.close(fd);
    return true;
}

fn noSpace(_: [:0]const u8) ?u64 {
    return 0;
}

test "spill safety: a state over the cap is refused before anything on disk goes for it" {
    for ([_]bool{ true, false }) |sync| {
        var x: Rig = .{};
        try x.open("cap", sync, 1 << 30);
        defer x.close();
        try x.keep(300);
        const before = x.r.states.items.len;
        try std.testing.expect(before >= 1);
        try std.testing.expect(!x.r.room(x.r.cap + 1));
        try std.testing.expectEqual(before, x.r.states.items.len); // nothing evicted for a state that cannot fit
        try std.testing.expectEqual(@as(u64, 0), x.r.counts.evicted);
    }
}

test "spill safety: the free-disk floor refuses a write before the cap evicts a state for it" {
    for ([_]bool{ true, false }) |sync| {
        var x: Rig = .{};
        try x.open("floor", sync, 1 << 30);
        defer x.close();
        try x.keep(300);
        const held = x.r.held();
        const first = x.r.states.items[0].name;
        // a cap the next state can only meet by evicting the first, and no free disk at all
        x.r.cap = held + 1;
        x.r.admission.free = noSpace;
        x.f.at = 900;
        try std.testing.expect(x.s.keep(&x.tokens, 900, null, &.{}, &.{}));
        waits.published(x.r) catch {};
        try std.testing.expectEqual(@as(u64, 0), x.r.counts.evicted);
        var still = false;
        for (x.r.states.items) |st| still = still or std.mem.eql(u8, &st.name, &first);
        try std.testing.expect(still); // the first state stays on disk
    }
}

test "spill safety: states past --spill-max-age are forgotten, newer ones stay" {
    var x: Rig = .{};
    try x.open("age", true, 1 << 30);
    defer x.close();
    try x.keep(300);
    try x.keep(600);
    try std.testing.expect(x.r.states.items.len >= 2);
    for (x.r.states.items) |st| try std.testing.expect((st.written_s orelse 0) > 0); // stamped when written
    x.r.max_age_s = 3600;
    x.r.states.items[0].written_s = (rows.wallSeconds() orelse return error.TestUnexpectedResult) - 7200; // written two hours ago
    const old = x.r.states.items[0].name;
    const n = x.r.states.items.len;
    x.r.expire(true);
    try std.testing.expectEqual(n - 1, x.r.states.items.len);
    for (x.r.states.items) |st| try std.testing.expect(!std.mem.eql(u8, &st.name, &old));
    // its file is gone from the directory too
    var buf: [1200]u8 = undefined;
    const hex = rows.chain.hex(old);
    const p = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}.st", .{ x.r.dir, &hex }, 0);
    try std.testing.expect(!exists(p));
}

test "spill safety: forgetting (DELETE /v1/imprint) leaves other builds' files alone" {
    var x: Rig = .{};
    try x.open("forget", true, 1 << 30);
    defer x.close();
    try x.keep(300);
    // an older build's set beside this one's
    var dbuf: [1100]u8 = undefined;
    const other = try std.fmt.bufPrintSentinel(&dbuf, "{s}/{x:0>16}", .{ x.root, @as(u64, 0x0123456789abcdef) }, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.mkdir(other, 0o700));
    var fbuf: [1200]u8 = undefined;
    const f = try std.fmt.bufPrintSentinel(&fbuf, "{s}/{s}.st", .{ other, "00112233445566778899aabbccddeeff" }, 0);
    const fd = platform.c.open(f, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(platform.c.mode_t, 0o600));
    try std.testing.expect(fd >= 0);
    _ = platform.c.write(fd, "prompt", 6);
    _ = platform.c.close(fd);
    const held = x.r.held();
    try std.testing.expectEqual(held, x.r.forgetAll());
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
    try std.testing.expect(exists(f));
}

test "spill safety: a failed timestamp read has no timestamp" {
    const expiry = @import("rows_expiry.zig");
    var x: Rig = .{};
    try x.open("missing-mtime", true, 1 << 30);
    defer x.close();
    var buf: [1200]u8 = undefined;
    const missing = try std.fmt.bufPrintSentinel(&buf, "{s}/missing", .{x.root}, 0);
    try std.testing.expectEqual(@as(?i64, null), expiry.modified(missing, true));
}

test "spill safety: a state without a timestamp survives age expiry" {
    var x: Rig = .{};
    try x.open("unknown-age", true, 1 << 30);
    defer x.close();
    try x.keep(300);
    try std.testing.expectEqual(@as(usize, 1), x.r.states.items.len);
    x.r.states.items[0].written_s = null;
    x.r.max_age_s = 3600;
    x.r.expire(true);
    try std.testing.expectEqual(@as(usize, 1), x.r.states.items.len);
    try std.testing.expectEqual(@as(?i64, null), x.r.states.items[0].written_s);
}

test "spill safety: a future timestamp is kept and reports an invalid clock" {
    var x: Rig = .{};
    try x.open("future-age", true, 1 << 30);
    defer x.close();
    try x.keep(300);
    x.r.states.items[0].written_s = (rows.wallSeconds() orelse return error.TestUnexpectedResult) + 3600;
    x.r.max_age_s = 1;
    x.r.expire(true);
    try std.testing.expectEqual(@as(usize, 1), x.r.states.items.len);
    try std.testing.expect(x.r.expiry_clock_warned);
}

test "spill safety: automatic age expiry leaves other builds' directories alone" {
    const expiry = @import("rows_expiry.zig");
    var x: Rig = .{};
    try x.open("other-build-age", true, 1 << 30);
    defer x.close();
    var buf: [1100]u8 = undefined;
    const other = try std.fmt.bufPrintSentinel(&buf, "{s}/{x:0>16}", .{ x.root, @as(u64, 0x0123456789abcdef) }, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.mkdir(other, 0o700));
    if (@import("builtin").os.tag == .windows) {
        // Zig's std cannot set a directory's timestamps on Windows yet: age it by waiting, as before.
        var nap: platform.c.timespec = .{ .sec = 2, .nsec = 0 };
        try std.testing.expectEqual(@as(c_int, 0), platform.c.nanosleep(&nap, null));
        const mtime = expiry.modified(other, true) orelse return error.TestUnexpectedResult;
        const now = rows.wallSeconds() orelse return error.TestUnexpectedResult;
        try std.testing.expect(mtime < now - 1);
        x.r.max_age_s = 1;
        x.r.expire(true);
        try std.testing.expect(expiry.modified(other, true) != null);
        return;
    }
    const past = 946684800; // 2000-01-01, older than the one-second retention limit
    try std.Io.Dir.cwd().setTimestamps(std.testing.io, other, .{
        .modify_timestamp = .{ .new = .{ .nanoseconds = past * std.time.ns_per_s } },
    });
    try std.testing.expectEqual(@as(?i64, past), expiry.modified(other, true));
    x.r.max_age_s = 1;
    x.r.expire(true);
    try std.testing.expectEqual(@as(?i64, past), expiry.modified(other, true));
}

test "spill safety: a clock near the epoch skips age expiry and warns" {
    const expiry = @import("rows_expiry.zig");
    var x: Rig = .{};
    try x.open("epoch-age", true, 1 << 30);
    defer x.close();
    try x.keep(300);
    x.r.states.items[0].written_s = 2;
    x.r.max_age_s = 3600;
    expiry.expireAt(x.r, 30);
    try std.testing.expectEqual(@as(usize, 1), x.r.states.items.len);
    try std.testing.expect(x.r.expiry_clock_warned);
}
