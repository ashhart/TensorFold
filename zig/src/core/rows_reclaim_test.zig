//! Sibling identity directories under --learn-gib: off the cap by default, counted and swept with reclaim_others.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const fake = @import("rows_fake.zig");
const a = std.testing.allocator;

fn rootFor(tag: []const u8) ![]u8 {
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
    return std.fmt.allocPrint(a, "{s}/tf-reclaim-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
}

fn exists(p: [:0]const u8) bool {
    const d = platform.c.opendir(p) orelse return false;
    _ = platform.c.closedir(d);
    return true;
}

/// A sibling identity directory under `root`, holding one file of `n` bytes.
fn sibling(root: []const u8, buf: []u8, n: usize) ![:0]const u8 {
    const dir = try std.fmt.bufPrintSentinel(buf, "{s}/{x:0>16}", .{ root, @as(u64, 0x0123456789abcdef) }, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.mkdir(dir, 0o700));
    var fbuf: [1200]u8 = undefined;
    const f = try std.fmt.bufPrintSentinel(&fbuf, "{s}/held.bin", .{dir}, 0);
    const fd = platform.c.open(f, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    try std.testing.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    var zeros: [256]u8 = @splat(0);
    var left = n;
    while (left > 0) : (left -= @min(left, zeros.len)) {
        const wrote = platform.c.write(fd, &zeros, @min(left, zeros.len));
        try std.testing.expect(wrote > 0);
    }
    return dir;
}

/// A store over the fake family at identity 7 under a fresh root.
const Rig = struct {
    f: fake.Fake = .{ .gpa = a },
    s: pc.Store = undefined,
    r: *rows.Rows = undefined,
    root: []u8 = &.{},
    tokens: [1200]u32 = undefined,

    fn open(x: *Rig, tag: []const u8, cap: u64, reclaim: bool) !void {
        x.root = try rootFor(tag);
        for (&x.tokens, 0..) |*t, i| t.* = @intCast(i + 1);
        x.f.prompt = &x.tokens;
        x.s = pc.Store.init(a, x.f.snapshots(), .{ .lookahead = 1, .min_gap = 1, .min_prompt = 0 }, 1 << 30);
        x.r = try rows.attach(a, &x.s, .{ .root = x.root, .identity = 7, .cap = cap, .daily = 1 << 40, .floor = 0, .lookahead = 1, .spill = .off, .sync_writes = true, .reclaim_others = reclaim });
    }

    fn close(x: *Rig) void {
        x.s.deinit();
        x.r.deinit();
        @import("prompt_imprint_test.zig").rmTree(x.root);
        a.free(x.root);
    }
};

test "learn cap: a sibling identity's bytes no longer charge the cap by default" {
    var x: Rig = .{};
    try x.open("default", 100, false);
    defer x.close();
    var buf: [1100]u8 = undefined;
    const other = try sibling(x.root, &buf, 200); // twice the cap under a retired identity
    try std.testing.expect(x.r.room(100)); // the fresh store's own directory is empty: the cap is its own
    try std.testing.expect(exists(other)); // and the sibling is never swept
}

test "learn cap: with reclaim the sibling counts against the cap and goes for room" {
    var x: Rig = .{};
    try x.open("reclaim", 100, true);
    defer x.close();
    var buf: [1100]u8 = undefined;
    const other = try sibling(x.root, &buf, 200);
    try std.testing.expect(x.r.room(50)); // 50 + the sibling's 200 over the 100 cap: the sibling is swept
    try std.testing.expect(!exists(other));
}

test "learn cap: with reclaim a sibling it cannot size refuses the write rather than evicting itself" {
    var x: Rig = .{};
    try x.open("unsized", 100, true);
    defer x.close();
    var buf: [1100]u8 = undefined;
    const other = try sibling(x.root, &buf, 200);
    var subbuf: [1200]u8 = undefined;
    const parts = try std.fmt.bufPrintSentinel(&subbuf, "{s}/parts", .{other}, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.mkdir(parts, 0o700)); // a directory inside: not a state file
    try std.testing.expect(!x.r.room(1)); // sizing it fails, so nothing fits and nothing is removed
    try std.testing.expect(exists(other));
    try std.testing.expectEqual(@as(c_int, 0), platform.c.rmdir(parts)); // rmTree goes two levels only
}
