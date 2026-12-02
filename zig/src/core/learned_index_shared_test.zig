//! QB2: servers sharing a learned root keep each other's states; an index this build cannot read refuses by name.
const std = @import("std");
const platform = @import("sys");
const imprint = @import("prompt_imprint.zig");
const Imprint = imprint.Imprint;
const Fake = @import("prompt_cache_fake.zig").Fake;
const pc = @import("prompt_cache.zig");

fn scratch(buf: []u8, name: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "/tmp/tf-learn-shared-{s}-{d}", .{ name, platform.c.getpid() });
}

fn exists(file: [:0]const u8) bool {
    const fd = platform.c.open(file, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return false;
    _ = platform.c.close(fd);
    return true;
}

/// A second server opening the same identity while the first is between its payload write and its index record.
const Second = struct {
    root: []const u8,
    opened: ?Imprint = null,
    failed: bool = false,
    thread: ?std.Thread = null,
    fn open(s: *Second) void {
        s.opened = Imprint.open(std.testing.allocator, s.root, 1, 1 << 20) catch {
            s.failed = true;
            return;
        };
    }
    fn start(ctx: *anyopaque) void {
        const s: *Second = @ptrCast(@alignCast(ctx));
        s.thread = std.Thread.spawn(.{}, open, .{s}) catch return;
        std.Io.sleep(std.testing.io, .fromMilliseconds(50), .awake) catch {}; // long enough for an unlocked open to sweep
    }
};

test "QB2: a second server opening one identity mid-learn keeps the first server's payload and sees its record" {
    const a = std.testing.allocator;
    var buf: [128]u8 = undefined;
    const root = try scratch(&buf, "writers");
    defer @import("prompt_imprint_test.zig").rmTree(root);
    var im = try Imprint.open(a, root, 1, 1 << 20);
    defer im.deinit();
    const Disk = struct {
        fn free(_: [:0]const u8) ?u64 {
            return 1 << 30;
        }
        fn clock() ?u64 {
            return 100;
        }
    };
    im.admission = .{ .floor = 0, .free = Disk.free, .clock = Disk.clock };
    var second: Second = .{ .root = root };
    var f: Fake = .{ .gpa = a, .at = 5, .after_write = Second.start, .after_ctx = &second };
    var s = pc.Store.init(a, f.learned(), .{ .min_prompt = 0, .min_gap = 1, .lookahead = 1 }, 1 << 20);
    defer s.deinit();
    s.imprint = &im;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    _ = try s.lookup(arena.allocator(), &prompt, 7, &.{5}, &.{}, &.{});
    try std.testing.expect(s.keep(&prompt, 5, null, &.{}, &.{}));
    if (second.thread) |t| t.join();
    defer if (second.opened) |*o| o.deinit();
    const key = Imprint.keyOf(prompt[0..6]);
    try std.testing.expect(im.has(key));
    var path: [1200]u8 = undefined;
    try std.testing.expect(exists(try Fake.file(&path, im.dir, key))); // main: the second open swept it as unindexed
    try std.testing.expect(!second.failed);
    try std.testing.expect(second.opened.?.has(key)); // main: it opened before the record was written
}

test "QB2: an index in another format version refuses open by name and keeps every file" {
    const a = std.testing.allocator;
    var buf: [128]u8 = undefined;
    const root = try scratch(&buf, "version");
    defer @import("prompt_imprint_test.zig").rmTree(root);
    var dir_buf: [1200]u8 = undefined;
    var dir: [:0]const u8 = undefined;
    {
        var im = try Imprint.open(a, root, 1, 1 << 20);
        defer im.deinit();
        dir = try std.fmt.bufPrintSentinel(&dir_buf, "{s}", .{im.dir}, 0);
    }
    var path: [1300]u8 = undefined;
    const index = try std.fmt.bufPrintSentinel(&path, "{s}/index", .{dir}, 0);
    const head = [_]u32{ 0x494d5052, 3, 0, 0, 1, 1, 0, 1, 0, 7 }; // a later version's record: this build cannot read it
    {
        const fd = platform.c.open(index, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
        if (fd < 0) return error.TestFile;
        defer _ = platform.c.close(fd);
        try imprint.writeAll(fd, std.mem.sliceAsBytes(&head));
    }
    var payload_buf: [1300]u8 = undefined;
    const payload = try std.fmt.bufPrintSentinel(&payload_buf, "{s}/00000000000000af.bin", .{dir}, 0);
    {
        const fd = platform.c.open(payload, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
        if (fd < 0) return error.TestFile;
        defer _ = platform.c.close(fd);
        try imprint.writeAll(fd, "kept");
    }
    try std.testing.expectError(error.LearnedIndexVersion, Imprint.open(a, root, 1, 1 << 20)); // main: a bare ImprintRead
    try std.testing.expect(exists(payload));
    const fd = platform.c.open(index, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.TestFile;
    defer _ = platform.c.close(fd);
    try std.testing.expectEqual(@as(i64, @sizeOf(@TypeOf(head))), platform.c.lseek(fd, 0, platform.c.SEEK.END));
}

test "QB2: a cap eviction by another identity's server keeps an identity a live server is learning into" {
    const a = std.testing.allocator;
    var buf: [128]u8 = undefined;
    const root = try scratch(&buf, "evict");
    defer @import("prompt_imprint_test.zig").rmTree(root);
    var live = try Imprint.open(a, root, 2, 1 << 20);
    defer live.deinit();
    var path: [1300]u8 = undefined;
    const payload = try std.fmt.bufPrintSentinel(&path, "{s}/00000000000000af.bin", .{live.dir}, 0);
    {
        const fd = platform.c.open(payload, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
        if (fd < 0) return error.TestFile;
        defer _ = platform.c.close(fd);
        try imprint.writeAll(fd, "kept");
    }
    const held = platform.c.open(live.dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true }, @as(platform.c.mode_t, 0));
    if (held < 0) return error.TestFile;
    defer _ = platform.c.close(held);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.flock(held, platform.c.LOCK.EX)); // the live server mid-learn
    try std.testing.expectError(error.LearnedBusy, @import("lanes").learned_dirs.removeOther(root, "-", 2)); // main: removed
    try std.testing.expect(exists(payload));
}

const Releaser = struct {
    /// Another server's learn ends: its lock goes after `ms`.
    fn after(fd: c_int, ms: u64) void {
        std.Io.sleep(std.testing.io, .fromMilliseconds(@intCast(ms)), .awake) catch {};
        _ = platform.c.flock(fd, platform.c.LOCK.UN);
    }
};

test "an open waits for another server's learn, and refuses by name once that writer holds it past the wait" {
    const a = std.testing.allocator;
    var buf: [128]u8 = undefined;
    const root = try scratch(&buf, "wait");
    defer @import("prompt_imprint_test.zig").rmTree(root);
    var dir_buf: [1200]u8 = undefined;
    var dir: [:0]const u8 = undefined;
    {
        var first = try Imprint.open(a, root, 4, 1 << 20);
        defer first.deinit();
        dir = try std.fmt.bufPrintSentinel(&dir_buf, "{s}", .{first.dir}, 0);
    }
    var path: [1300]u8 = undefined;
    const payload = try std.fmt.bufPrintSentinel(&path, "{s}/00000000000000af.bin", .{dir}, 0);
    {
        const fd = platform.c.open(payload, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
        if (fd < 0) return error.TestFile;
        defer _ = platform.c.close(fd);
        try imprint.writeAll(fd, "kept");
    }
    const held = platform.c.open(dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true }, @as(platform.c.mode_t, 0));
    if (held < 0) return error.TestFile;
    defer _ = platform.c.close(held);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.flock(held, platform.c.LOCK.EX)); // a wedged writer
    try std.testing.expectError(error.LearnedBusy, Imprint.openWithin(a, root, 4, 1 << 20, 150));
    try std.testing.expect(exists(payload)); // the refusal keeps the writer's files
    // the writer finishes during the wait: the open goes on once the lock is free
    const t = try std.Thread.spawn(.{}, Releaser.after, .{ held, 100 });
    var m = try Imprint.openWithin(a, root, 4, 1 << 20, 5_000);
    m.deinit();
    t.join();
}
