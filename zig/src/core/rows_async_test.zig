//! Spill write-behind through the real cache and writer, with a filesystem call held until the test releases it.
const std = @import("std");
const waits = @import("rows_test_wait.zig");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const Fake = @import("rows_fake.zig").Fake;
const rmTree = @import("prompt_imprint_test.zig").rmTree;

const rowdir = @import("rows_dir.zig");

var fail_state_directory_sync = false;

fn renameThenFailStateSync(old_fd: c_int, old: [*:0]const u8, new_fd: c_int, new: [*:0]const u8) callconv(.c) c_int {
    const rc = platform.c.renameat(old_fd, old, new_fd, new);
    if (rc == 0 and std.mem.endsWith(u8, std.mem.sliceTo(new, 0), ".st")) fail_state_directory_sync = true;
    return rc;
}
fn renameThenFailUsedSync(old_fd: c_int, old: [*:0]const u8, new_fd: c_int, new: [*:0]const u8) callconv(.c) c_int {
    const rc = platform.c.renameat(old_fd, old, new_fd, new);
    if (rc == 0 and std.mem.eql(u8, std.mem.sliceTo(new, 0), "used")) fail_state_directory_sync = true;
    return rc;
}

var fail_rollback_unlink = false;

fn failRollbackUnlink(fd: c_int, name: [*:0]const u8, flags: c_int) callconv(.c) c_int {
    if (fail_rollback_unlink and std.mem.endsWith(u8, std.mem.sliceTo(name, 0), ".st")) {
        fail_rollback_unlink = false;
        return platform.c.unlinkat(-1, name, @intCast(flags));
    }
    return platform.c.unlinkat(fd, name, @intCast(flags));
}

fn failArmedDirectorySync(fd: c_int) callconv(.c) c_int {
    if (fail_state_directory_sync) {
        fail_state_directory_sync = false;
        return platform.c.fsync(-1);
    }
    return platform.c.fsync(fd);
}

var cleanup_directory_syncs: usize = 0;

fn failStateSyncAndTrackCleanup(fd: c_int) callconv(.c) c_int {
    if (fail_state_directory_sync) {
        fail_state_directory_sync = false;
        return platform.c.fsync(-1);
    }
    const rc = platform.c.fsync(fd);
    if (rc == 0) cleanup_directory_syncs += 1;
    return rc;
}
const Gate = struct {
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    left: std.atomic.Value(bool) = .init(false),
    hold_ns: i128 = 250 * std.time.ns_per_ms,

    fn write(ctx: ?*anyopaque, fd: c_int, bytes: []const u8) !usize {
        const g: *Gate = @ptrCast(@alignCast(ctx.?));
        g.entered.store(true, .release);
        defer g.left.store(true, .release);
        const end = rows.write.nowNs() + g.hold_ns;
        while (!g.release.load(.acquire) and rows.write.nowNs() < end) nap();
        if (!g.release.load(.acquire)) return error.GateTimedOut;
        const n = platform.c.write(fd, bytes.ptr, bytes.len);
        if (n < 0) return error.RowsWrite;
        return @intCast(n);
    }
};

test "spill I/O gates: write and sync timeouts fail instead of doing I/O" {
    var local: Gate = .{ .hold_ns = 0 };
    try std.testing.expectError(error.GateTimedOut, Gate.write(&local, -1, "x"));
    var shared: @import("rows_async_fixture.zig").Gate = .{ .hold_ns = 0, .sync_release = .init(false) };
    const io = shared.io();
    try std.testing.expectError(error.GateTimedOut, io.write(io.ctx, -1, "x"));
    try std.testing.expectError(error.GateTimedOut, io.sync(io.ctx, -1));
}

fn nap() void {
    var ts: platform.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
    _ = platform.c.nanosleep(&ts, null);
}

fn wait(flag: *std.atomic.Value(bool)) bool {
    const end = waits.deadline();
    while (!flag.load(.acquire) and rows.write.nowNs() < end) nap();
    return flag.load(.acquire);
}

fn keep(s: *pc.Store, f: *Fake, tokens: []const u32) !void {
    f.prompt = tokens;
    f.at = 200;
    try std.testing.expect(s.keep(tokens, 200, null, &.{}, &.{}));
}

test "spill I/O: eviction releases its RAM entry while the filesystem write is still blocked" {
    const a = std.testing.allocator;
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
    const root = try std.fmt.allocPrint(a, "{s}/tf-spill-async-{d}", .{ tmp, platform.c.getpid() });
    defer a.free(root);
    defer rmTree(root);
    var f: Fake = .{ .gpa = a };
    var s = pc.Store.init(a, f.snapshots(), .{ .lookahead = 1, .min_gap = 1, .min_prompt = 0 }, 1 << 30);
    const r = try rows.attach(a, &s, .{ .root = root, .identity = 7, .cap = 1 << 30, .daily = 1 << 30, .floor = 0, .lookahead = 1, .spill = .evicted });
    defer r.deinit();
    defer s.deinit();
    var gate: Gate = .{ .hold_ns = 10 * std.time.ns_per_s };
    defer gate.release.store(true, .release);
    r.file_io = .{ .ctx = &gate, .write = Gate.write };
    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1);
    try keep(&s, &f, &tokens);
    const Evict = struct {
        store: *pc.Store,
        done: std.atomic.Value(bool) = .init(false),
        fn run(e: *@This()) void {
            e.store.remove(0);
            e.done.store(true, .release);
        }
    };
    var ev: Evict = .{ .store = &s };
    const thread = try std.Thread.spawn(.{}, Evict.run, .{&ev});
    defer {
        gate.release.store(true, .release);
        thread.join();
    }
    const entered = wait(&gate.entered);
    const returned = wait(&ev.done);
    const left_before_release = gate.left.load(.acquire);
    const live_while_blocked = f.live;
    gate.release.store(true, .release);
    try waits.published(r);
    try std.testing.expect(entered);
    try std.testing.expect(returned);
    try std.testing.expect(!left_before_release);
    try std.testing.expectEqual(@as(usize, 0), live_while_blocked);
    try std.testing.expectEqual(@as(usize, 0), f.live);
}

const fixture = @import("rows_async_fixture.zig");
const Fixture = fixture.Fixture;
const Hold = fixture.Gate;
const Stager = struct {
    x: *Fixture,
    tokens: []const u32,
    at: u32,
    err: ?anyerror = null,

    fn run(s: *Stager) void {
        s.x.keep(s.tokens, s.at) catch |err| {
            s.err = err;
        };
    }
};

test "spill I/O: worker files have the synchronous SHA256 and a restore equals a fresh pass" {
    try byteFiles(false);
    try byteFiles(true);
}

fn byteFiles(planned: bool) !void {
    const synchronous = try Fixture.open("sync", .evicted, true, 1 << 20);
    defer synchronous.close();
    const threaded = try Fixture.open("thread", .evicted, false, 9 << 20);
    defer threaded.close();
    const tokens = fixture.prompt(7);
    for ([_]*Fixture{ synchronous, threaded }) |x| {
        x.f.spans = &.{.{ 400, 450 }};
        x.f.planned = planned;
        x.f.starts = if (planned) &.{ 0, 256, 512, 768, 900 } else &.{};
        x.s.rules.planned = planned;
        x.r.keying.planned = planned;
        try x.keep(&tokens, 900);
        x.s.remove(0);
        try x.settle();
        try std.testing.expectEqual(@as(usize, 1), x.r.states.items.len);
        const saved = try rows.read.read(x.r, 0);
        defer x.f.snapshots().vtable.drop(&x.f, saved);
        try x.f.snapshots().vtable.restore(&x.f, null, saved);
        try std.testing.expect(x.f.restored_ok);
        const kept: *@import("rows_fake.zig").Kept = @ptrCast(@alignCast(saved));
        var expected: [8]u8 = undefined;
        std.mem.writeInt(u64, &expected, @import("rows_fake.zig").fresh(tokens[0..900]), .little);
        try std.testing.expectEqualSlices(u8, &expected, kept.img[8..16]);
    }
    const d = platform.c.opendir(synchronous.r.dir) orelse return error.OpenFailed;
    defer _ = platform.c.closedir(d);
    var checked: usize = 0;
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.endsWith(u8, name, ".st") and !std.mem.endsWith(u8, name, ".blk")) continue;
        try std.testing.expectEqual(try fixture.digest(synchronous.r.dir, name), try fixture.digest(threaded.r.dir, name));
        checked += 1;
    }
    try std.testing.expectEqual(fixture.files(threaded.r.dir, ".blk") + 1, checked);
    try std.testing.expect(checked > 2);
    try std.testing.expectEqual(@as(usize, 0), fixture.files(threaded.r.dir, ".part"));
}

test "spill I/O: ENOSPC, truncated short writes and fsync failures publish nothing and retain each job failure" {
    for ([_]@TypeOf(@as(Hold, .{}).mode){ .full, .short, .sync_failure }) |mode| {
        const x = try Fixture.open("fault", .evicted, false, 9 << 20);
        defer x.close();
        var fault: Hold = .{ .mode = mode, .release = .init(true) };
        x.r.file_io = fault.io();
        const tokens = fixture.prompt(9);
        try x.keep(&tokens, 600);
        x.s.remove(0);
        try x.settle();
        try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
        try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".st"));
        try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".blk"));
        try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
        try std.testing.expectEqual(@as(u64, 1), x.r.failures.count);
        const first = x.r.failures.records[0].?;
        try std.testing.expectEqual(@as(u32, 600), first.at);
        try std.testing.expectEqual(if (mode == .full) error.NoSpaceLeft else if (mode == .short) error.RowsWrite else error.SyncFailed, first.err);
        x.r.admission.retry_at = 0;
        const other = fixture.prompt(10);
        try x.keep(&other, 600);
        x.s.remove(0);
        try x.settle();
        try std.testing.expectEqual(@as(u64, 2), x.r.failures.count);
        try std.testing.expect(first.id != x.r.failures.records[1].?.id);
        try std.testing.expectEqual(@as(u64, 0), x.r.admission.reserved);
    }
}

test "spill I/O: synchronous state rename followed by directory-sync failure publishes neither memory nor disk state" {
    try directorySyncFailurePublishesNothing(true);
}

test "spill I/O: asynchronous state rename followed by directory-sync failure publishes neither memory nor disk state" {
    try directorySyncFailurePublishesNothing(false);
}

fn directorySyncFailurePublishesNothing(synchronous: bool) !void {
    const x = try Fixture.open(if (synchronous) "rename-sync" else "rename-async", .evicted, synchronous, 1 << 20);
    defer x.close();
    fail_state_directory_sync = false;
    rowdir.test_renameat = renameThenFailStateSync;
    rowdir.test_fsync = failArmedDirectorySync;
    defer {
        rowdir.test_renameat = null;
        rowdir.test_fsync = null;
    }
    const tokens = fixture.prompt(if (synchronous) 31 else 32);
    try x.keep(&tokens, 600);
    x.s.remove(0);
    try x.settle();
    if (comptime platform.windows) {
        // Windows never syncs directory descriptors: rename publication succeeds and the POSIX fault stays armed.
        try std.testing.expect(fail_state_directory_sync);
        try std.testing.expectEqual(@as(u64, 0), x.r.counts.failed);
        try std.testing.expectEqual(@as(usize, 1), x.r.states.items.len);
        try std.testing.expectEqual(@as(usize, 1), fixture.files(x.r.dir, ".st"));
        try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
        return;
    }
    try std.testing.expect(!fail_state_directory_sync);
    try std.testing.expectEqual(@as(u64, 1), x.r.counts.failed);
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
    try std.testing.expectEqual(@as(usize, 0), x.r.blocks.count());
    try std.testing.expectEqual(@as(u64, 0), x.r.held());
    try std.testing.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".st"));
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".blk"));
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));

    try x.reopen(synchronous);
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
    try std.testing.expectEqual(@as(usize, 0), x.r.blocks.count());
    try std.testing.expectEqual(@as(u64, 0), x.r.held());
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".st"));
}

test "POSIX recency: a failed used replacement preserves the previous value" {
    if (platform.windows) return error.SkipZigTest;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const fd = try rowdir.openPath(root);
    defer rowdir.close(fd);
    rowdir.writeWord(fd, "used", 41);
    var used: u64 = 0;
    try t.expect(rowdir.read(fd, "used", std.mem.asBytes(&used)));
    try t.expectEqual(@as(u64, 41), used);

    fail_state_directory_sync = false;
    rowdir.test_renameat = renameThenFailUsedSync;
    rowdir.test_fsync = failArmedDirectorySync;
    defer {
        rowdir.test_renameat = null;
        rowdir.test_fsync = null;
    }
    rowdir.writeWord(fd, "used", 42);
    try t.expect(!fail_state_directory_sync);
    used = 0;
    try t.expect(rowdir.read(fd, "used", std.mem.asBytes(&used)));
    try t.expectEqual(@as(u64, 41), used);
}

test "spill I/O: an inline-only save is not admitted after its rollback unlink fails" {
    if (platform.windows) return error.SkipZigTest;
    const x = try Fixture.open("rollback-unlink", .evicted, false, 1 << 20);
    defer x.close();
    fail_state_directory_sync = false;
    fail_rollback_unlink = true;
    cleanup_directory_syncs = 0;
    rowdir.test_renameat = renameThenFailStateSync;
    rowdir.test_fsync = failStateSyncAndTrackCleanup;
    defer {
        fail_rollback_unlink = false;
        rowdir.test_renameat = null;
        rowdir.test_fsync = null;
        rowdir.test_unlinkat = null;
    }
    const tokens = fixture.prompt(51);
    try x.keep(tokens[0..65], 64);
    x.s.remove(0);
    try x.settle();
    try std.testing.expect(!fail_state_directory_sync);
    try std.testing.expectEqual(@as(u64, 1), x.r.counts.failed);
    try std.testing.expectEqual(error.RowsWrite, x.r.failures.records[0].?.err);
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
    try std.testing.expectEqual(@as(usize, 0), x.r.blocks.count());
    try std.testing.expectEqual(@as(u64, 0), x.r.counts.writes);

    fail_rollback_unlink = false;
    rowdir.test_renameat = null;
    rowdir.test_fsync = null;
    rowdir.test_unlinkat = null;
    try x.reopen(false);
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
    try std.testing.expectEqual(@as(usize, 0), x.r.blocks.count());
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".st"));
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".blk"));
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
    try std.testing.expect(cleanup_directory_syncs > 0);
}

test "spill I/O: the byte permit skips immediately and leaves token state unchanged" {
    const x = try Fixture.open("permit", .evicted, false, 1);
    defer x.close();
    const tokens = fixture.prompt(11);
    try x.keep(&tokens, 600);
    x.s.remove(0);
    try std.testing.expectEqual(@as(usize, 0), x.f.live);
    try std.testing.expectEqual(@as(u64, 1), x.r.counts.skipped);
    try std.testing.expectEqual(@as(u64, 0), x.r.worker.?.bytes());
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
    try std.testing.expectEqual(error.StagingFull, x.r.failures.records[0].?.err);
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
}

test "spill I/O: an entry evicted during its write has no borrowed storage and publishes once" {
    const x = try Fixture.open("in-flight", .finish, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(12);
    try x.keep(&tokens, 200);
    try Hold.wait(&hold.entered);
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
    x.s.remove(0);
    try std.testing.expectEqual(@as(usize, 0), x.f.live);
    try x.keep(&tokens, 200);
    x.s.remove(0);
    try std.testing.expectEqual(@as(usize, 1), x.r.worker.?.pending());
    hold.release.store(true, .release);
    try x.settle();
    try std.testing.expectEqual(@as(u64, 1), x.r.counts.writes);
    try std.testing.expectEqual(@as(usize, 1), x.r.states.items.len);
    x.f.prompt = &tokens;
    const saved = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, saved);
    try x.f.snapshots().vtable.restore(&x.f, null, saved);
    try std.testing.expect(x.f.restored_ok);
}

test "spill I/O: forget fences a blocked job before unlink and the old generation cannot reappear" {
    const x = try Fixture.open("forget", .finish, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(13);
    try x.keep(&tokens, 200);
    try Hold.wait(&hold.entered);
    _ = x.r.forgetAll();
    hold.release.store(true, .release);
    try x.settle();
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".st"));
    try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".part"));
    try std.testing.expectEqual(error.Cancelled, x.r.failures.records[0].?.err);
}

test "spill I/O: unload releases the family while a blocked syscall owns only staged bytes" {
    const x = try Fixture.open("unload", .finish, false, 9 << 20);
    var hold: Hold = .{};
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(14);
    try x.keep(&tokens, 200);
    try Hold.wait(&hold.entered);
    const began = rows.write.nowNs();
    x.s.deinit();
    try std.testing.expect(rows.write.nowNs() - began < std.time.ns_per_s);
    try std.testing.expectEqual(@as(usize, 0), x.f.live);
    x.r.deinit();
    hold.release.store(true, .release);
    try Hold.wait(&hold.left);
    rmTree(x.root);
    fixture.a.free(x.root);
    fixture.a.destroy(x);
}

test "spill I/O: shutdown returns at its deadline while a write is blocked" {
    const x = try Fixture.open("deadline", .finish, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const tokens = fixture.prompt(15);
    try x.keep(&tokens, 200);
    try Hold.wait(&hold.entered);
    const began = rows.write.nowNs();
    const left = rows.write.drain(x.r, began + 20 * std.time.ns_per_ms);
    const elapsed = rows.write.nowNs() - began;
    hold.release.store(true, .release);
    try Hold.wait(&hold.left);
    try std.testing.expectEqual(@as(usize, 1), left);
    try std.testing.expect(elapsed < std.time.ns_per_s);
    try std.testing.expect(x.r.stopped and x.r.worker == null);
    try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
}

test "spill I/O: a completed payload is invisible until fsync finishes, with read-back verification" {
    const x = try Fixture.open("sync-gate", .finish, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{ .hold_ns = 20 * std.time.ns_per_s, .release = .init(true), .sync_release = .init(false) };
    defer hold.sync_release.store(true, .release);
    x.r.file_io = hold.io();
    x.r.verify = true;
    const tokens = fixture.prompt(16);
    var stager: Stager = .{ .x = x, .tokens = &tokens, .at = 600 };
    {
        const thread = try std.Thread.spawn(.{}, Stager.run, .{&stager});
        defer {
            hold.sync_release.store(true, .release);
            thread.join();
        }
        try Hold.wait(&hold.sync_entered);
        rows.write.reap(x.r);
        try std.testing.expectEqual(@as(usize, 0), x.r.states.items.len);
        try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".st"));
        try std.testing.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".blk"));
        hold.sync_release.store(true, .release);
        try x.settle();
        try std.testing.expectEqual(@as(usize, 1), x.r.states.items.len);
        try std.testing.expectEqual(@as(u64, 1), x.r.counts.verified);
        try std.testing.expectEqual(@as(u64, 0), x.r.counts.differed);
    }
    try std.testing.expectEqual(@as(?anyerror, null), stager.err);
}

test "spill I/O: two in-flight states keep shared block references across a disk eviction" {
    const x = try Fixture.open("shared", .finish, false, 18 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fixture.prompt(17);
    var second = fixture.prompt(18);
    @memcpy(second[0..513], first[0..513]);
    var stage1: Stager = .{ .x = x, .tokens = &first, .at = 900 };
    var stage2: Stager = .{ .x = x, .tokens = &second, .at = 900 };
    {
        const stager1 = try std.Thread.spawn(.{}, Stager.run, .{&stage1});
        defer {
            hold.release.store(true, .release);
            stager1.join();
        }
        try Hold.wait(&hold.entered);
        const stager2 = try std.Thread.spawn(.{}, Stager.run, .{&stage2});
        defer {
            hold.release.store(true, .release);
            stager2.join();
        }
        const staged = waits.deadline();
        while (x.r.worker.?.pending() != 2) {
            if (rows.write.nowNs() >= staged) return error.StagerStalled;
            nap();
        }
        try std.testing.expectEqual(@as(usize, 2), x.r.worker.?.pending());
        try std.testing.expect(x.r.worker.?.bytes() <= x.r.staging_bytes);
        hold.release.store(true, .release);
        try x.settle();
    }
    try std.testing.expect(stage1.err == null);
    try std.testing.expect(stage2.err == null);
    try std.testing.expectEqual(@as(usize, 2), x.r.states.items.len);
    var shared: usize = 0;
    var it = x.r.blocks.valueIterator();
    while (it.next()) |b| shared += @intFromBool(b.refs == 2);
    try std.testing.expect(shared > 0);
    x.r.remove(0);
    x.f.prompt = &second;
    const saved = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, saved);
    try x.f.snapshots().vtable.restore(&x.f, null, saved);
    try std.testing.expect(x.f.restored_ok);
}

test "spill I/O: killing a child inside a partial write leaves no published state on restart" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("kill", .evicted, false, 9 << 20);
    defer x.close();
    var fds: [2]c_int = undefined;
    if (platform.c.pipe(&fds) != 0) return error.PipeFailed;
    defer for (fds) |fd| {
        _ = platform.c.close(fd);
    };
    const pid = platform.c.fork();
    if (pid < 0) return error.ForkFailed;
    if (pid == 0) {
        const Crash = struct {
            fn write(ctx: ?*anyopaque, fd: c_int, bytes: []const u8) !usize {
                const ready: *c_int = @ptrCast(@alignCast(ctx.?));
                if (platform.c.write(fd, bytes.ptr, @min(bytes.len, 7)) <= 0) return error.RowsWrite;
                _ = platform.c.write(ready.*, "R", 1);
                while (true) rows.write.io.nap();
            }
        };
        x.r.file_io = .{ .ctx = &fds[1], .write = Crash.write };
        const tokens = fixture.prompt(19);
        x.keep(&tokens, 600) catch platform.c._exit(2);
        x.s.remove(0);
        while (true) rows.write.io.nap();
    }
    var reaped = false;
    defer if (!reaped) {
        _ = platform.c.kill(pid, .KILL);
        var status: c_int = 0;
        _ = platform.c.waitpid(pid, &status, 0);
    };
    var polls = [_]std.posix.pollfd{.{ .fd = fds[0], .events = std.posix.POLL.IN, .revents = 0 }};
    try std.testing.expect(try std.posix.poll(&polls, 3000) > 0);
    var byte: [1]u8 = undefined;
    try std.testing.expectEqual(@as(isize, 1), platform.c.read(fds[0], &byte, 1));
    try std.testing.expectEqual(@as(u8, 'R'), byte[0]);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.kill(pid, .KILL));
    var status: c_int = 0;
    try std.testing.expectEqual(pid, platform.c.waitpid(pid, &status, 0));
    reaped = true;
    try std.testing.expect(fixture.files(x.r.dir, ".part") > 0);
    const reopened = try rows.Rows.open(fixture.a, x.f.snapshots(), .{ .root = x.root, .identity = 7, .cap = 1 << 30, .daily = 1 << 30, .floor = 0, .lookahead = 1 });
    defer reopened.deinit();
    try std.testing.expectEqual(@as(usize, 0), reopened.states.items.len);
    try std.testing.expectEqual(@as(usize, 0), reopened.blocks.count());
    try std.testing.expectEqual(@as(usize, 0), fixture.files(reopened.dir, ".part"));
}

test "spill I/O: a full byte permit holds another save that fits it alone until the first job is written" {
    const x = try Fixture.open("full-permit", .finish, false, 9 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fixture.prompt(20);
    try x.keep(&first, 200);
    try Hold.wait(&hold.entered);
    const used = x.r.worker.?.bytes();
    x.r.worker.?.limit = used;
    const second = fixture.prompt(21);
    try x.keep(&second, 200);
    try std.testing.expectEqual(@as(usize, 1), x.r.worker.?.pending());
    try std.testing.expectEqual(used, x.r.worker.?.bytes());
    try std.testing.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try std.testing.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try std.testing.expectEqual(@as(u64, 0), x.r.failures.count);
    try std.testing.expect(rows.write.pending(x.r) and !rows.write.ready(x.r) and !rows.write.step(x.r));
    hold.release.store(true, .release);
    try x.idle(2);
    try std.testing.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try std.testing.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try std.testing.expectEqual(@as(u64, 2), x.r.counts.writes);
}

test "spill I/O: the job permit holds a ninth small save behind eight blocked writes until one is written" {
    const x = try Fixture.open("job-permit", .finish, false, 1 << 30);
    defer x.close();
    // A save below one block needs a single chunk, so staging returns while the writer is gated.
    var hold: Hold = .{ .hold_ns = 10 * std.time.ns_per_s };
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    var tokens: [9][1100]u32 = undefined;
    for (&tokens, 0..) |*p, i| {
        p.* = fixture.prompt(@intCast(30 + i));
        try x.keep(p, 200);
    }
    try Hold.wait(&hold.entered);
    try std.testing.expectEqual(@as(usize, 8), x.r.worker.?.pending());
    try std.testing.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try std.testing.expectEqual(@as(u64, 0), x.r.counts.skipped);
    hold.release.store(true, .release);
    try x.idle(9);
    try std.testing.expectEqual(@as(usize, 0), x.r.queue.items.len);
}

test "spill I/O: shutdown keeps a completed job's own filesystem error" {
    const x = try Fixture.open("stop-error", .evicted, false, 9 << 20);
    defer x.close();
    var fault: Hold = .{ .mode = .full, .release = .init(true) };
    x.r.file_io = fault.io();
    const tokens = fixture.prompt(50);
    try x.keep(&tokens, 600);
    x.s.remove(0);
    const end = waits.deadline();
    while (!x.r.worker.?.ready() and rows.write.nowNs() < end) rows.write.io.nap();
    try std.testing.expect(x.r.worker.?.ready());
    rows.write.stop(x.r, rows.write.nowNs());
    try std.testing.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
    try std.testing.expectEqual(@as(u64, 1), x.r.counts.failed);
    try std.testing.expectEqual(@as(u64, 0), x.r.admission.reserved);
}

test "write-behind: a kept remote state never reaches the disk's queue, and the engine's own copy at its tokens does" {
    const x = try Fixture.open("remote", .off, true, 1 << 20);
    defer x.close();
    const tokens = fixture.prompt(5);
    x.s.keep_remote = true; // #1594 step 2b: a state built on another machine's prefix
    try x.keep(&tokens, 600);
    x.s.keep_remote = false;
    try std.testing.expectEqual(@as(usize, 0), x.r.queue.items.len); // synchronous writes: the queue is all the disk sees
    try x.keep(&tokens, 600); // the engine's own copy, which hides the remote one
    try std.testing.expectEqual(@as(usize, 1), x.r.queue.items.len);
}

test "POSIX dot reopen scans independently after an earlier scan reached parent EOF" {
    if (platform.windows) return error.SkipZigTest;
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "entry", .data = "contents" });
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    const dir = try rowdir.openPath(root);
    defer rowdir.close(dir);
    for (0..2) |_| {
        const stream = try rowdir.scan(dir);
        defer _ = platform.c.closedir(stream);
        var found = false;
        while (platform.c.readdir(stream)) |entry| {
            if (std.mem.eql(u8, std.mem.sliceTo(&entry.name, 0), "entry")) found = true;
        }
        try t.expect(found);
    }
}
