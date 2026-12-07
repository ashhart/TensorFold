//! Directory-sync rollback, recency preservation and POSIX dot-reopen regressions for row spills.
const std = @import("std");
const platform = @import("sys");
const fixture = @import("rows_async_fixture.zig");
const Fixture = fixture.Fixture;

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

test "spill I/O: synchronous state rename followed by directory-sync failure publishes neither memory nor disk state" {
    try directorySyncFailurePublishesNothing(true);
}

test "spill I/O: asynchronous state rename followed by directory-sync failure publishes neither memory nor disk state" {
    try directorySyncFailurePublishesNothing(false);
}

fn directorySyncFailurePublishesNothing(synchronous: bool) !void {
    const x = try Fixture.open(if (synchronous) "rename-sync" else "rename-async", .evicted, synchronous, 9 << 20);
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
    const x = try Fixture.open("rollback-unlink", .evicted, false, 9 << 20);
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
