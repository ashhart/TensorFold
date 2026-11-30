//! Combined publication faults: recovery files retain the prior inode across caller and reopen cleanup.
const std = @import("std");
const platform = @import("sys");
const rowdir = @import("rows_dir.zig");
const rows = @import("rows_store.zig");
const fixture = @import("rows_async_fixture.zig");

var fault_destination: []const u8 = "used";
var fail_directory_sync = false;
var fail_restore_rename = false;
var fallback_succeeded = false;

fn renameWithCombinedFault(old_fd: c_int, old: [*:0]const u8, new_fd: c_int, new: [*:0]const u8) callconv(.c) c_int {
    const old_name = std.mem.sliceTo(old, 0);
    const new_name = std.mem.sliceTo(new, 0);
    const recovery = std.mem.startsWith(u8, old_name, fault_destination) and
        std.mem.indexOf(u8, old_name[fault_destination.len..], ".rollback.") != null;
    if (fail_restore_rename and recovery and std.mem.eql(u8, new_name, fault_destination)) {
        fail_restore_rename = false;
        return platform.c.renameat(-1, old, new_fd, new);
    }
    const rc = platform.c.renameat(old_fd, old, new_fd, new);
    if (rc == 0) {
        if (std.mem.eql(u8, new_name, fault_destination)) fail_directory_sync = true;
        if (!recovery and std.mem.eql(u8, old_name, fault_destination)) fallback_succeeded = true;
    }
    return rc;
}

fn failArmedDirectorySync(fd: c_int) callconv(.c) c_int {
    if (fail_directory_sync) {
        fail_directory_sync = false;
        return platform.c.fsync(-1);
    }
    return platform.c.fsync(fd);
}

fn armFault(destination: []const u8) void {
    fault_destination = destination;
    fail_directory_sync = false;
    fail_restore_rename = true;
    fallback_succeeded = false;
    rowdir.test_renameat = renameWithCombinedFault;
    rowdir.test_fsync = failArmedDirectorySync;
}

fn resetFault() void {
    fail_restore_rename = false;
    rowdir.test_renameat = null;
    rowdir.test_fsync = null;
}

fn findRecovery(fd: c_int, destination: []const u8, buf: *[128]u8) !?[:0]const u8 {
    const d = try rowdir.scan(fd);
    defer _ = platform.c.closedir(d);
    while (platform.c.readdir(d)) |ent| {
        if (ent.type != platform.c.DT.REG) continue;
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.startsWith(u8, name, destination)) continue;
        if (!std.mem.startsWith(u8, name[destination.len..], ".rollback.")) continue;
        return try std.fmt.bufPrintSentinel(buf, "{s}", .{name}, 0);
    }
    return null;
}

fn stagingCount(fd: c_int, destination: []const u8) !usize {
    const d = try rowdir.scan(fd);
    defer _ = platform.c.closedir(d);
    var count: usize = 0;
    while (platform.c.readdir(d)) |ent| {
        if (ent.type != platform.c.DT.REG) continue;
        const name = std.mem.sliceTo(&ent.name, 0);
        if (platform.atomic_file.stagedBy(name)) |staged| {
            if (std.mem.eql(u8, staged.file, destination)) count += 1;
        }
        if (std.mem.startsWith(u8, name, destination) and std.mem.endsWith(u8, name, ".part") and
            std.mem.indexOf(u8, name, ".rollback.") == null) count += 1;
    }
    return count;
}

fn expectFaultConsumed(fd: c_int, destination: []const u8, buf: *[128]u8) ![:0]const u8 {
    const t = std.testing;
    try t.expect(!fail_directory_sync);
    try t.expect(!fail_restore_rename);
    try t.expect(fallback_succeeded);
    try t.expectEqual(@as(usize, 0), try stagingCount(fd, destination));
    return (try findRecovery(fd, destination, buf)) orelse error.MissingRecovery;
}

test "POSIX recency: combined sync and restore faults preserve 41 across reopen" {
    if (platform.windows) return error.SkipZigTest;
    const x = try fixture.Fixture.open("recover-word", .evicted, false, 1 << 20);
    defer x.close();
    defer resetFault();
    const fd = x.r.dir_fd;
    rowdir.writeWord(fd, "used", 41);
    var used: u64 = 0;
    try std.testing.expect(rowdir.read(fd, "used", std.mem.asBytes(&used)));
    try std.testing.expectEqual(@as(u64, 41), used);

    armFault("used");
    rowdir.writeWord(fd, "used", 42);
    var recovery_buf: [128]u8 = undefined;
    _ = try expectFaultConsumed(fd, "used", &recovery_buf);

    resetFault();
    try x.reopen(false);
    const recovery = (try findRecovery(x.r.dir_fd, "used", &recovery_buf)) orelse return error.MissingRecoveryAfterReopen;
    used = 0;
    try std.testing.expect(rowdir.read(x.r.dir_fd, recovery.ptr, std.mem.asBytes(&used)));
    try std.testing.expectEqual(@as(u64, 41), used);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.renameat(x.r.dir_fd, recovery.ptr, x.r.dir_fd, "used"));
    try rowdir.sync(x.r.dir_fd);
    used = 0;
    try std.testing.expect(rowdir.read(x.r.dir_fd, "used", std.mem.asBytes(&used)));
    try std.testing.expectEqual(@as(u64, 41), used);
}

test "POSIX recency: shared Writer replacement preserves its sealed prior file across reopen" {
    if (platform.windows) return error.SkipZigTest;
    const x = try fixture.Fixture.open("recover-writer", .evicted, false, 1 << 20);
    defer x.close();
    defer resetFault();
    const fd = x.r.dir_fd;
    const name: rows.chain.Name = @splat(9);
    const old_word: u64 = 41;
    const new_word: u64 = 42;
    var first = try rows.file.Writer.openUnique(fd, "writer", ".st", 1);
    try first.append(std.mem.asBytes(&old_word));
    _ = try first.finish(.{ .kind = @backingInt(rows.file.Kind.state), .payload = 0, .payload_hash = 0, .name = name }, &.{}, false);

    armFault("writer.st");
    var second = try rows.file.Writer.openUnique(fd, "writer", ".st", 2);
    try second.append(std.mem.asBytes(&new_word));
    try std.testing.expectError(error.RowsWrite, second.finish(.{ .kind = @backingInt(rows.file.Kind.state), .payload = 0, .payload_hash = 0, .name = name }, &.{}, false));
    second.abort();
    var recovery_buf: [128]u8 = undefined;
    _ = try expectFaultConsumed(fd, "writer.st", &recovery_buf);

    resetFault();
    try x.reopen(false);
    const recovery = (try findRecovery(x.r.dir_fd, "writer.st", &recovery_buf)) orelse return error.MissingRecoveryAfterReopen;
    try std.testing.expectEqual(@as(c_int, 0), platform.c.renameat(x.r.dir_fd, recovery.ptr, x.r.dir_fd, "writer.st"));
    try rowdir.sync(x.r.dir_fd);
    var opened = try rows.file.openAt(x.r.dir_fd, "writer.st", .state, name);
    defer opened.close();
    const stage = try rows.file.stage(std.testing.allocator, @sizeOf(u64));
    defer std.testing.allocator.free(stage);
    const payload = try rows.file.payload(&opened, stage);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&old_word), payload);
}
