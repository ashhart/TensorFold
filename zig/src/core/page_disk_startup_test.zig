//! File-tier startup rejects identity aliases and reclaims crash debris under the writer lock.
const std = @import("std");
const fs = @import("page_disk_files.zig");
const file = @import("rows_file.zig");
const sys = @import("sys");
const clock = @import("rows_io.zig");
const t = std.testing;
const limits: fs.Limits = .{ .cap = 1024, .daily = 1 << 20, .floor = 0 };
const id = "0123456789abcdef";
const other = "fedcba9876543210";
const stem = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
fn startup(root: []const u8, dir: []const u8) !void {
    const rz = try z(root);
    defer t.allocator.free(rz);
    const dz = try z(dir);
    defer t.allocator.free(dz);
    try fs.prepare(rz, dz);
}
fn z(text: []const u8) ![:0]u8 {
    return t.allocator.dupeSentinel(u8, text, 0);
}
fn wait(flag: *std.atomic.Value(bool)) !void {
    const until = clock.nowNs() + 5 * std.time.ns_per_s;
    while (!flag.load(.acquire)) {
        if (clock.nowNs() > until) return error.StartupTimeout;
        clock.nap();
    }
}
test "page disk: startup refuses existing regular and symlink identity components" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    for ([_]bool{ false, true }) |link| for ([_]bool{ false, true }) |intermediate| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(root);
        if (link) {
            try tmp.dir.createDir(t.io, "real", .default_dir);
            const name = try std.fmt.allocPrintSentinel(t.allocator, "{s}/bad", .{root}, 0);
            defer t.allocator.free(name);
            try t.expectEqual(@as(c_int, 0), sys.c.symlink("real", name));
        } else try tmp.dir.writeFile(t.io, .{ .sub_path = "bad", .data = "keep" });
        const dir = try std.fmt.allocPrint(t.allocator, "{s}/bad{s}", .{ root, if (intermediate) "/identity" else "" });
        defer t.allocator.free(dir);
        if (startup(root, dir)) |_| {
            return error.TestUnexpectedResult;
        } else |err| try t.expectEqual(error.PageDiskDirectory, err);
    };
}
test "page disk: restart removes only page tier temporary files before cap admission in every identity" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, id, .default_dir);
    try tmp.dir.createDir(t.io, other, .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = id ++ "/" ++ stem ++ ".pblk.a.part", .data = &@as([4096]u8, @splat(7)) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = other ++ "/" ++ stem ++ ".pst.abcdef.part", .data = &@as([4096]u8, @splat(8)) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = id ++ "/unrelated.part", .data = "keep" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = id ++ "/" ++ stem ++ ".pblk", .data = "published" });
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const dir = try std.fmt.allocPrintSentinel(t.allocator, "{s}/{s}", .{ root, id }, 0);
    defer t.allocator.free(dir);
    try startup(root, dir);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, id ++ "/" ++ stem ++ ".pblk.a.part", .{}));
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, other ++ "/" ++ stem ++ ".pst.abcdef.part", .{}));
    try tmp.dir.access(t.io, id ++ "/unrelated.part", .{});
    try tmp.dir.access(t.io, id ++ "/" ++ stem ++ ".pblk", .{});
    const rz = try z(root);
    defer t.allocator.free(rz);
    try fs.write(rz, dir, limits, @splat(1), .block, 4, 0, &@as([16]u8, @splat(3)), &.{}, 15);
    var got = try fs.read(dir, @splat(1), .block, 4, 16);
    defer got.deinit();
    try t.expectEqualSlices(u8, &@as([16]u8, @splat(3)), got.bytes[0..got.len]);
}
const Start = struct {
    root: []const u8,
    dir: []const u8,
    entered: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    failure: ?anyerror = null,
    fn run(s: *Start) void {
        s.entered.store(true, .release);
        startup(s.root, s.dir) catch |err| {
            s.failure = err;
        };
        s.done.store(true, .release);
    }
};
test "page disk: another startup cannot unlink an active writer temporary while its root lock is held" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const rz = try z(root);
    defer t.allocator.free(rz);
    const dir = try std.fmt.allocPrintSentinel(t.allocator, "{s}/{s}", .{ root, id }, 0);
    defer t.allocator.free(dir);
    try fs.mkdir(dir);
    const lock = try fs.rootLock(rz);
    var held = true;
    defer if (held) fs.unlock(lock);
    const dir_fd = try @import("rows_dir.zig").openPath(dir);
    defer @import("rows_dir.zig").close(dir_fd);
    var writer = try file.Writer.openUnique(dir_fd, stem, ".pblk", 1);
    defer writer.abort();
    try writer.append("active");
    var start: Start = .{ .root = root, .dir = dir };
    const thread = try std.Thread.spawn(.{}, Start.run, .{&start});
    defer {
        if (held) {
            fs.unlock(lock);
            held = false;
        }
        thread.join();
    }
    try wait(&start.entered);
    std.Io.sleep(t.io, .fromMilliseconds(30), .awake) catch {};
    const blocked = !start.done.load(.acquire);
    const exists = blk: {
        tmp.dir.access(t.io, id ++ "/" ++ stem ++ ".pblk.1.part", .{}) catch break :blk false;
        break :blk true;
    };
    _ = try writer.finish(.{ .kind = 1, .payload = 0, .payload_hash = 0, .name = @splat(0xaa) }, &.{}, true);
    fs.unlock(lock);
    held = false;
    try wait(&start.done);
    try t.expect(start.failure == null);
    try t.expect(blocked and exists);
    try tmp.dir.access(t.io, id ++ "/" ++ stem ++ ".pblk", .{});
}

test "page disk: production root lock APIs link on every target" {
    std.mem.doNotOptimizeAway(&fs.rootLock);
    std.mem.doNotOptimizeAway(&fs.unlock);
}

test "page disk: Windows keeps the unsupported page tier refused" {
    if (@import("builtin").os.tag != .windows) return error.SkipZigTest;
    try t.expectError(error.PageDiskPlatform, fs.mkdir("unused"));
    try t.expectError(error.PageDiskPlatform, fs.write("unused", "unused", limits, @splat(0), .block, 0, 0, "", "", 0));
}
