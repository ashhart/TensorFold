//! Real descriptors, bounded process lifetime and cleanup controls for the shared capacity files.
const std = @import("std");
const t = std.testing;
const Credits = @import("cache_credits.zig").Credits;
const Io = std.Io;

pub fn setup(dir: Io.Dir) !void {
    try dir.writeFile(t.io, .{ .sub_path = "layout", .data = "TFPOOL1 1 3 1\n" });
    for ([_][]const u8{ "demand", "unit-0", "unit-1", "unit-2" }) |name|
        try dir.writeFile(t.io, .{ .sub_path = name, .data = "" });
}

test "cache credits: C1 descriptors independently carry nonblock and close-on-exec" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try setup(tmp.dir);
    var c = try Credits.open(t.io, tmp.dir);
    defer c.close();
    const nonblock: u32 = @bitCast(std.posix.O{ .NONBLOCK = true });
    for ([_]Io.File{ c.config, c.demand, c.units[0].file, c.units[1].file, c.units[2].file }) |file| {
        const flags = std.c.fcntl(file.handle, std.c.F.GETFL);
        try t.expect(flags >= 0 and @as(u32, @intCast(flags)) & nonblock != 0);
        try t.expect(std.c.fcntl(file.handle, std.c.F.GETFD) & 1 != 0);
    }
}

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.posix.mode_t) c_int;

fn refuse(dir: Io.Dir) !void {
    if (Credits.open(t.io, dir)) |opened| {
        var c = opened;
        c.close();
        return error.InvalidFileAccepted;
    } else |_| {}
}

test "cache credits: C1 every file role rejects symlinks, directories, FIFOs and hard links" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    for ([_][]const u8{ "layout", "demand", "unit-2" }) |name| for (0..4) |kind| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try setup(tmp.dir);
        try tmp.dir.deleteFile(t.io, name);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "target", .data = "TFPOOL1 1 3 1\n" });
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(root);
        const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/{s}", .{ root, name }, 0);
        defer t.allocator.free(path);
        const target = try std.fmt.allocPrintSentinel(t.allocator, "{s}/target", .{root}, 0);
        defer t.allocator.free(target);
        switch (kind) {
            0 => try tmp.dir.symLink(t.io, "target", name, .{}),
            1 => try tmp.dir.createDir(t.io, name, .default_dir),
            2 => try t.expectEqual(@as(c_int, 0), mkfifo(path, 0o600)),
            3 => try t.expectEqual(@as(c_int, 0), std.c.link(target, path)),
            else => unreachable,
        }
        try refuse(tmp.dir);
    };
}

fn descriptors() usize {
    var count: usize = 0;
    for (0..2048) |fd| if (std.c.fcntl(@as(c_int, @intCast(fd)), std.c.F.GETFD) >= 0) {
        count += 1;
    };
    return count;
}

test "cache credits: failed late opens release every acquired descriptor and layout lock" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try setup(tmp.dir);
    var warm = try Credits.open(t.io, tmp.dir);
    warm.close();
    try tmp.dir.deleteFile(t.io, "unit-2");
    const before = descriptors();
    for (0..32) |_| try t.expectError(error.FileNotFound, Credits.open(t.io, tmp.dir));
    try t.expectEqual(before, descriptors());
    const layout = try tmp.dir.openFile(t.io, "layout", .{});
    defer layout.close(t.io);
    try t.expect(try layout.tryLock(t.io, .exclusive));
}

fn child(dir: Io.Dir, ready: c_int, abrupt: bool) noreturn {
    var threaded: Io.Threaded = .init(std.heap.page_allocator, .{});
    var c = Credits.open(threaded.io(), dir) catch std.c._exit(2);
    if (!(c.obtain(3, 0) catch std.c._exit(3))) std.c._exit(4);
    if (std.c.write(ready, "R", 1) != 1) std.c._exit(5);
    if (!abrupt) std.c._exit(0);
    while (true) _ = std.c.nanosleep(&.{ .sec = 1, .nsec = 0 }, null);
}

test "cache credits: another process owns units until normal exit or SIGKILL releases them" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    for ([_]bool{ false, true }) |abrupt| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try setup(tmp.dir);
        var parent = try Credits.open(t.io, tmp.dir);
        defer parent.close();
        var pipe: [2]c_int = undefined;
        if (std.c.pipe(&pipe) != 0) return error.PipeFailed;
        const pid = std.c.fork();
        if (pid < 0) return error.ForkFailed;
        if (pid == 0) {
            _ = std.c.close(pipe[0]);
            child(tmp.dir, pipe[1], abrupt);
        }
        _ = std.c.close(pipe[1]);
        defer _ = std.c.close(pipe[0]);
        var reaped = false;
        defer if (!reaped) {
            _ = std.c.kill(pid, .KILL);
            var status: c_int = 0;
            _ = std.c.waitpid(pid, &status, 0);
        };
        var polls = [_]std.posix.pollfd{.{ .fd = pipe[0], .events = std.posix.POLL.IN, .revents = 0 }};
        try t.expect(try std.posix.poll(&polls, 3000) > 0);
        var byte: [1]u8 = undefined;
        try t.expectEqual(@as(isize, 1), std.c.read(pipe[0], &byte, 1));
        try t.expectEqual(@as(u8, 'R'), byte[0]);
        if (abrupt) {
            try t.expect(!try parent.obtain(1, 0));
            try t.expectEqual(@as(c_int, 0), std.c.kill(pid, .KILL));
        }
        var status: c_int = 0;
        try t.expectEqual(pid, std.c.waitpid(pid, &status, 0));
        reaped = true;
        try t.expect(try parent.obtain(3, 0));
        var peer = try Credits.open(t.io, tmp.dir);
        defer peer.close();
        try t.expect(!try peer.obtain(1, 0));
    }
}
