const std = @import("std");
const boot = @import("core").boot_progress;
const early = @import("early_health.zig");
const signals = @import("stop_signals.zig");
const stopping = @import("startup_stop.zig");
const cancellation = @import("checkpoint_cli").pull.cancellation;
const t = std.testing;

const Fixture = struct {
    cancelled: bool = false,
    joined: bool = false,
    path_removed: bool = false,
    fd: c_int = -1,

    fn run(f: *Fixture, phase: boot.Phase, sig: std.c.SIG) !u8 {
        var pipes: [2]c_int = undefined;
        if (std.c.pipe(&pipes) != 0) return error.PipeFailed;
        defer _ = std.c.close(pipes[1]);
        f.fd = pipes[0];
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "boot.sock", .data = "owned inode fixture" });
        const path = try tmp.dir.realPathFileAlloc(t.io, "boot.sock", t.allocator);
        defer t.allocator.free(path);
        const endpoint = try t.allocator.dupeSentinel(u8, path, 0);
        defer t.allocator.free(endpoint);
        const meta = @import("file_meta.zig").meta(-1, endpoint) orelse return error.StatFailed;
        var problem: []const u8 = "";
        var e: early.Early = .{
            .state = .{ .started_ms = 0 },
            .listener = .{ .fd = pipes[0], .unix_path = endpoint, .unix_file = .{ meta.dev, meta.ino } },
            .keys = try @import("auth.zig").Store.init(t.allocator, &.{}, "", null, false, &problem),
            .browser = .{},
            .gpa = t.allocator,
            .io = t.io,
        };
        defer {
            e.deinit();
            f.joined = e.thread == null;
            f.path_removed = std.c.access(endpoint, std.c.F_OK) != 0;
        }
        try e.start();
        _ = e.state.transition(phase);
        const resource = try t.allocator.alloc(u8, 4096);
        defer t.allocator.free(resource);
        const previous = cancellation.active.swap(signals.stopping, .acq_rel);
        defer cancellation.active.store(previous, .release);
        try t.expectEqual(@as(c_int, 0), std.c.raise(sig));
        try t.expectError(error.Canceled, cancellation.check(t.io));
        std.Io.sleep(t.io, .fromSeconds(2), .awake) catch |err| {
            f.cancelled = err == error.Canceled;
            return err;
        };
        return 19;
    }
};

test "boot progress integration: stop during download and shard load cancels I/O and joins the listener" {
    if (comptime @import("sys").windows) return error.SkipZigTest;
    defer signals.reset();
    for ([_]boot.Phase{ .downloading, .loading_shards }) |phase| {
        for ([_]std.c.SIG{ .TERM, .INT }) |sig| {
            var fixture: Fixture = .{};
            try t.expectEqual(@as(u8, 0), try stopping.run(t.io, Fixture.run, .{ &fixture, phase, sig }));
            try t.expect(fixture.cancelled);
            try t.expect(fixture.joined);
            try t.expect(fixture.path_removed);
            try t.expect(std.c.fcntl(fixture.fd, std.c.F.GETFD) < 0);
            try t.expect(boot.active.load(.acquire) == null);
            try t.expect(cancellation.active.load(.acquire) == null);
            try t.expect(signals.stopping());
            try t.expectEqual(@as(u32, 1), signals.count.load(.acquire));
        }
    }
}

test "boot progress integration: serving preserves a stop pending across handoff and a second signal" {
    if (comptime @import("sys").windows) return error.SkipZigTest;
    defer signals.reset();
    signals.reset();
    const Scope = struct {
        fn run() !u8 {
            stopping.serving.store(true, .release);
            try t.expectEqual(@as(c_int, 0), std.c.raise(.TERM));
            signals.prepare(true);
            try t.expect(signals.stopping());
            try t.expectEqualStrings("SIGTERM", signals.stopName());
            try t.expectEqual(@as(u32, 1), signals.count.load(.acquire));
            try t.expectEqual(@as(c_int, 0), std.c.raise(.INT));
            try t.expectEqual(@as(u32, 2), signals.count.load(.acquire));
            try t.expectEqualStrings("SIGINT", signals.stopName());
            return 0;
        }
    };
    _ = try stopping.run(t.io, Scope.run, .{});
    signals.prepare(false);
    try t.expect(!signals.stopping());
    try t.expectEqual(@as(u32, 0), signals.count.load(.acquire));
}

test "boot progress integration: cancellation unwinds both parallel startup branches" {
    if (comptime @import("sys").windows) return error.SkipZigTest;
    defer signals.reset();
    const Pair = struct {
        freed: std.atomic.Value(u32) = .init(0),
        cancelled: bool = false,
        text_cancelled: std.atomic.Value(bool) = .init(false),
        const Self = @This();
        const Text = struct {
            owner: *Self,
            data: []u8,
            pub fn deinit(text: @This()) void {
                t.allocator.free(text.data);
                _ = text.owner.freed.fetchAdd(1, .acq_rel);
            }
        };
        const Engine = struct { ctx: *anyopaque, close: *const fn (*anyopaque) void };
        fn load(pair: *@This()) !Text {
            const text: Text = .{ .owner = pair, .data = try t.allocator.alloc(u8, 64) };
            errdefer text.deinit();
            std.Io.sleep(t.io, .fromSeconds(2), .awake) catch |err| {
                pair.text_cancelled.store(err == error.Canceled, .release);
                return err;
            };
            return text;
        }
        fn open(_: *@This()) !?Engine {
            _ = std.c.raise(.TERM);
            try std.Io.sleep(t.io, .fromSeconds(2), .awake);
            return null;
        }
        fn run(pair: *@This()) !u8 {
            _ = @import("startup.zig").both(t.io, load, .{pair}, open, .{pair}) catch |err| {
                pair.cancelled = err == error.Canceled;
                return err;
            };
            return 19;
        }
    };
    var pair: Pair = .{};
    _ = try stopping.run(t.io, Pair.run, .{&pair});
    try t.expect(pair.cancelled);
    try t.expect(pair.text_cancelled.load(.acquire));
    try t.expectEqual(@as(u32, 1), pair.freed.load(.acquire));
}
