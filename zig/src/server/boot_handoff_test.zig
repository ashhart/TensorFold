const std = @import("std");
const early = @import("early_health.zig");
const signals = @import("stop_signals.zig");
const stopping = @import("startup_stop.zig");
const health = @import("health_test.zig");
const t = std.testing;

const Fixture = struct {
    var pending: bool = false;

    fn listening(_: u16) void {
        pending = signals.stopping() and signals.count.load(.acquire) == 1;
        _ = std.c.raise(.INT);
    }

    fn run() !u8 {
        var pipes: [2]c_int = undefined;
        if (std.c.pipe(&pipes) != 0) return error.PipeFailed;
        defer _ = std.c.close(pipes[1]);
        var problem: []const u8 = "";
        var e: early.Early = .{
            .state = .{ .started_ms = 0 },
            .listener = .{ .fd = pipes[0] },
            .keys = try @import("auth.zig").Store.init(t.allocator, &.{}, "", null, false, &problem),
            .browser = .{},
            .gpa = t.allocator,
            .io = t.io,
        };
        defer e.deinit();
        try e.start();
        stopping.serving.store(true, .release);
        _ = std.c.raise(.TERM);
        var engine: health.Idle = .{};
        var text: health.Bytes = .{};
        const result = @import("serve.zig").run(t.allocator, t.io, .{ .host = "127.0.0.1", .port = 0 }, .{
            .early = &e,
            .engine = engine.engine(),
            .text = text.text(),
            .served = "m",
            .listener = e.listener,
            .on_listen = listening,
        });
        try t.expect(e.handed);
        try t.expect(e.thread == null);
        return result;
    }
};

test "boot progress integration: serve run retains a pending stop through listener handoff" {
    if (comptime @import("sys").windows) return error.SkipZigTest;
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    defer signals.reset();
    Fixture.pending = false;
    try t.expectEqual(@as(u8, 0), try stopping.run(t.io, Fixture.run, .{}));
    try t.expect(Fixture.pending);
    try t.expectEqual(@as(u32, 2), signals.count.load(.acquire));
}
