//! A backend that says why a begun stream resumed no deeper: its reason reaches the reply's stats (#3686).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

const Plan = struct {
    seqs: std.ArrayList(struct { key: usize, n: u64, done: u64 = 0 }) = .empty,
    fn self(ctx: *anyopaque) *@This() {
        return @ptrCast(@alignCast(ctx));
    }
    fn beginAdmit(_: *anyopaque) void {}
    fn admit(ctx: *anyopaque, ask: api.Rounds.Ask, _: *[]const u8) api.Rounds.Verdict {
        const p = self(ctx);
        p.seqs.append(std.testing.allocator, .{ .key = ask.key, .n = ask.prompt.len }) catch return .refuse;
        return .admit;
    }
    fn admitted(_: *anyopaque) anyerror!void {}
    fn arm(_: *anyopaque, _: usize) void {}
    fn began(_: *anyopaque, _: usize, _: bool) void {}
    fn plan(ctx: *anyopaque, pieces: *std.ArrayList(api.Rounds.Piece), finals: *std.ArrayList(usize)) anyerror!void {
        const p = self(ctx);
        pieces.clearRetainingCapacity();
        finals.clearRetainingCapacity();
        for (p.seqs.items) |*x| if (x.done < x.n - 1) {
            const start = x.done;
            x.done = @min(start + 3, x.n - 1);
            try pieces.append(std.testing.allocator, .{ .key = x.key, .start = start, .end = x.done, .save = false });
        };
        for (p.seqs.items) |*x| if (x.done == x.n - 1) {
            try finals.append(std.testing.allocator, x.key);
            x.done = x.n; // the final ends the prompt's rows: no further pieces
        };
    }
    fn left(ctx: *anyopaque, key: usize) void {
        const p = self(ctx);
        for (p.seqs.items, 0..) |x, i| if (x.key == key) {
            _ = p.seqs.orderedRemove(i);
            return;
        };
    }
    fn after(_: *anyopaque, _: f64, _: f64) void {}
};

test "a backend's begun why reaches the reply's prompt_cache stats" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.pieceBackend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1 });
    var pl: Plan = .{};
    defer pl.seqs.deinit(gpa);
    host.rounds = .{ .ctx = &pl, .vtable = &.{ .begin_admit = Plan.beginAdmit, .admit = Plan.admit, .admitted = Plan.admitted, .arm = Plan.arm, .began = Plan.began, .plan = Plan.plan, .left = Plan.left, .after = Plan.after } };
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        done: ?api.Reason = null,
        cache: ?api.prompt_cache.why.Why = null,
        fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .finished => |f| {
                    b.done = f.reason;
                    b.cache = f.stats.prompt_cache;
                },
                else => {},
            }
        }
        fn wait(b: *@This()) !void {
            for (0..10_000) |_| {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d != null) return;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
            return error.Timeout;
        }
    };
    const p1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3 };
    const r1: api.Request = .{ .prompt = &p1, .max_tokens = 4 };
    var b1: Box = .{};
    const e = host.engine();
    // cold: nothing kept shares the prompt
    target.begun_why = .{ .reason = .cold, .shared = 0, .resumed = 0 };
    try e.submit(1, &r1, .{ .ctx = &b1, .event = Box.event });
    try host.start();
    {
        errdefer host.stop();
        try b1.wait();
        const w = b1.cache.?;
        try std.testing.expectEqual(api.prompt_cache.why.Reason.cold, w.reason);
        try std.testing.expectEqual(@as(u32, 0), w.shared);
        try std.testing.expectEqual(@as(u32, 0), w.resumed);
        // a restore the backend refused: it planned 512, ran from 0
        target.begun_why = .{ .reason = .none, .shared = 512, .resumed = 512 };
        var b2: Box = .{};
        try e.submit(2, &r1, .{ .ctx = &b2, .event = Box.event });
        try b2.wait();
        const w2 = b2.cache.?;
        try std.testing.expectEqual(api.prompt_cache.why.Reason.restore_failed, w2.reason);
        try std.testing.expectEqual(@as(u32, 512), w2.shared);
        try std.testing.expectEqual(@as(u32, 0), w2.resumed);
        // a backend that does not say: no prompt_cache in the stats
        target.begun_why = null;
        var b3: Box = .{};
        try e.submit(3, &r1, .{ .ctx = &b3, .event = Box.event });
        try b3.wait();
        try std.testing.expect(b3.cache == null);
    }
    host.stop();
}
