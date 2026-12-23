//! Prompts that arrive together open knowing how many share their rounds (Engine.arriving, Config.shared_most).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const fill = @import("lane_host_fill.zig");
const t = std.testing;

fn sink(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

/// The first drafts of `n` streams, in the order they open: all admitted before the first fills, or one at a time.
fn firstDrafts(n: usize, together: bool, most: u32) ![4]u32 {
    const gpa = t.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .allocate_shared_drafts = true, .shared_most = most }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 4 });
    defer {
        @import("lane_host_end.zig").closeAll(&host);
        host.stop();
    }
    const prompts = [4][3]u32{ .{ 3, 1, 4 }, .{ 2, 7, 1 }, .{ 1, 6, 1 }, .{ 5, 7, 7 } };
    var requests: [4]api.Request = undefined;
    for (requests[0..n], prompts[0..n], 0..) |*r, *p, i| {
        r.* = .{ .prompt = p, .max_tokens = 64 };
        try host.engine().submit(@intCast(1 + i), r, .{ .ctx = &host, .event = sink });
        try t.expect(host.admitOne());
        if (!together) while (host.filling.items.len > 0) {
            _ = fill.step(&host, 0);
        };
    }
    while (host.filling.items.len > 0) _ = fill.step(&host, 0);
    var out: [4]u32 = @splat(0);
    try t.expectEqual(n, core.live.items.len);
    for (core.live.items, out[0..n]) |s, *d| d.* = s.next.?.count;
    return out;
}

test "lane host arriving: a burst past shared_most opens without first drafts; one within it, or unlimited, drafts" {
    for ([_]struct { n: usize, together: bool, most: u32, drafted: usize }{
        .{ .n = 4, .together = true, .most = 2, .drafted = 0 },
        .{ .n = 4, .together = false, .most = 2, .drafted = 2 }, // the first two could not know of the others
        .{ .n = 2, .together = true, .most = 2, .drafted = 2 },
        .{ .n = 4, .together = true, .most = 0, .drafted = 4 },
    }) |c| {
        const got = try firstDrafts(c.n, c.together, c.most);
        for (got[0..c.n], 0..) |d, i| try t.expectEqual(i < c.drafted, d > 0);
    }
}

const Reply = struct {
    drafted: u64 = 0,
    done: std.atomic.Value(bool) = .init(false),
    fn event(p: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const r: *Reply = @ptrCast(@alignCast(p));
        if (ev.* != .finished) return;
        r.drafted = ev.finished.stats.drafted;
        r.done.store(true, .release);
    }
};

test "lane host arriving: once every prompt is open, the rounds count the live streams alone and draft" {
    const gpa = t.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .allocate_shared_drafts = true, .shared_most = 2, .copy_drafts = false, .shared_costs = &.{.{ .width = 1, .ms = 1 }} }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2 });
    const requests = [2]api.Request{ .{ .prompt = &.{ 3, 1, 4 }, .max_tokens = 64 }, .{ .prompt = &.{ 2, 7, 1 }, .max_tokens = 64 } };
    var replies: [2]Reply = .{ .{}, .{} };
    for (&requests, &replies, 1..) |*r, *b, id| try host.engine().submit(@intCast(id), r, .{ .ctx = b, .event = Reply.event });
    try host.start();
    defer host.stop();
    for (&replies) |*r| {
        for (0..10_000) |_| {
            if (r.done.load(.acquire)) break;
            try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
        } else return error.WorkerTimedOut;
        try t.expect(r.drafted > 16); // its first drafts are four
    }
}
