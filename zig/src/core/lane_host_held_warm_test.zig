//! Held warm passes stay bounded while foreground work never lets the engine go idle.
const std = @import("std");
const api = @import("engine_api.zig");
const lanes = @import("lanes");
const ends = @import("lane_host_end.zig");
const warm = @import("lane_host_warm.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Request = api.Request;
const t = std.testing;

/// A host that never runs: its queue holds what `submit` leaves there, and each finished id is recorded.
const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake = .{ .gpa = t.allocator },
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine = undefined,
    host: LaneHost = undefined,
    ended: std.ArrayList(api.Id) = .empty,

    fn init(r: *Rig) !void {
        r.* = .{ .cfg = try lanes.Config.init(t.allocator, .{}, 1, 0) };
        r.core = lanes.Engine.init(t.allocator, &r.cfg, r.target.backend(), r.clock.clock());
        r.host = LaneHost.init(t.allocator, t.io, &r.core, .{ .lanes = 1, .warm_turns = true });
    }

    fn deinit(r: *Rig) void {
        for (r.host.queued.items) |job| t.allocator.destroy(job);
        r.host.queued.deinit(t.allocator);
        r.host.cancels.deinit(t.allocator);
        r.ended.deinit(t.allocator);
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(t.allocator);
    }

    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const r: *Rig = @ptrCast(@alignCast(ctx));
        if (e.* != .finished) return;
        t.expectEqual(api.Reason.cancelled, e.finished.reason) catch unreachable;
        r.ended.append(t.allocator, id) catch unreachable;
    }

    /// Submits `request` as `id`, then ends what that cancelled as the engine thread does between rounds.
    fn submit(r: *Rig, id: api.Id, request: *const Request) !void {
        try r.host.engine().submit(id, request, .{ .ctx = r, .event = event });
        ends.takeCancels(&r.host);
    }

    fn expectQueued(r: *const Rig, ids: []const api.Id) !void {
        try t.expectEqual(ids.len, r.host.queued.items.len);
        for (ids, r.host.queued.items) |id, job| try t.expectEqual(id, job.id);
    }
};

fn pass(prompt: []const u32) Request {
    return .{ .prompt = prompt, .max_tokens = 0, .background = true };
}

test "held warm: a conversation's newer pass ends its older one and leaves every other job queued" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const turn1 = pass(&.{ 1, 2, 3 });
    const turn2 = pass(&.{ 1, 2, 3, 4, 5 });
    const other = pass(&.{ 1, 2, 9 });
    var salted = turn1;
    salted.salted = true;
    salted.cache_salt = 7;
    var scoped = turn1;
    scoped.scope = 7;
    const chat: Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 4 };
    const batch: Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 4, .background = true };
    for ([_]*const Request{ &chat, &turn1, &other, &salted, &scoped, &batch }, 1..) |request, id| try r.submit(id, request);
    try r.expectQueued(&.{ 1, 2, 3, 4, 5, 6 });

    try r.submit(7, &turn2);
    try r.expectQueued(&.{ 1, 3, 4, 5, 6, 7 });
    try t.expectEqualSlices(api.Id, &.{2}, r.ended.items);
}

test "held warm: an image conversation's pass is matched by its cache key, not its placeholders" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var cat = pass(&.{ 1, 0, 0 });
    cat.cache_key = &.{ 1, 50, 51 };
    var dog = pass(&.{ 1, 0, 0, 4 });
    dog.cache_key = &.{ 1, 60, 61, 4 };
    try r.submit(1, &cat);
    try r.submit(2, &dog);
    try r.expectQueued(&.{ 1, 2 });
}

test "held warm: distinct conversations never queue more than the bound, and the oldest passes go first" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const over = 5;
    var prompts: [warm.held_most + over][1]u32 = undefined;
    var requests: [prompts.len]Request = undefined;
    for (&prompts, &requests, 1..) |*prompt, *request, id| {
        prompt.* = .{@intCast(id)};
        request.* = pass(prompt);
        try r.submit(id, request);
        try t.expect(r.host.queued.items.len <= warm.held_most);
    }
    try t.expectEqual(@as(usize, warm.held_most), r.host.queued.items.len);
    try t.expectEqualSlices(api.Id, &.{ 1, 2, 3, 4, 5 }, r.ended.items);
}
