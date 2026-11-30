//! #1594 step 2b under the reservation guard: a winning pull's dropped marks give their promised room back.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const queue = @import("lane_cache_queue.zig");
const remote = @import("lane_remote.zig");
const Kept = @import("lane_remote_test.zig").Kept;
const t = std.testing;

/// Another machine's prefill of `at` tokens; its storage is this struct, dropped once.
const Pull = struct {
    at: u32,
    drops: u32 = 0,
    running: std.atomic.Value(u32) = .init(0),

    fn wants(ptr: *anyopaque, _: u64, cached: u64) bool {
        const p: *Pull = @ptrCast(@alignCast(ptr));
        return p.at > cached;
    }
    fn fill(ptr: *anyopaque, _: []const u32, _: u64) anyerror!?remote.Filled {
        const p: *Pull = @ptrCast(@alignCast(ptr));
        return .{ .saved = p, .at = p.at };
    }
    fn drop(ptr: *anyopaque, _: pc.Saved) void {
        const p: *Pull = @ptrCast(@alignCast(ptr));
        p.drops += 1;
    }
};

fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

test "remote prefix: a winning pull gives back the promise for the marks it drops, and a later admission uses it" {
    const six = [_]u32{ 11, 12, 13, 14, 15, 16 };
    const other = [_]u32{ 21, 22, 23, 24, 25, 26 };
    for ([_]bool{ true, false }) |keep| {
        var cfg = try lanes.Config.init(t.allocator, .{}, 2, 0);
        defer cfg.deinit(t.allocator);
        var fake: lanes.fake.Fake = .{ .gpa = t.allocator };
        defer fake.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(t.allocator, &cfg, fake.backend(), clock.clock());
        defer core.deinit();
        var none: u8 = 0;
        // room for two 64-byte states: the first pass's two marks promise all of it
        var store = pc.Store.init(t.allocator, .{ .ptr = &none, .vtable = &.{ .bytes = Kept.bytes, .save = Kept.save, .restore = Kept.restore, .drop = Kept.drop } }, .{ .min_prompt = 0, .min_gap = 0 }, 128);
        defer store.deinit();
        var host = api.LaneHost.init(t.allocator, t.io, &core, .{ .lanes = 2 });
        defer host.admitted.deinit(t.allocator);
        defer host.queued.deinit(t.allocator);
        host.cache = &store;
        var pull: Pull = .{ .at = 4 };
        host.handoff.remote = .{ .ptr = &pull, .wants = Pull.wants, .fill = Pull.fill, .drop = Pull.drop, .running = &pull.running };
        host.handoff.keep_remote = keep;
        // a shared block's cut at 2 below the pull, and the history's end at 5 past it
        const first: api.Request = .{ .prompt = &six, .max_tokens = 1, .history_len = 5, .shared_prefixes = &.{2} };
        const next: api.Request = .{ .prompt = &other, .max_tokens = 1, .history_len = 4 };
        var job: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &first, .sink = .{ .ctx = &none, .event = event } };
        var later: api.LaneHost.Job = .{ .host = &host, .id = 2, .request = &next, .sink = .{ .ctx = &none, .event = event } };
        try host.queued.append(t.allocator, &job);
        remote.queue(&host);
        errdefer remote.drop(&job);
        while (pull.running.load(.acquire) > 0) std.atomic.spinLoopHint(); // the fill lands on its own thread
        host.queued.clearRetainingCapacity();
        try host.admitted.append(t.allocator, &job);
        const l = try queue.lookup(&host, &job);
        defer t.allocator.free(l.marks);
        try t.expectEqualSlices(u32, &.{ 2, 5 }, l.marks);
        try t.expectEqual(@as(u64, 128), job.cache_promise.bytes);
        var reuse: lanes.stream.Reuse = .{ .marks = l.marks, .hook = .{ .ptr = &job, .at = api.LaneHost.Job.kept } };
        remote.use(&host, &job, &reuse); // the pull at 4 beats the empty lookup
        try t.expect(reuse.pulled and reuse.at == 4);
        try t.expectEqual(@as(usize, if (keep) 1 else 0), reuse.marks.len); // 2 goes either way; 5 stays with keeping on
        try t.expectEqual(@as(u64, if (keep) 64 else 0), job.cache_promise.bytes);
        try t.expectEqual(@as(usize, if (keep) 1 else 0), job.cache_promise.slots);
        const found = try queue.lookup(&host, &later);
        defer t.allocator.free(found.marks);
        try t.expectEqualSlices(u32, &.{4}, found.marks); // the room the dropped mark held
        remote.drop(&job);
        try t.expectEqual(@as(u32, 1), pull.drops);
    }
}
