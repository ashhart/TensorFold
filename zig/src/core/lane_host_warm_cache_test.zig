//! Idle warming uses spare cache room without displacing foreground resumptions.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const queue = @import("lane_cache_queue.zig");
const fixture = @import("rows_async_fixture.zig");
const fake = @import("rows_fake.zig");
const scope = @import("lane_host_scope_test.zig");
const t = std.testing;
const a = t.allocator;

const Host = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine,
    host: api.LaneHost,

    fn init(store: ?*pc.Store) !*Host {
        const x = try a.create(Host);
        errdefer a.destroy(x);
        x.* = .{ .cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7), .target = .{ .gpa = a }, .core = undefined, .host = undefined };
        x.core = lanes.Engine.init(a, &x.cfg, x.target.backend(), x.clock.clock());
        x.host = api.LaneHost.init(a, t.io, &x.core, .{ .lanes = 1, .warm_turns = true, .prompt_cache = true });
        x.host.cache = store;
        return x;
    }

    fn deinit(x: *Host) void {
        x.core.deinit();
        x.target.deinit();
        x.cfg.deinit(a);
        a.destroy(x);
    }
};

test "warm cache: queued disk restore preserves newer foreground states under byte and slot pressure" {
    for ([_]bool{ false, true }) |slots| {
        const x = try fixture.Fixture.open("idle-warm-cache", .off, true, 1 << 20);
        defer x.close();
        const old = fixture.prompt(1);
        const hot = fixture.prompt(2);
        const newest = fixture.prompt(3);
        try x.keep(&old, 600);
        while (pc.rows.write.step(x.r)) {}
        try t.expectEqual(@as(usize, 1), x.r.states.items.len);
        x.s.remove(0); // the old conversation survives only on disk
        const h = try Host.init(&x.s);
        defer h.deinit();
        defer h.host.queued.deinit(a);
        const request: api.Request = .{ .prompt = &old, .history_len = 1000, .max_tokens = 0, .background = true };
        var job: api.LaneHost.Job = .{ .host = &h.host, .id = 1, .request = &request, .sink = undefined };
        try h.host.queued.append(a, &job);
        try x.keep(&hot, 1000);
        try x.keep(&newest, 1000); // foreground work finishes while the old warm waits
        if (slots) x.s.most = 2 else x.s.budget = x.s.held;
        const held = x.s.held;
        const lookup = try queue.lookup(&h.host, &job);
        defer a.free(lookup.marks);
        defer if (lookup.entry) |e| x.s.release(e);
        try t.expectEqual(@as(u64, 0), x.s.counts.evicted);
        try t.expectEqual(@as(u64, 0), x.r.counts.reads);
        try t.expect(lookup.entry == null);
        try t.expectEqual(@as(usize, 0), lookup.marks.len);
        try t.expectEqual(held, x.s.held);
        try t.expect(x.s.find(&hot, &.{}, &.{}) != null);
        try t.expect(x.s.find(&newest, &.{}, &.{}) != null);
        try t.expectEqual(@as(u64, 0), job.cache_promise.bytes);
        try t.expectEqual(@as(usize, 0), job.cache_promise.slots);
        x.f.prompt = &old;
        try t.expectEqual(fake.fresh(&old), x.f.pass(&x.s, .{}));

        // Foreground admission still restores the same disk state and may evict to do so (#10865).
        h.host.queued.clearRetainingCapacity();
        const foreground: api.Request = .{ .prompt = &old, .max_tokens = 4 };
        job.request = &foreground;
        const resumed = try queue.lookup(&h.host, &job);
        defer a.free(resumed.marks);
        const e = resumed.entry orelse return error.DiskStateNotRestored;
        try t.expectEqual(@as(u32, 600), e.at);
        try x.s.family.vtable.restore(x.s.family.ptr, null, e.saved);
        x.s.resumed(e, &old, true);
        try t.expect(x.s.counts.evicted > 0);
        try t.expectEqual(@as(u64, 1), x.r.counts.reads);
        try t.expectEqual(fake.fresh(&old), x.f.pass(&x.s, .{ .from = e.at }));
        try t.expect(x.f.restored_ok);
    }
}

test "warm cache: planned and interrupted keeps cannot evict foreground states" {
    const Mode = enum { other, continued, salt, deeper };
    for ([_]Mode{ .other, .continued, .salt, .deeper }) |mode| {
        const x = try fixture.Fixture.open("idle-warm-keeps", .off, true, 1 << 20);
        defer x.close();
        const old = fixture.prompt(4);
        const other = fixture.prompt(5);
        var continued: [1101]u32 = undefined;
        @memcpy(continued[0..old.len], &old);
        continued[old.len] = 7;
        const hot: []const u32 = switch (mode) {
            .other => &other,
            .continued => &continued,
            .salt, .deeper => &old,
        };
        x.s.salt = if (mode == .salt) 17 else 0;
        try x.keep(hot, 1000);
        x.s.salt = 0;
        x.s.budget = x.s.held;
        const h = try Host.init(&x.s);
        defer h.deinit();
        const request: api.Request = .{ .prompt = &old, .max_tokens = 0, .background = true };
        var job: api.LaneHost.Job = .{ .host = &h.host, .id = 1, .request = &request, .sink = undefined, .marks = &.{600} };
        x.f.prompt = &old;
        x.f.at = 600;
        queue.keep(&h.host, &job, undefined, 600);
        try t.expectEqual(@as(u64, 0), x.s.counts.evicted);
        queue.interrupted(&h.host, &job, undefined, 600);
        try t.expectEqual(@as(u64, 0), x.s.counts.evicted);
        try t.expectEqual(@as(u64, 0), x.s.counts.failed);
        x.s.salt = if (mode == .salt) 17 else 0;
        try t.expect(x.s.find(hot, &.{}, &.{}) != null);
    }
}

test "warm cache: final unmarked keep preserves a full foreground cache and warms into free room" {
    for ([_]bool{ false, true }) |room| {
        const h = try Host.init(null);
        defer h.deinit();
        var snaps: scope.Snaps = .{ .f = &h.target };
        var store = pc.Store.init(a, snaps.family(), .{ .min_prompt = 0 }, if (room) 2 else 1);
        defer store.deinit();
        h.host.cache = &store;
        const hot = [_]u32{ 1, 2, 3, 4, 5, 6 };
        const old = [_]u32{ 11, 12, 13, 14, 15, 16 };
        {
            try h.host.start();
            defer h.host.stop();
            const fg: api.Request = .{ .prompt = &hot, .history_len = 4, .max_tokens = 4 };
            try t.expectEqual(api.Reason.length, (try scope.run(&h.host, 1, &fg)).reason);
            const warm: api.Request = .{ .prompt = &old, .max_tokens = 0, .background = true };
            try t.expectEqual(api.Reason.length, (try scope.run(&h.host, 2, &warm)).reason);
        }
        try t.expectEqual(@as(u64, 0), store.counts.evicted);
        try t.expect(store.find(&hot, &.{}, &.{}) != null);
        const following = [_]u32{ 11, 12, 13, 14, 15, 16, 17 };
        const warmed = store.find(&following, &.{}, &.{});
        if (room) try t.expectEqual(@as(u32, old.len), warmed.?.at) else try t.expect(warmed == null);
    }
}
