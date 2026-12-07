//! keep_seconds under --confidential-keep-seconds: opt-in keep/resume, deadline expiry, wipe (#6460).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const a = std.testing.allocator;

const Reply = struct {
    mutex: std.Io.Mutex = .init,
    ids: std.ArrayList(u32) = .empty,
    cached: ?u32 = null,
    reason: ?api.Reason = null,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const r: *Reply = @ptrCast(@alignCast(ctx));
        r.mutex.lockUncancelable(std.testing.io);
        defer r.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |c| r.cached = c,
            .tokens => |t| r.ids.appendSlice(a, t) catch {},
            .finished => |f| r.reason = f.reason,
            else => {},
        }
    }

    fn wait(r: *Reply) !api.Reason {
        const began = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
        while (true) {
            r.mutex.lockUncancelable(std.testing.io);
            const done = r.reason;
            r.mutex.unlock(std.testing.io);
            if (done) |reason| return reason;
            const now = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
            if (now - began > 2 * std.time.ns_per_s) return error.RequestTimedOut;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

/// The fake target's states, each as large as the whole budget, so the cache holds one at a time.
const Snaps = struct {
    f: *lanes.fake.Fake,

    fn of(ctx: *anyopaque) *Snaps {
        return @ptrCast(@alignCast(ctx));
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 100;
    }
    fn save(ctx: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
        return of(ctx).f.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
        return error.BackendRestores;
    }
    fn drop(ctx: *anyopaque, saved: pc.Saved) void {
        of(ctx).f.drop(saved);
    }
};

const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock,
    core: lanes.Engine,
    snaps: Snaps,
    store: pc.Store,
    host: api.LaneHost,

    fn open(r: *Rig) !void {
        r.cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = a, .prefill_chunks = 3 };
        r.clock = .{};
        r.snaps = .{ .f = &r.target };
        r.core = lanes.Engine.init(a, &r.cfg, r.target.stepped(), r.clock.clock());
        const vtable: pc.Snapshots.VTable = .{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop };
        r.store = pc.Store.init(a, .{ .ptr = &r.snaps, .vtable = &vtable }, .{ .min_prompt = 0 }, 100);
        r.store.confidential_keep = true;
        r.host = api.LaneHost.init(a, std.testing.io, &r.core, .{ .lanes = 2 });
        r.host.cache = &r.store;
    }

    fn close(r: *Rig) void {
        r.host.stop();
        r.store.deinit();
        r.core.deinit();
        r.cfg.deinit(a);
        r.target.deinit();
    }

    fn run(r: *Rig, id: u64, request: *const api.Request) !Reply {
        var reply: Reply = .{};
        errdefer reply.ids.deinit(a);
        try r.host.engine().submit(id, request, .{ .ctx = &reply, .event = Reply.event });
        _ = try reply.wait();
        return reply;
    }
};

test "confidential keep: only a request that asks keep_seconds keeps or resumes" {
    var r: Rig = undefined;
    try Rig.open(&r);
    try r.host.start();
    defer r.close();
    const pa = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const keep: api.Request = .{ .prompt = &pa, .max_tokens = 2, .history_len = 4, .keep_s = 30 };
    const cold: api.Request = .{ .prompt = &pa, .max_tokens = 2, .history_len = 4 }; // keep_s 0: opts out
    var got = try r.run(1, &keep);
    try std.testing.expectEqual(api.Reason.length, got.reason.?);
    got.ids.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), r.store.entries.items.len); // it kept its state at 4 tokens
    try std.testing.expect(r.store.entries.items[0].deadline_ms != 0);
    const lookups0 = r.store.counts.hits + r.store.counts.misses + r.store.counts.lookup_failed;
    got = try r.run(2, &cold);
    try std.testing.expectEqual(api.Reason.length, got.reason.?);
    got.ids.deinit(a);
    try std.testing.expectEqual(lookups0, r.store.counts.hits + r.store.counts.misses + r.store.counts.lookup_failed); // no lookup ran
    try std.testing.expectEqual(@as(usize, 1), r.store.entries.items.len); // and it kept nothing of its own
}

test "confidential keep: a deeper keep stamps only the states it kept, not the resumed one" {
    var r: Rig = undefined;
    try Rig.open(&r);
    try r.host.start();
    defer r.close();
    const pa = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const req: api.Request = .{ .prompt = &pa, .max_tokens = 2, .history_len = 4, .keep_s = 30 };
    var got = try r.run(1, &req);
    got.ids.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), r.store.entries.items.len);
    const resumed_deadline = r.store.entries.items[0].deadline_ms;
    const longer = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const next: api.Request = .{ .prompt = &longer, .max_tokens = 2, .history_len = 4, .keep_s = 60 };
    got = try r.run(1, &next);
    got.ids.deinit(a);
    try std.testing.expect(r.store.entries.items.len >= 1);
    for (r.store.entries.items) |e| try std.testing.expect(e.deadline_ms != 0); // every kept state is bounded
    try std.testing.expectEqual(resumed_deadline, r.store.entries.items[0].deadline_ms); // the resumed state keeps its own
}

test "confidential keep: a state past its keep_seconds is dropped before the next lookup, never served" {
    var r: Rig = undefined;
    try Rig.open(&r);
    try r.host.start();
    defer r.close();
    const pa = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const req: api.Request = .{ .prompt = &pa, .max_tokens = 2, .history_len = 4, .keep_s = 30 };
    var got = try r.run(1, &req);
    got.ids.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), r.store.entries.items.len);
    r.store.entries.items[0].deadline_ms = 1; // its keep_seconds have passed
    got = try r.run(2, &req);
    got.ids.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), r.store.entries.items.len); // only the second request's own keep
    const entry = r.store.entries.items[0];
    try std.testing.expect(entry.deadline_ms > 1); // a fresh deadline, so the stale state went first
}

const fill = @import("lane_host_fill.zig");

test "confidential keep: a lent state past its deadline reborrows null and fills cold" {
    const pa = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a, .prefill_chunks = 3 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(a, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0 }, 100);
    defer store.deinit();
    store.confidential_keep = true;
    const req: api.Request = .{ .prompt = &pa, .max_tokens = 2, .history_len = 4, .keep_s = 30 };
    { // its first pass keeps the state at 4 tokens, deadline-stamped
        var h = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
        h.cache = &store;
        try h.start();
        defer h.stop();
        var reply: Reply = .{};
        try h.engine().submit(1, &req, .{ .ctx = &reply, .event = Reply.event });
        _ = try reply.wait();
        reply.ids.deinit(a);
    }
    var h = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 }); // its steps run on this thread
    h.cache = &store;
    defer h.stop();
    var reply: Reply = .{};
    try h.engine().submit(2, &req, .{ .ctx = &reply, .event = Reply.event });
    try std.testing.expect(h.admitOne());
    const job = h.filling.items[0];
    const lent = job.lent orelse return error.NotLent; // admitted on the kept state, lent back until its first call
    store.entries.items[0].deadline_ms = 1; // keep_seconds passed while it waited in the fill queue
    _ = fill.step(&h, 0); // the reborrow sweep expires and reclaims it; the lookup falls back cold
    try std.testing.expectEqual(@as(u32, 0), job.stream.reuse.at);
    for (store.entries.items) |e| try std.testing.expect(e.serial != lent); // an expired state is never served again
    try h.start();
    _ = try reply.wait();
    reply.ids.deinit(a);
}

test "confidential keep: an idle host reclaims a kept state within a sweep interval" {
    var r: Rig = undefined;
    try Rig.open(&r);
    try r.host.start();
    defer r.close();
    const pa = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const req: api.Request = .{ .prompt = &pa, .max_tokens = 2, .history_len = 4, .keep_s = 30 };
    var got = try r.run(1, &req);
    got.ids.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), r.store.entries.items.len);
    r.store.entries.items[0].deadline_ms = 1; // its keep_seconds have passed
    std.Io.sleep(std.testing.io, .fromMilliseconds(400), .awake) catch {}; // the 100 ms idle loop collects it
    try std.testing.expectEqual(@as(usize, 0), r.store.entries.items.len);
}
