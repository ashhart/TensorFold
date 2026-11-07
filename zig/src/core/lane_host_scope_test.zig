//! #2349: a scoped request looks up and keeps only in its scope's store; it never resumes from the shared cache, never
//! adds to it, and a scope with no store on this host fails the request instead of falling back.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const a = std.testing.allocator;

const Box = struct {
    reason: api.Reason = .failed,
    cached: usize = 0,
    sent: usize = 0, // tokens that reached the client
    said: [160]u8 = @splat(0),
    done: std.atomic.Value(bool) = .init(false),
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .prefilled => |n| b.cached = n,
            .tokens => |t| b.sent += t.len,
            .finished => |f| {
                b.reason = f.reason;
                const n = @min(f.message.len, b.said.len);
                @memcpy(b.said[0..n], f.message[0..n]);
                b.done.store(true, .release);
            },
            else => {},
        }
    }
    fn message(b: *const Box) []const u8 {
        return std.mem.sliceTo(&b.said, 0);
    }
    fn wait(b: *Box) !api.Reason {
        const began = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
        while (!b.done.load(.acquire)) {
            if (std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - began > 2 * std.time.ns_per_s) return error.RequestTimedOut;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return b.reason;
    }
};

const Snaps = struct {
    f: *lanes.fake.Fake,
    live: usize = 0,
    fn of(ctx: *anyopaque) *Snaps {
        return @ptrCast(@alignCast(ctx));
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 1;
    }
    fn save(ctx: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
        const s = of(ctx);
        const saved = try s.f.save(@ptrCast(@alignCast(owner.?)), at);
        s.live += 1;
        return saved;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
        return error.BackendRestores;
    }
    fn drop(ctx: *anyopaque, saved: pc.Saved) void {
        const s = of(ctx);
        s.live -= 1;
        s.f.drop(saved);
    }
};

fn run(host: *api.LaneHost, id: api.Id, r: *const api.Request) !Box {
    var box: Box = .{};
    try host.engine().submit(id, r, .{ .ctx = &box, .event = Box.event });
    _ = try box.wait();
    return box;
}

test "a scoped request never reaches the shared cache, and an unknown scope fails instead of falling back" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(a, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    store.most = 16;
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
    host.cache = &store;
    const scope7 = try host.scoped.open(a, &store, 7); // before the engine thread runs: scopes are engine-thread state
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();

    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const shared: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4 };
    const scoped: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4, .scope = 7 };
    const unknown: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4, .scope = 9 };

    try std.testing.expectEqual(api.Reason.length, (try run(&host, 1, &shared)).reason);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);

    // the shared cache holds this very prompt's state; the scoped request must not resume from it
    const first = try run(&host, 2, &scoped);
    try std.testing.expectEqual(api.Reason.length, first.reason);
    try std.testing.expectEqual(@as(usize, 0), first.cached);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len); // nothing scoped was added to the shared cache
    try std.testing.expectEqual(@as(usize, 1), scope7.store.entries.items.len);

    // its own next turn resumes from its own store
    const again = try run(&host, 3, &scoped);
    try std.testing.expectEqual(api.Reason.length, again.reason);
    try std.testing.expect(again.cached > 0);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);

    // an ordinary request still resumes from the shared cache only
    const plain = try run(&host, 4, &shared);
    try std.testing.expect(plain.cached > 0);

    // a scope with no store on this host: the request fails, nothing is looked up or kept anywhere
    const held = snaps.live;
    const refused = try run(&host, 5, &unknown);
    try std.testing.expectEqual(api.Reason.failed, refused.reason);
    try std.testing.expectEqual(@as(usize, 0), refused.cached);
    try std.testing.expectEqual(held, snaps.live);

    host.stop();
    stopped = true;
    try std.testing.expectEqual(@as(usize, 0), host.scoped.slots.items.len);
    try std.testing.expectEqual(store.entries.items.len, snaps.live); // the scope's states went with its store
}

/// One lane's memory for two: the scoped request is admitted, finds no memory, is requeued and later readmitted.
fn requeued(drop_while_waiting: bool) !void {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a, .memory_lanes = 1, .prefill_chunks = 12 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(a, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    store.most = 16;
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    const slot = try host.scoped.open(a, &store, 7);
    const Watch = struct {
        host: *api.LaneHost,
        store: *pc.Store,
        drop: bool,
        saw_waiter: bool = false,
        fn chunk(ctx: *anyopaque, _: *lanes.Stream, _: usize) void {
            const w: *@This() = @ptrCast(@alignCast(ctx));
            var status: api.Status = .{};
            w.host.engine().status(&status, &.{});
            if (status.waiting != 1 or w.saw_waiter) return;
            w.saw_waiter = true;
            if (w.drop) w.host.scoped.drop(a, w.store, 7); // on the engine thread, while the scoped request waits
        }
    };
    var watch: Watch = .{ .host = &host, .store = &store, .drop = drop_while_waiting };
    target.prefill_hook = Watch.chunk;
    target.prefill_hook_ctx = &watch;
    const short = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var long: [40]u32 = undefined;
    for (&long, 0..) |*t, i| t.* = @intCast(10 + i);
    const requests = [_]api.Request{
        .{ .prompt = &short, .max_tokens = 4, .drafts = false },
        .{ .prompt = &long, .max_tokens = 4, .drafts = false, .scope = 7 },
    };
    var boxes: [2]Box = .{ .{}, .{} };
    for (&requests, &boxes, 1..) |*request, *box, id| try host.engine().submit(id, request, .{ .ctx = box, .event = Box.event });
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    try std.testing.expectEqual(api.Reason.length, try boxes[0].wait());
    const scoped = try boxes[1].wait();
    try std.testing.expect(watch.saw_waiter);
    if (drop_while_waiting) {
        try std.testing.expectEqual(api.Reason.failed, scoped);
        try std.testing.expect(std.mem.indexOf(u8, boxes[1].message(), "handover_not_loaded") != null);
        try std.testing.expectEqual(@as(usize, 0), host.scoped.slots.items.len); // its last job let go of it
        try std.testing.expectEqual(@as(usize, 16), store.most); // its states went back to the shared store
    } else {
        try std.testing.expectEqual(api.Reason.length, scoped);
        try std.testing.expectEqual(@as(u32, 0), slot.refs); // one reference for the whole job, through the requeue
    }
    host.stop();
    stopped = true;
}

test "a requeued scoped request holds one reference through its readmission" {
    try requeued(false);
}

test "a scope dropped while its request waits fails the request on readmission and frees its store" {
    try requeued(true);
}

test "a scoped request whose handed-over state won't restore fails before any token" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(a, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    store.most = 16;
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
    host.cache = &store;
    const scope7 = try host.scoped.open(a, &store, 7);
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const scoped: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4, .scope = 7 };
    const kept = try run(&host, 1, &scoped);
    try std.testing.expectEqual(api.Reason.length, kept.reason);
    try std.testing.expectEqual(@as(usize, 1), scope7.store.entries.items.len);
    const shared_before = store.entries.items.len;
    const scoped_before = scope7.store.entries.items.len;
    target.refuse_restores = true; // the next restore of a kept state fails, as a corrupt or lost one would
    const refused = try run(&host, 2, &scoped);
    try std.testing.expectEqual(api.Reason.failed, refused.reason);
    try std.testing.expect(std.mem.indexOf(u8, refused.message(), "handover_not_loaded") != null);
    try std.testing.expectEqual(@as(usize, 0), refused.sent); // nothing of the fresh prefill reached the client
    try std.testing.expectEqual(shared_before, store.entries.items.len); // the fallback kept nothing, shared or scoped
    try std.testing.expect(scope7.store.entries.items.len <= scoped_before);
    target.refuse_restores = false;
    // the same request again, now with an empty store: it fails again, it does not prefill in the handover's place
    const again = try run(&host, 4, &scoped);
    try std.testing.expectEqual(api.Reason.failed, again.reason);
    try std.testing.expect(std.mem.indexOf(u8, again.message(), "handover_not_loaded") != null);
    try std.testing.expectEqual(@as(usize, 0), again.sent);
    try std.testing.expectEqual(shared_before, store.entries.items.len);
    const plain: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4 };
    target.refuse_restores = true;
    const shared = try run(&host, 3, &plain); // an ordinary request is unaffected (the shared cache holds no state for it)
    try std.testing.expectEqual(api.Reason.length, shared.reason);
    try std.testing.expect(shared.sent > 0);
    host.stop();
    stopped = true;
}
