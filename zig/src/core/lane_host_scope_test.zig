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
    done: std.atomic.Value(bool) = .init(false),
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .prefilled => |n| b.cached = n,
            .finished => |f| {
                b.reason = f.reason;
                b.done.store(true, .release);
            },
            else => {},
        }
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
