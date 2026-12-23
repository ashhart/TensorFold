//! The order a lane host fills waiting prompts in: foreground first, then the shortest (lane_host_fill.zig).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const fill = @import("lane_host_fill.zig");
const pc = @import("prompt_cache.zig");
const Reason = api.Reason;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Engine = api.Engine;

test "a lane host fills the shortest waiting prompt first, so a short request waits on no long one" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    const Order = struct {
        mutex: std.Io.Mutex = .init,
        prefilled: [2]Id = .{ 0, 0 },
        count: usize = 0,
        done: usize = 0,
        fn event(ctx: *anyopaque, id: Id, e: *const Event) void {
            const o: *@This() = @ptrCast(@alignCast(ctx));
            o.mutex.lockUncancelable(std.testing.io);
            defer o.mutex.unlock(std.testing.io);
            switch (e.*) {
                .prefilled => {
                    o.prefilled[o.count] = id;
                    o.count += 1;
                },
                .finished => o.done += 1,
                else => {},
            }
        }
    };
    var order: Order = .{};
    const long = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3 };
    const short = [_]u32{ 2, 7, 1, 8 };
    const first: Request = .{ .prompt = &long, .max_tokens = 4 };
    const second: Request = .{ .prompt = &short, .max_tokens = 4 };
    const e = host.engine();
    // both wait before the engine thread starts: it admits them together and picks between them
    try e.submit(1, &first, .{ .ctx = &order, .event = Order.event });
    try e.submit(2, &second, .{ .ctx = &order, .event = Order.event });
    try host.start();
    defer host.stop();
    while (true) {
        order.mutex.lockUncancelable(std.testing.io);
        const d = order.done;
        order.mutex.unlock(std.testing.io);
        if (d == 2) break;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    try std.testing.expectEqualSlices(Id, &.{ 2, 1 }, &order.prefilled);
}

test "a foreground prompt arriving while a background one fills takes the next chunk" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    const Order = struct {
        mutex: std.Io.Mutex = .init,
        prefilled: [2]Id = .{ 0, 0 },
        count: usize = 0,
        done: usize = 0,
        fn event(ctx: *anyopaque, id: Id, e: *const Event) void {
            const o: *@This() = @ptrCast(@alignCast(ctx));
            o.mutex.lockUncancelable(std.testing.io);
            defer o.mutex.unlock(std.testing.io);
            switch (e.*) {
                .prefilled => {
                    o.prefilled[o.count] = id;
                    o.count += 1;
                },
                .finished => o.done += 1,
                else => {},
            }
        }
    };
    var order: Order = .{};
    const short = [_]u32{ 2, 7, 1, 8 };
    const long = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3 };
    const background: Request = .{ .prompt = &short, .max_tokens = 4, .background = true };
    const foreground: Request = .{ .prompt = &long, .max_tokens = 4 };
    const e = host.engine();
    // the background prompt's first chunk sends the foreground request: it is admitted while the other fills
    const Arrive = struct {
        engine: api.Engine,
        request: *const Request,
        order: *Order,
        sent: bool = false,
        fn call(ctx: *anyopaque, _: *lanes.Stream, _: usize) void {
            const a: *@This() = @ptrCast(@alignCast(ctx));
            if (a.sent) return;
            a.sent = true;
            a.engine.submit(2, a.request, .{ .ctx = a.order, .event = Order.event }) catch {};
        }
    };
    var arrive: Arrive = .{ .engine = e, .request = &foreground, .order = &order };
    target.prefill_hook = Arrive.call;
    target.prefill_hook_ctx = &arrive;
    try e.submit(1, &background, .{ .ctx = &order, .event = Order.event });
    try host.start();
    defer host.stop();
    while (true) {
        order.mutex.lockUncancelable(std.testing.io);
        const d = order.done;
        order.mutex.unlock(std.testing.io);
        if (d == 2) break;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    try std.testing.expectEqualSlices(Id, &.{ 2, 1 }, &order.prefilled);
}

test "short prompts admitted together all go in before a decode round, as whole passes at admission did" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 2 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 3 });
    const Count = struct {
        mutex: std.Io.Mutex = .init,
        prefilled: usize = 0,
        tokens: usize = 0,
        at_last: ?usize = null, // tokens out when the third prompt was in
        done: usize = 0,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const o: *@This() = @ptrCast(@alignCast(ctx));
            o.mutex.lockUncancelable(std.testing.io);
            defer o.mutex.unlock(std.testing.io);
            switch (e.*) {
                .prefilled => {
                    o.prefilled += 1;
                    if (o.prefilled == 3) o.at_last = o.tokens;
                },
                .tokens => |t| o.tokens += t.len,
                .finished => o.done += 1,
                else => {},
            }
        }
    };
    var count: Count = .{};
    const prompts = [3][4]u32{ .{ 2, 7, 1, 8 }, .{ 3, 1, 4, 1 }, .{ 1, 6, 1, 8 } };
    var requests: [3]Request = undefined;
    for (&requests, &prompts) |*r, *p| r.* = .{ .prompt = p, .max_tokens = 4 };
    const e = host.engine();
    for (&requests, 1..) |*r, id| try e.submit(@intCast(id), r, .{ .ctx = &count, .event = Count.event });
    try host.start();
    defer host.stop();
    while (true) {
        count.mutex.lockUncancelable(std.testing.io);
        const d = count.done;
        count.mutex.unlock(std.testing.io);
        if (d == 3) break;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    // at most the first two prompts' first tokens: no round ran between the passes
    try std.testing.expect(count.at_last.? <= 2);
}

test "status reads a filling prompt's tokens while its pass runs, and none once it ends" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1 });
    try host.start();
    defer host.stop();
    const Seen = struct {
        engine: Engine = undefined,
        lefts: std.ArrayList(u32) = .empty,
        done: std.atomic.Value(bool) = .init(false),

        fn hook(ctx: *anyopaque, _: *lanes.Stream, _: usize) void {
            const seen: *@This() = @ptrCast(@alignCast(ctx));
            var status: api.Status = .{};
            seen.engine.status(&status, &.{}); // the pass runs without the host's lock: this can read
            if (status.fill_tokens_left) |left| seen.lefts.append(gpa, left) catch {};
        }
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const seen: *@This() = @ptrCast(@alignCast(ctx));
            if (e.* == .finished) seen.done.store(true, .release);
        }
    };
    var seen: Seen = .{};
    seen.engine = host.engine();
    target.prefill_hook = Seen.hook;
    target.prefill_hook_ctx = &seen;
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    const request: Request = .{ .prompt = &prompt, .max_tokens = 4 };
    try seen.engine.submit(1, &request, .{ .ctx = &seen, .event = Seen.event });
    while (!seen.done.load(.acquire)) std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    defer seen.lefts.deinit(gpa);
    try std.testing.expect(seen.lefts.items.len >= 2); // each chunk of the pass sampled the status
    for (seen.lefts.items) |left| try std.testing.expect(left > 0 and left <= prompt.len);
    try std.testing.expect(seen.lefts.items[0] > seen.lefts.items[seen.lefts.items.len - 1]); // it counted down
    var status: api.Status = .{};
    seen.engine.status(&status, &.{});
    try std.testing.expect(status.fill_prompt_tokens == null and status.fill_tokens_left == null); // the pass is over
}

test {
    _ = @import("lane_host_fill_aging_test.zig");
    _ = @import("lane_host_arriving_test.zig");
    _ = @import("lane_host_fill_progress_test.zig");
    _ = @import("lane_host_progress_test.zig");
    _ = @import("lane_host_share_test.zig");
    _ = @import("lane_host_burst_test.zig");
    _ = @import("lane_host_service_test.zig");
    _ = @import("lane_host_srpt_test.zig");
}

test "prefill service: concurrent restored hits decode between a cold fallback's chunks" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 1 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();

    const prompt: [8000]u32 = @splat(3);
    const Snaps = struct {
        target: *lanes.fake.Fake,
        seed: []const u32 = &.{},
        fn of(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn bytes(_: *anyopaque, _: u32) u64 {
            return 1;
        }
        fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) !pc.Saved {
            const self = of(ptr);
            const saved = try gpa.create(std.ArrayList(u32));
            errdefer gpa.destroy(saved);
            saved.* = .empty;
            try saved.appendSlice(gpa, self.seed[0..at]);
            return saved;
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
            return error.BackendRestores;
        }
        fn drop(ptr: *anyopaque, saved: pc.Saved) void {
            of(ptr).target.drop(saved);
        }
    };
    var snaps: Snaps = .{ .target = &target, .seed = prompt[0 .. prompt.len - 1] };
    var store = pc.Store.init(gpa, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0, .min_gap = 0 }, 1 << 20);
    defer store.deinit();
    try std.testing.expect(store.keepBorn(prompt[0 .. prompt.len - 1], prompt.len - 1, prompt.len - 1, null, &.{}, &.{}));

    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 12 });
    host.cache = &store;
    const Trace = struct {
        mutex: std.Io.Mutex = .init,
        target: *lanes.fake.Fake,
        opened: usize = 0,
        fallback: bool = false,
        before: [11]usize = @splat(0),
        after: [11]usize = @splat(0),
        tokens: [12]usize = @splat(0),
        cached: [12]?u32 = @splat(null),
        done: usize = 0,
        fn hook(ctx: *anyopaque, _: *lanes.Stream, chunk: usize) void {
            const t: *@This() = @ptrCast(@alignCast(ctx));
            if (chunk == 0) {
                t.opened += 1;
                if (t.opened == 12) {
                    t.fallback = true;
                    t.target.refuse_restores = true;
                    t.target.prefill_chunks = 4;
                } else {
                    t.target.refuse_restores = false;
                    t.target.prefill_chunks = 1;
                }
            }
            if (t.fallback) {
                t.mutex.lockUncancelable(std.testing.io);
                if (chunk == 0) t.before = t.tokens[0..11].*;
                if (chunk == 3) t.after = t.tokens[0..11].*;
                t.mutex.unlock(std.testing.io);
            }
        }
        fn event(ctx: *anyopaque, id: Id, e: *const Event) void {
            const t: *@This() = @ptrCast(@alignCast(ctx));
            t.mutex.lockUncancelable(std.testing.io);
            defer t.mutex.unlock(std.testing.io);
            switch (e.*) {
                .prefilled => |cached| t.cached[@intCast(id - 1)] = cached,
                .tokens => |tokens| t.tokens[@intCast(id - 1)] += tokens.len,
                .finished => t.done += 1,
                else => {},
            }
        }
    };
    var trace: Trace = .{ .target = &target };
    target.prefill_hook = Trace.hook;
    target.prefill_hook_ctx = &trace;

    var cold: Request = .{ .prompt = &prompt, .max_tokens = 4, .drafts = false, .history_len = prompt.len - 1 };
    var hit: Request = .{ .prompt = &prompt, .max_tokens = 64, .drafts = false, .history_len = prompt.len - 1 };
    const e = host.engine();
    for (1..12) |id| try e.submit(@intCast(id), &hit, .{ .ctx = &trace, .event = Trace.event });
    try e.submit(12, &cold, .{ .ctx = &trace, .event = Trace.event });
    try host.start();
    defer host.stop();
    for (0..5000) |_| {
        trace.mutex.lockUncancelable(std.testing.io);
        const done = trace.done;
        trace.mutex.unlock(std.testing.io);
        if (done == 12) break;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    trace.mutex.lockUncancelable(std.testing.io);
    defer trace.mutex.unlock(std.testing.io);
    try std.testing.expectEqual(@as(usize, 12), trace.done);
    try std.testing.expect(trace.fallback);
    for (0..11) |i| {
        try std.testing.expectEqual(@as(?u32, prompt.len - 1), trace.cached[i]);
        try std.testing.expectEqual(@as(usize, 64), trace.tokens[i]);
        try std.testing.expect(trace.after[i] > trace.before[i]);
    }
    try std.testing.expectEqual(@as(?u32, 0), trace.cached[11]);
    try std.testing.expectEqual(@as(usize, 4), trace.tokens[11]);
    try std.testing.expectEqual(@as(u64, 11), store.counts.hits);
    try std.testing.expectEqual(@as(u64, 1), store.counts.failed);
}
