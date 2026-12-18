//! GLM Metal warm-turn host tests: pre-begin yield, mid-pass handoff, bit-exact Turn-2 resume and invalidation.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("../../core/engine_api.zig");
const fill = @import("prefill.zig");
const harness = @import("prefill_harness.zig");
const Fake = harness.Fake;
const Stream = lanes.Stream;
const a = std.testing.allocator;

const Flag = struct {
    on: bool = false,
    fn check(p: *anyopaque) bool {
        return @as(*@This(), @ptrCast(@alignCast(p))).on;
    }
};

const FakeSnaps = struct {
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
        const f: *Fake = @ptrCast(@alignCast(ptr));
        return f.target.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {
        return error.BackendRestores;
    }
    fn drop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const f: *Fake = @ptrCast(@alignCast(ptr));
        f.target.drop(saved);
    }
};

const RunBox = struct {
    mutex: std.Io.Mutex = .init,
    done: ?api.Reason = null,
    cached: u32 = 0,
    tokens: std.ArrayList(u32) = .empty,
    bad: bool = false,

    fn deinit(b: *@This()) void {
        b.tokens.deinit(a);
    }
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |c| b.cached = c,
            .tokens => |ts| b.tokens.appendSlice(a, ts) catch {
                b.bad = true;
            },
            .finished => |f| b.done = f.reason,
            else => {},
        }
    }
    fn wait(b: *@This()) api.Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

test "glm prefill: yielded warm pass stops before beginPrompt and snapshot restore; cancel wins" {
    var f: Fake = .{};
    defer f.deinit();
    var kept: std.ArrayList(u32) = .empty;
    defer kept.deinit(a);
    try kept.appendSlice(a, &.{ 3, 1, 4, 1 });
    const ids = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    var yield_flag: Flag = .{ .on = true };
    var cancel_flag: Flag = .{ .on = false };
    var s = try Stream.init(a, .{
        .id = "warm-yield",
        .prompt = &ids,
        .max_new = 0,
        .chunks = &.{4},
        .yield_check = .{ .ptr = &yield_flag, .check = Flag.check },
        .cancel_check = .{ .ptr = &cancel_flag, .check = Flag.check },
        .reuse = .{ .saved = &kept, .at = 4 },
    });
    defer s.deinit(a);
    try std.testing.expectError(error.Yielded, fill.step(&f, &s, 0));
    try std.testing.expectEqual(@as(usize, 0), f.begins);
    try std.testing.expectEqual(@as(usize, 0), f.filling.count());
    try std.testing.expectEqual(@as(u32, 0), s.cached);
    try std.testing.expectEqual(@as(u32, 4), s.fill_at.load(.monotonic));
    cancel_flag.on = true;
    try std.testing.expectError(error.Cancelled, fill.step(&f, &s, 0));
    try std.testing.expectEqual(@as(usize, 0), f.begins);
    cancel_flag.on = false;
    yield_flag.on = false;
    try std.testing.expect(try fill.step(&f, &s, 0));
    try std.testing.expectEqual(@as(usize, 1), f.begins);
    try std.testing.expectEqual(@as(u32, 4), s.cached);
    f.abortPrompt(&s);
}

test "glm prefill: mid-pass yield keeps completed prefix for exact handoff; chunk errors do not" {
    const Kept = struct {
        rows: std.ArrayList(u32) = .empty,
        at: u32 = 0,
        calls: usize = 0,
        fn interrupted(ctx: *anyopaque, s: *Stream, at: u32) void {
            const k: *@This() = @ptrCast(@alignCast(ctx));
            k.calls += 1;
            k.rows.clearRetainingCapacity();
            k.rows.appendSlice(a, s.prompt()[0..at]) catch unreachable;
            k.at = at;
        }
    };
    var f: Fake = .{};
    defer f.deinit();
    var kept: Kept = .{};
    defer kept.rows.deinit(a);
    var yield_flag: Flag = .{};
    const ids = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    var warm = try Stream.init(a, .{
        .id = "warm-mid",
        .prompt = &ids,
        .max_new = 0,
        .chunks = &.{ 4, 6 },
        .yield_check = .{ .ptr = &yield_flag, .check = Flag.check },
        .reuse = .{ .hook = .{ .ptr = &kept, .at = Kept.interrupted, .interrupted = Kept.interrupted } },
    });
    defer warm.deinit(a);
    try std.testing.expect(!try fill.step(&f, &warm, 0));
    try std.testing.expectEqual(@as(u32, 4), warm.fill_at.load(.monotonic));
    yield_flag.on = true;
    try std.testing.expectError(error.Yielded, fill.step(&f, &warm, 0));
    try std.testing.expectEqual(@as(usize, 1), kept.calls);
    try std.testing.expectEqual(@as(u32, 4), kept.at);
    try std.testing.expectEqual(@as(usize, 0), f.filling.count());

    var resumed = try Stream.init(a, .{ .id = "fg", .prompt = &ids, .max_new = 4, .chunks = &.{ 4, 6 } });
    defer resumed.deinit(a);
    resumed.reuse.saved = &kept.rows;
    resumed.reuse.at = kept.at;
    while (!try fill.step(&f, &resumed, 0)) {}
    try std.testing.expectEqual(@as(u32, 4), resumed.cached);
    try std.testing.expectEqualSlices(u32, &ids, f.target.lanes.get(&resumed).?.history.items);
    f.abortPrompt(&resumed);

    yield_flag.on = false;
    var failed = try Stream.init(a, .{
        .id = "fail",
        .prompt = &ids,
        .max_new = 0,
        .chunks = &.{4},
        .yield_check = .{ .ptr = &yield_flag, .check = Flag.check },
        .reuse = .{ .hook = .{ .ptr = &kept, .at = Kept.interrupted, .interrupted = Kept.interrupted } },
    });
    defer failed.deinit(a);
    try std.testing.expect(!try fill.step(&f, &failed, 0));
    f.fail_chunk = true;
    const calls_before = kept.calls;
    try std.testing.expectError(error.GpuFailed, fill.step(&f, &failed, 0));
    try std.testing.expectEqual(calls_before, kept.calls);
    try std.testing.expectEqual(@as(usize, 0), f.filling.count());
}

fn coldTokens(prompt: []const u32, sampling: ?lanes.Sampling, max_new: u32, cuts: []const u32) ![]u32 {
    var f: Fake = .{};
    defer f.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .streams_exact = true, .batch_rows = 8, .max_streams = 2, .draft_streams = true, .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 32, .ms = 32 } } }, 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, f.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2, .prefill_step = 16384 });
    try host.start();
    defer host.stop();
    var box: RunBox = .{};
    defer box.deinit();
    const req: api.Request = .{ .prompt = prompt, .max_tokens = max_new, .sampling = sampling, .chunks = cuts };
    try host.engine().submit(1, &req, .{ .ctx = &box, .event = RunBox.event });
    try std.testing.expectEqual(api.Reason.length, box.wait());
    try std.testing.expect(!box.bad and box.cached == 0);
    return a.dupe(u32, box.tokens.items);
}

test "glm prefill: warm turn captures past reply, resumes bit-exact on Turn 2, yields and invalidates cleanly" {
    const samplings = [_]?lanes.Sampling{ null, .{ .seed = 1235, .temperature = 1.0 } };
    for (samplings) |sampling| {
        var f: Fake = .{};
        defer f.deinit();
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 4, .hidden_rows = true, .streams_exact = true, .batch_rows = 8, .max_streams = 2, .draft_streams = true, .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 32, .ms = 32 } } }, 8, 7);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, f.backend(), clock.clock());
        defer core.deinit();
        const rules: api.prompt_cache.Rules = .{ .lookahead = 1, .planned = true, .min_prompt = 0, .warm = .waits, .warm_usable = true };
        var store = api.prompt_cache.Store.init(a, .{ .ptr = &f, .vtable = &.{ .bytes = FakeSnaps.bytes, .save = FakeSnaps.save, .restore = FakeSnaps.restore, .drop = FakeSnaps.drop } }, rules, 1 << 20);
        defer store.deinit();
        var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2, .prefill_step = 16384, .prompt_cache = true, .warm_turns = true });
        host.cache = &store;
        host.warm_quiet = 10 * std.time.ns_per_ms;
        try host.start();
        defer host.stop();

        var p1: [24]u32 = undefined;
        for (&p1, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % 97);
        var b1: RunBox = .{};
        defer b1.deinit();
        const req1: api.Request = .{ .prompt = &p1, .max_tokens = 16, .sampling = sampling, .history_len = 16, .chunks = &.{ 8, 16 } };
        try host.engine().submit(1, &req1, .{ .ctx = &b1, .event = RunBox.event });
        try std.testing.expectEqual(api.Reason.length, b1.wait());
        try std.testing.expect(!b1.bad and b1.cached == 0 and b1.tokens.items.len == 16);

        var warm_ids: std.ArrayList(u32) = .empty;
        defer warm_ids.deinit(a);
        try warm_ids.appendSlice(a, &p1);
        try warm_ids.appendSlice(a, b1.tokens.items);
        try warm_ids.appendSlice(a, &.{ 70, 71, 72, 73 });
        const reply_cut: u32 = @intCast(warm_ids.items.len - 2);
        const warm_cuts = [_]u32{ 8, 16, 24, reply_cut };
        var b_warm: RunBox = .{};
        defer b_warm.deinit();
        const warm_req: api.Request = .{ .prompt = warm_ids.items, .max_tokens = 0, .background = true, .born = @intCast(p1.len), .history_len = @intCast(warm_ids.items.len), .chunks = &warm_cuts };
        try host.engine().submit(2, &warm_req, .{ .ctx = &b_warm, .event = RunBox.event });
        try std.testing.expectEqual(api.Reason.length, b_warm.wait());
        try std.testing.expect(!b_warm.bad);

        var p2: std.ArrayList(u32) = .empty;
        defer p2.deinit(a);
        try p2.appendSlice(a, warm_ids.items);
        try p2.appendSlice(a, &.{ 81, 82, 83, 84, 85, 86 });
        const cold = try coldTokens(p2.items, sampling, 16, &warm_cuts);
        defer a.free(cold);

        var b2: RunBox = .{};
        defer b2.deinit();
        const req2: api.Request = .{ .prompt = p2.items, .max_tokens = 16, .sampling = sampling, .history_len = @intCast(warm_ids.items.len), .chunks = &warm_cuts };
        try host.engine().submit(3, &req2, .{ .ctx = &b2, .event = RunBox.event });
        try std.testing.expectEqual(api.Reason.length, b2.wait());
        try std.testing.expect(!b2.bad);
        try std.testing.expectEqual(reply_cut, b2.cached);
        try std.testing.expect(b2.cached > p1.len);
        try std.testing.expectEqualSlices(u32, cold, b2.tokens.items);

        // Invalidate every cached entry: next Turn-2 run falls back to cold prefill with bit-exact tokens.
        for (store.entries.items) |e| store.expired(e.saved);
        var b3: RunBox = .{};
        defer b3.deinit();
        try host.engine().submit(4, &req2, .{ .ctx = &b3, .event = RunBox.event });
        try std.testing.expectEqual(api.Reason.length, b3.wait());
        try std.testing.expect(!b3.bad and b3.cached == 0);
        try std.testing.expectEqualSlices(u32, cold, b3.tokens.items);
    }
}

test "glm prefill: live foreground arrival during a warm pass preempts cleanly via LaneHost" {
    var f: Fake = .{};
    defer f.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true, .streams_exact = true }, 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, f.backend(), clock.clock());
    defer core.deinit();
    const rules: api.prompt_cache.Rules = .{ .lookahead = 1, .planned = true, .min_prompt = 0, .warm = .waits, .warm_usable = true };
    var store = api.prompt_cache.Store.init(a, .{ .ptr = &f, .vtable = &.{ .bytes = FakeSnaps.bytes, .save = FakeSnaps.save, .restore = FakeSnaps.restore, .drop = FakeSnaps.drop } }, rules, 1 << 20);
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2, .prefill_step = 16384, .prompt_cache = true, .warm_turns = true });
    host.cache = &store;
    host.warm_quiet = 1 * std.time.ns_per_ms;

    var prompt: [32]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(10 + i);
    const cuts = [_]u32{ 8, 16, 24 };
    var warm_box: RunBox = .{};
    defer warm_box.deinit();
    var fg_box: RunBox = .{};
    defer fg_box.deinit();
    const fg_req: api.Request = .{ .prompt = prompt[0..20], .max_tokens = 8, .chunks = &.{ 8, 16 } };
    const Arrival = struct {
        engine: api.Engine,
        req: *const api.Request,
        box: *RunBox,
        sent: bool = false,
        fn onChunk(ctx: *anyopaque, s: *Stream) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            if (p.sent or s.max_new != 0) return;
            p.sent = true;
            p.engine.submit(2, p.req, .{ .ctx = p.box, .event = RunBox.event }) catch {};
        }
    };
    var arrival: Arrival = .{ .engine = host.engine(), .req = &fg_req, .box = &fg_box };
    f.chunk_hook = Arrival.onChunk;
    f.chunk_ctx = &arrival;
    try host.start();
    defer host.stop();

    const warm_req: api.Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true, .history_len = prompt.len, .chunks = &cuts };
    try host.engine().submit(1, &warm_req, .{ .ctx = &warm_box, .event = RunBox.event });
    try std.testing.expectEqual(api.Reason.cancelled, warm_box.wait());
    try std.testing.expectEqual(api.Reason.length, fg_box.wait());
    try std.testing.expect(!fg_box.bad and fg_box.tokens.items.len == 8);
    try std.testing.expect(host.load.yields >= 1);
}
