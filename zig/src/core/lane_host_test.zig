//! Host memory reporting and isolated request refusal through LaneHost.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Memory = api.Memory;
const Reason = api.Reason;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Engine = api.Engine;

test "a lane host reports its backend's memory counts, and none without them" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1 });
    try std.testing.expect(host.engine().memory(false) == null);
    const Counts = struct {
        resets: u32 = 0,
        fn read(ctx: ?*anyopaque, reset_peak: bool) ?Memory {
            const c: *@This() = @ptrCast(@alignCast(ctx.?));
            if (reset_peak) c.resets += 1;
            return .{ .active = 5, .peak = if (reset_peak) 5 else 9 };
        }
    };
    var counts: Counts = .{};
    host.memory = .{ .ctx = &counts, .read = Counts.read };
    try std.testing.expectEqual(@as(u64, 9), host.engine().memory(false).?.peak);
    try std.testing.expectEqual(@as(u64, 5), host.engine().memory(true).?.peak);
    try std.testing.expectEqual(@as(u32, 1), counts.resets);
}

test "a request the backend refuses fails alone, in the backend's words" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .refuse_sampled = true };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    const Words = struct {
        fn text(_: ?*anyopaque, err: anyerror) ?[]const u8 {
            return if (err == error.SamplingRefused) "send temperature 0" else null;
        }
    };
    host.explain = .{ .text = Words.text };
    try host.start();
    defer host.stop();
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        done: ?Reason = null,
        message: []const u8 = "",
        tokens: usize = 0,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens += t.len,
                .finished => |f| {
                    b.done = f.reason;
                    b.message = f.message;
                },
                else => {},
            }
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const prompt = [_]u32{ 2, 7, 1, 8 };
    var plain: Box = .{};
    var sampled: Box = .{};
    const greedy: Request = .{ .prompt = &prompt, .max_tokens = 64 };
    const keyed: Request = .{ .prompt = &prompt, .max_tokens = 64, .sampling = .{ .seed = 3, .temperature = 0.7, .top_k = 5 } };
    const e = host.engine();
    try e.submit(1, &greedy, .{ .ctx = &plain, .event = Box.event });
    try e.submit(2, &keyed, .{ .ctx = &sampled, .event = Box.event });
    try std.testing.expectEqual(Reason.failed, sampled.wait());
    try std.testing.expectEqualStrings("send temperature 0", sampled.message);
    try std.testing.expectEqual(Reason.length, plain.wait());
    try std.testing.expectEqual(@as(usize, 64), plain.tokens);
}

test "a request the backend has no memory for yet waits for a running lane to free, then runs" {
    try waitsForMemory(false);
}

test "the same when the backend runs the prompt pass a chunk a round" {
    try waitsForMemory(true);
}

fn waitsForMemory(stepped: bool) !void {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .memory_lanes = 1, .prefill_chunks = if (stepped) 3 else 0 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, if (stepped) target.stepped() else target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        done: ?Reason = null,
        tokens: usize = 0,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens += t.len,
                .finished => |f| b.done = f.reason,
                else => {},
            }
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const prompt = [_]u32{ 2, 7, 1, 8 };
    var first: Box = .{};
    var second: Box = .{};
    const request: Request = .{ .prompt = &prompt, .max_tokens = 48 };
    const e = host.engine();
    try e.submit(1, &request, .{ .ctx = &first, .event = Box.event });
    try e.submit(2, &request, .{ .ctx = &second, .event = Box.event });
    try std.testing.expectEqual(Reason.length, first.wait());
    try std.testing.expectEqual(Reason.length, second.wait());
    try std.testing.expectEqual(@as(usize, 48), second.tokens);
}

test "a lane host serves the core's own tokens, in order, and cancels between rounds" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        tokens: std.ArrayList(u32) = .empty,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
                .finished => |f| b.done = f.reason,
                else => {},
            }
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    var box: Box = .{};
    defer box.tokens.deinit(gpa);
    const request: Request = .{ .prompt = &prompt, .max_tokens = 24 };
    const e = host.engine();
    try e.submit(1, &request, .{ .ctx = &box, .event = Box.event });
    try std.testing.expectEqual(Reason.length, box.wait());
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, &prompt);
    for (box.tokens.items) |t| {
        try std.testing.expectEqual(lanes.fake.next(history.items, null, history.items.len), t);
        try history.append(gpa, t);
    }
    try std.testing.expectEqual(@as(usize, 24), box.tokens.items.len);
    var gone: Box = .{};
    defer gone.tokens.deinit(gpa);
    const long: Request = .{ .prompt = &prompt, .max_tokens = 100000 };
    try e.submit(2, &long, .{ .ctx = &gone, .event = Box.event });
    e.cancel(2);
    try std.testing.expectEqual(Reason.cancelled, gone.wait());

    const CancelPrefill = struct {
        engine: Engine,
        id: Id,
        at: usize,

        fn call(ctx: *anyopaque, _: *lanes.Stream, chunk: usize) void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            if (chunk == c.at) c.engine.cancel(c.id);
        }
    };
    const chunked_prompt = [_]u32{ 8, 6, 7, 5, 3, 0, 9, 2, 1, 4 };
    var chunked: Box = .{};
    defer chunked.tokens.deinit(gpa);
    var prefill_cancel = CancelPrefill{ .engine = e, .id = 3, .at = 2 };
    target.prefill_chunks = 10;
    target.prefill_count = 0;
    target.prefill_hook = CancelPrefill.call;
    target.prefill_hook_ctx = &prefill_cancel;
    const chunked_request: Request = .{ .prompt = &chunked_prompt, .max_tokens = 1 };
    try e.submit(3, &chunked_request, .{ .ctx = &chunked, .event = Box.event });
    try std.testing.expectEqual(Reason.cancelled, chunked.wait());
    try std.testing.expect(target.prefill_count <= 3);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count()); // its lane released

    // the lone driver's prompt pass (gpu_round.run starts with Backend.opening), cancelled the same way
    const Lone = struct {
        be: lanes.backend.Backend,

        fn run(ctx: *anyopaque, s: *lanes.Stream, _: api.LoneHooks) anyerror!bool {
            const l: *@This() = @ptrCast(@alignCast(ctx));
            _ = try l.be.opening(gpa, s);
            return error.NotCancelled;
        }
    };
    var lone: Box = .{};
    defer lone.tokens.deinit(gpa);
    var lone_driver = Lone{ .be = target.backend() };
    host.lone = .{ .ctx = &lone_driver, .run = Lone.run };
    prefill_cancel.id = 4;
    target.prefill_count = 0;
    try e.submit(4, &chunked_request, .{ .ctx = &lone, .event = Box.event });
    try std.testing.expectEqual(Reason.cancelled, lone.wait());
    try std.testing.expect(target.prefill_count <= 3);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
}

/// A learner that takes `total` steps over a lesson, then reports it learned in that many.
pub const FakeLearner = struct {
    sink: ?api.LearnSink = null,
    steps: u32 = 0,
    total: u32 = 3,
    examples: usize = 0,

    fn emit(l: *FakeLearner, event: api.LearnEvent) void {
        l.sink.?.event(l.sink.?.ctx, &event);
    }
    pub fn begin(ctx: *anyopaque, request: *const api.LearnRequest, sink: api.LearnSink) anyerror!void {
        const l: *FakeLearner = @ptrCast(@alignCast(ctx));
        l.* = .{ .sink = sink, .total = l.total, .examples = request.train.len };
    }
    pub fn step(ctx: *anyopaque) api.Learner.Step {
        const l: *FakeLearner = @ptrCast(@alignCast(ctx));
        l.steps += 1;
        if (l.steps < l.total) return .{ .done = false, .changed = false };
        l.emit(.{ .learned = .{ .recalled = true, .steps = l.steps, .loss = 0.5 } });
        l.emit(.{ .done = .{} });
        return .{ .done = true, .changed = true };
    }
    pub fn abort(ctx: *anyopaque) void {
        const l: *FakeLearner = @ptrCast(@alignCast(ctx));
        l.emit(.{ .done = .{ .message = "aborted" } });
    }
};

/// Learn events as tags, read on the test's thread once `done` arrives.
pub const LearnBox = struct {
    mutex: std.Io.Mutex = .init,
    tags: std.ArrayList(std.meta.Tag(api.LearnEvent)) = .empty,
    steps: u32 = 0,
    done: bool = false,

    pub fn sink(b: *LearnBox) api.LearnSink {
        return .{ .ctx = b, .event = event };
    }
    fn event(ctx: *anyopaque, e: *const api.LearnEvent) void {
        const b: *LearnBox = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        b.tags.append(std.testing.allocator, e.*) catch {};
        if (e.* == .learned) b.steps = e.learned.steps;
        if (e.* == .done) b.done = true;
    }
    pub fn wait(b: *LearnBox) void {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) return;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

test "a learn request steps while the engine idles, its events in order; a host without a learner refuses" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const example: api.Example = .{ .ids = &.{ 1, 2, 3 }, .start = 2, .decide = 0 };
    const learn: api.LearnRequest = .{ .train = &.{example} };
    var refused: LearnBox = .{};
    defer refused.tags.deinit(gpa);
    var bare = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1 });
    try std.testing.expectError(error.Unsupported, bare.engine().learn(&learn, refused.sink()));
    const audit: api.LearnRequest = .{ .audit = &.{ .probe_only = true, .neurons = &.{}, .probes = &.{}, .peaks = &.{} } };
    try std.testing.expectError(error.Unsupported, bare.engine().learn(&audit, refused.sink()));

    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    var fake: FakeLearner = .{};
    host.learner = .{ .ctx = &fake, .begin = FakeLearner.begin, .step = FakeLearner.step, .abort = FakeLearner.abort };
    try std.testing.expectError(error.Unsupported, host.engine().learn(&audit, refused.sink()));
    host.learner.?.read_only_audit = true;
    host.stale.store(true, .release);
    try std.testing.expectError(error.Busy, host.engine().learn(&audit, refused.sink()));
    host.stale.store(false, .release);
    var stale_audit: LearnBox = .{};
    defer stale_audit.tags.deinit(gpa);
    try host.engine().learn(&audit, stale_audit.sink());
    host.stale.store(true, .release);
    @import("lane_host_learn.zig").step(&host);
    stale_audit.wait();
    try std.testing.expectEqualSlices(std.meta.Tag(api.LearnEvent), &.{.done}, stale_audit.tags.items);
    try std.testing.expect(host.stale.load(.acquire) and fake.examples == 0);
    host.stale.store(false, .release);
    try host.start();
    defer host.stop();
    var box: LearnBox = .{};
    defer box.tags.deinit(gpa);
    try host.engine().learn(&learn, box.sink());
    box.wait();
    try std.testing.expectEqualSlices(std.meta.Tag(api.LearnEvent), &.{ .learned, .done }, box.tags.items);
    try std.testing.expectEqual(@as(u32, 3), box.steps);
    try std.testing.expectEqual(@as(usize, 1), fake.examples);

    const Replies = struct {
        mutex: std.Io.Mutex = .init,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.mutex.lockUncancelable(std.testing.io);
            defer r.mutex.unlock(std.testing.io);
            if (e.* == .finished) r.done = e.finished.reason;
        }
    };
    var replies: Replies = .{};
    const prompt = [_]u32{ 3, 1, 4, 1, 5 };
    const request: Request = .{ .prompt = &prompt, .max_tokens = 8 };
    var again: LearnBox = .{};
    defer again.tags.deinit(gpa);
    try host.engine().learn(&learn, again.sink());
    try host.engine().submit(9, &request, .{ .ctx = &replies, .event = Replies.event });
    again.wait();
    while (true) {
        replies.mutex.lockUncancelable(std.testing.io);
        const d = replies.done;
        replies.mutex.unlock(std.testing.io);
        if (d) |r| break try std.testing.expectEqual(Reason.length, r);
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
}

test "a lane host fills prompts a chunk a round, serves their tokens, and cancels between chunks" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        tokens: std.ArrayList(u32) = .empty,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
                .finished => |f| b.done = f.reason,
                else => {},
            }
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const prompts = [2][]const u32{ &.{ 3, 1, 4, 1, 5, 9, 2, 6 }, &.{ 2, 7, 1, 8, 2, 8 } };
    var requests: [2]Request = undefined;
    var boxes: [2]Box = .{ .{}, .{} };
    defer for (&boxes) |*b| b.tokens.deinit(gpa);
    const e = host.engine();
    for (prompts, &requests, &boxes, 1..) |prompt, *r, *b, id| {
        r.* = .{ .prompt = prompt, .max_tokens = 24 };
        try e.submit(id, r, .{ .ctx = b, .event = Box.event });
    }
    for (prompts, &boxes) |prompt, *b| {
        try std.testing.expectEqual(Reason.length, b.wait());
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        try history.appendSlice(gpa, prompt);
        for (b.tokens.items) |t| {
            try std.testing.expectEqual(lanes.fake.next(history.items, null, history.items.len), t);
            try history.append(gpa, t);
        }
        try std.testing.expectEqual(@as(usize, 24), b.tokens.items.len);
    }
    try std.testing.expectEqual(@as(usize, 8), target.prefill_count);

    const CancelPrefill = struct {
        engine: Engine,
        id: Id,
        at: usize,

        fn call(ctx: *anyopaque, _: *lanes.Stream, chunk: usize) void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            if (chunk == c.at) c.engine.cancel(c.id);
        }
    };
    var chunked: Box = .{};
    defer chunked.tokens.deinit(gpa);
    var prefill_cancel = CancelPrefill{ .engine = e, .id = 3, .at = 1 };
    target.prefill_chunks = 10;
    target.prefill_count = 0;
    target.prefill_hook = CancelPrefill.call;
    target.prefill_hook_ctx = &prefill_cancel;
    try e.submit(3, &requests[0], .{ .ctx = &chunked, .event = Box.event });
    try std.testing.expectEqual(Reason.cancelled, chunked.wait());
    try std.testing.expectEqual(@as(usize, 0), chunked.tokens.items.len);
    try std.testing.expect(target.prefill_count <= 3);
    try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
}

test "a lane host hands the backend the request's history and shared prefix lengths with its stream" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1 });
    try host.start();
    defer host.stop();
    const Seen = struct {
        history: u32 = 0,
        shared: [2]u32 = .{ 0, 0 },
        done: std.atomic.Value(bool) = .init(false),
        fn prefill(ctx: *anyopaque, s: *lanes.Stream, _: usize) void {
            const seen: *@This() = @ptrCast(@alignCast(ctx));
            seen.history = s.history_len;
            @memcpy(seen.shared[0..s.shared_prefixes.len], s.shared_prefixes);
        }
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const seen: *@This() = @ptrCast(@alignCast(ctx));
            if (e.* == .finished) seen.done.store(true, .release);
        }
    };
    var seen: Seen = .{};
    target.prefill_hook = Seen.prefill;
    target.prefill_hook_ctx = &seen;
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    const shared = [_]u32{ 2, 4 };
    const request: Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 6, .shared_prefixes = &shared };
    try host.engine().submit(1, &request, .{ .ctx = &seen, .event = Seen.event });
    while (!seen.done.load(.acquire)) std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    try std.testing.expectEqual(@as(u32, 6), seen.history);
    try std.testing.expectEqualSlices(u32, &shared, &seen.shared);
}

test "a request that does not fit a shared cache pool waits, in order, until a stream leaves" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const Pool = struct {
        room: std.atomic.Value(bool) = .init(false),
        asked: std.atomic.Value(u32) = .init(0), // the last request's prompt + max_tokens the host asked about
        fn fits(ctx: *anyopaque, prompt: u32, max_tokens: u32) bool {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.asked.store(prompt + max_tokens, .monotonic);
            return p.room.load(.monotonic);
        }
        /// What the host asked about, once it has asked: a loaded machine asks late, so wait up to 5 s for it.
        fn waitAsked(p: *@This()) u32 {
            for (0..5000) |_| if (p.asked.load(.monotonic) != 0) break else std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            return p.asked.load(.monotonic);
        }
    };
    var pool: Pool = .{};
    const admit: api.Admit = .{ .ctx = &pool, .fits = Pool.fits };
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .admit = admit });
    try host.start();
    defer host.stop();
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        tokens: usize = 0,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens += t.len,
                .finished => |f| b.done = f.reason,
                else => {},
            }
        }
        fn state(b: *@This()) struct { usize, ?Reason } {
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            return .{ b.tokens, b.done };
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                if (b.state()[1]) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    const e = host.engine();
    var a: Box = .{};
    const long: Request = .{ .prompt = &prompt, .max_tokens = 100000 };
    try e.submit(1, &long, .{ .ctx = &a, .event = Box.event }); // alone: admitted although nothing fits
    while (a.state()[0] == 0) std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    var b: Box = .{};
    const short: Request = .{ .prompt = &prompt, .max_tokens = 4 };
    try e.submit(2, &short, .{ .ctx = &b, .event = Box.event });
    std.Io.sleep(std.testing.io, .fromMilliseconds(50), .awake) catch {};
    try std.testing.expectEqual(@as(usize, 0), b.state()[0]); // a lane is free, the pool is not: it waits
    try std.testing.expectEqual(@as(?Reason, null), b.state()[1]);
    try std.testing.expectEqual(@as(u32, prompt.len + 4), pool.waitAsked());
    e.cancel(1);
    try std.testing.expectEqual(Reason.cancelled, a.wait());
    try std.testing.expectEqual(Reason.length, b.wait()); // alone again: admitted
    try std.testing.expectEqual(@as(usize, 4), b.state()[0]);
}
test {
    _ = @import("lane_host_fail_test.zig");
    _ = @import("lane_host_lone_test.zig");
    _ = @import("lane_host_admit_test.zig");
    _ = @import("lane_host_ledger_test.zig");
    _ = @import("kv_ledger.zig");
    _ = @import("lane_host_recall_test.zig");
    _ = @import("lane_host_fill_test.zig");
    _ = @import("lane_host_status_test.zig");
    _ = @import("lane_host_health_test.zig");
    _ = @import("lane_host_stale_test.zig");
    _ = @import("lane_host_reuse_test.zig");
    _ = @import("lane_host_cache_lifetime_test.zig");
    _ = @import("lane_host_borrow_test.zig");
    _ = @import("lane_host_confidential_keep_test.zig");
    _ = @import("lane_host_warm_test.zig");
    _ = @import("lane_host_rows_test.zig");
    _ = @import("lane_host_many_test.zig");
    _ = @import("lane_host_prefix_test.zig");
    _ = @import("lane_host_loop_stop_test.zig");
}
