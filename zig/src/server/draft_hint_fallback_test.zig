//! Hint state transitions release the production host's lone driver without changing target tokens.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const fixture = @import("draft_hint_fixture.zig");
const config = fixture.config;
const a = std.testing.allocator;
const io = std.testing.io;
const prompt = [_]u32{ 3, 1, 4, 1, 5, 9 };
const bound = 8;

const Rig = struct {
    cfg: lanes.Config = undefined,
    target: lanes.fake.Fake = .{ .gpa = a },
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine = undefined,
    host: api.LaneHost = undefined,
    calls: usize = 0,
    tokens: std.ArrayList(u32) = .empty,
    done: std.atomic.Value(bool) = .init(false),
    reason: api.Reason = .failed,
    stopped: bool = false,

    fn init(r: *Rig) !void {
        r.* = .{};
        r.cfg = try config(false);
        r.core = lanes.Engine.init(a, &r.cfg, r.target.backend(), r.clock.clock());
        r.host = api.LaneHost.init(a, io, &r.core, .{ .lanes = 1 });
        r.host.lone = .{ .ctx = r, .run = drive, .resumes = true, .sampled = true };
    }
    fn deinit(r: *Rig) void {
        r.stop();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(a);
        r.tokens.deinit(a);
    }
    fn stop(r: *Rig) void {
        if (!r.stopped) r.host.stop();
        r.stopped = true;
    }
    fn event(p: *anyopaque, _: api.Id, e: *const api.Event) void {
        const r: *Rig = @ptrCast(@alignCast(p));
        switch (e.*) {
            .tokens => |t| r.tokens.appendSlice(a, t) catch @panic("test allocation"),
            .finished => |f| {
                r.reason = f.reason;
                r.done.store(true, .release);
            },
            else => {},
        }
    }
    fn submit(r: *Rig, request: *const api.Request) !void {
        try r.host.engine().submit(1, request, .{ .ctx = r, .event = event });
    }
    fn drive(p: *anyopaque, s: *lanes.Stream, hooks: api.LoneHooks) !bool {
        const r: *Rig = @ptrCast(@alignCast(p));
        try std.testing.expect(hooks.resumed);
        r.calls += 1;
        while (!s.finished) {
            if (hooks.yield(hooks.ctx)) return true;
            s.cache_len += 1;
            const b = r.target.backend();
            const t = try b.read(try b.queue(s, .{ .value = s.pending.? }, s.cache_len));
            _ = try s.commit(a, &.{t}, &.{});
            s.pending = t;
            hooks.committed(hooks.ctx);
        }
        r.target.backend().release(s);
        return false;
    }
    fn wait(r: *Rig) !void {
        const deadline = std.Io.Clock.awake.now(io).toNanoseconds() + 10 * std.time.ns_per_s;
        while (!r.done.load(.acquire)) {
            if (std.Io.Clock.awake.now(io).toNanoseconds() > deadline) return error.NoHandoff;
            try std.Io.sleep(io, .fromMilliseconds(1), .awake);
        }
    }
};

const Mode = enum { waiting, empty, completed };

test "serving draft hint: waiting prose hands off within bounded rounds with exact greedy and seeded tokens" {
    try handoff(.waiting);
}

test "serving draft hint: an empty proposer hands off within bounded rounds with exact greedy and seeded tokens" {
    try handoff(.empty);
}

test "serving draft hint: a completed envelope hands off with exact greedy and seeded continuation tokens" {
    try handoff(.completed);
}

fn handoff(mode: Mode) !void {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    for ([_]?api.Sampling{ null, .{ .seed = 1729, .temperature = 0.8, .top_k = 12 } }) |sampling| {
        var baseline: Rig = undefined;
        try baseline.init();
        defer baseline.deinit();
        var request: api.Request = .{ .prompt = &prompt, .max_tokens = 40, .sampling = sampling, .drafts = false };
        try baseline.submit(&request);
        const base_job = baseline.host.takeJob().job;
        _ = baseline.host.setup(base_job) orelse return error.StreamNotOpened;
        try baseline.core.addStream(&base_job.stream);
        while (baseline.core.activeCount() > 0) try baseline.core.step();
        _ = baseline.host.deliver(base_job);
        {
            var g: fixture.Grammar = .{ .wrong = mode != .completed, .empty = mode == .empty, .want = baseline.tokens.items[1..3] };
            var c = g.compiler();
            var err: [512]u8 = undefined;
            const compiled = try c.compile(io, .structural_tag, "{}", &err);
            defer compiled.free();
            request.drafts = true;
            request.draft_hint = .{ .compiled = compiled, .after = if (mode == .waiting) 1000 else baseline.tokens.items[0] };
            var r: Rig = undefined;
            try r.init();
            defer r.deinit();
            try r.host.start();
            try r.submit(&request);
            try r.wait();
            r.stop();
            try std.testing.expectEqual(@as(usize, 1), r.calls);
            try std.testing.expectEqual(api.Reason.length, r.reason);
            try std.testing.expectEqualSlices(u32, baseline.tokens.items, r.tokens.items);
            if (mode == .completed) try std.testing.expect(g.draft_calls > 0) else try std.testing.expectEqual(@as(usize, if (mode == .empty) bound else 0), g.draft_calls);
            try std.testing.expectEqual(g.created, g.freed);
        }
    }
}

test "serving draft hint: late opener activates before fallback and completion never rearms on another opener" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var g: fixture.Grammar = .{ .want = &.{42} };
    var c = g.compiler();
    var err: [512]u8 = undefined;
    const compiled = try c.compile(io, .structural_tag, "{}", &err);
    defer compiled.free();
    const request: api.Request = .{ .prompt = &prompt, .max_tokens = 40, .draft_hint = .{ .compiled = compiled, .after = 28 } };
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    try r.submit(&request);
    const job = r.host.takeJob().job;
    _ = r.host.setup(job) orelse return error.StreamNotOpened;
    errdefer _ = r.host.cancel(job);
    const s = &job.stream;
    for (0..bound - 1) |_| {
        var p: lanes.windows.Plan = .{ .stream = s, .position = 0, .kind = .none };
        try lanes.draft_hint.attach(&r.core, &p);
        try std.testing.expect(!r.host.startsAlone(job));
    }
    _ = try s.commit(a, &.{28}, &.{});
    var p: lanes.windows.Plan = .{ .stream = s, .position = 0, .kind = .none };
    try lanes.draft_hint.attach(&r.core, &p);
    try std.testing.expectEqualSlices(u32, &.{42}, p.tokens);
    _ = try s.commit(a, &.{42}, &.{});
    try std.testing.expect(r.host.startsAlone(job));
    _ = try s.commit(a, &.{28}, &.{});
    try std.testing.expect(!s.draft_hint.?.active);
    try std.testing.expect(r.host.startsAlone(job));
    _ = r.host.cancel(job);
}

test "serving draft hint: unsupported tree plans release the lone driver without changing the plan" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var g: fixture.Grammar = .{ .wrong = true };
    var c = g.compiler();
    var err: [512]u8 = undefined;
    const compiled = try c.compile(io, .structural_tag, "{}", &err);
    defer compiled.free();
    const request: api.Request = .{ .prompt = &prompt, .max_tokens = 40, .draft_hint = .{ .compiled = compiled, .after = 28 } };
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    try r.submit(&request);
    const job = r.host.takeJob().job;
    _ = r.host.setup(job) orelse return error.StreamNotOpened;
    errdefer _ = r.host.cancel(job);
    _ = try job.stream.commit(a, &.{28}, &.{});
    for (0..bound) |i| {
        var p: lanes.windows.Plan = .{ .stream = &job.stream, .position = 0, .kind = .head, .tokens = &.{ 1, 2 }, .parents = &.{ -1, -1 } };
        try lanes.draft_hint.attach(&r.core, &p);
        try std.testing.expectEqual(i + 1 == bound, r.host.startsAlone(job));
        try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, p.tokens);
        try std.testing.expectEqualSlices(i32, &.{ -1, -1 }, p.parents.?);
        try std.testing.expectEqual(@as(u32, 0), p.hint_from);
        try std.testing.expectEqual(@as(usize, 0), p.masks.len);
    }
    try std.testing.expectEqual(@as(usize, 0), g.draft_calls);
    _ = r.host.cancel(job);
}
