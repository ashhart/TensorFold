//! Forced tokens (thinking budget, loop guard) still read the queued draw they replace: the ring never wraps onto it.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Config = @import("config.zig").Config;
const be = @import("backend.zig");
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const land = @import("land.zig").land;
const Sampling = @import("sampling.zig").Sampling;
const rounds = @import("engine_test.zig");
const p1 = rounds.p1;
const p2 = rounds.p2;
const t = std.testing;
const gpa = t.allocator;

const ring_len = 64; // GLM Metal's ring of queued draws (families/glm/slots.zig)
const close = [_]u32{ 90, 91, 92 };
const think_end = 91;

const Case = struct {
    prompt: []const u32,
    max_new: u32 = 120,
    budget: u32 = 0,
    sampling: ?Sampling = null,
    guard: bool = false,
};

/// The fake target's one-token decode with the thinking budget's close forced at its cut (`budget` 0: none).
fn reference(c: Case) ![]u32 {
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, c.prompt);
    var open = c.budget > 0;
    var forced: []const u32 = &.{};
    while (history.items.len - c.prompt.len < c.max_new) {
        const n = history.items.len - c.prompt.len;
        var token = fake.next(history.items, c.sampling, history.items.len);
        if (forced.len > 0) {
            token = forced[0];
            forced = forced[1..];
        } else if (open and n + 1 >= c.budget) {
            token = close[0];
            forced = close[1..];
            open = false;
        }
        if (token == think_end) open = false;
        try history.append(gpa, token);
    }
    return gpa.dupe(u32, history.items[c.prompt.len..]);
}

fn stream(c: Case) !sm.Stream {
    return sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .sampling = c.sampling, .drafts = false, .think_budget = c.budget, .think_close = &close, .think_end = think_end, .loop_guard = c.guard });
}

/// A plain pipelined family (no head drafts: `--no-drafts`); `shared` keeps its synchronous shared rounds.
fn config(shared: bool, pipelined: bool) !Config {
    var cfg = try rounds.modelWith(false);
    cfg.family_streams = shared;
    cfg.pipelined = pipelined;
    return cfg;
}

/// The cut's index in `emitted`, checked to hold the whole close.
fn expectClose(emitted: []const u32, at: usize) !void {
    try t.expectEqualSlices(u32, &close, emitted[at..][0..close.len]);
}

/// Each case's reply, the cases admitted together on one ring and stepped until done; no draw is left unread.
fn decode(cases: []const Case, ring: ?usize, shared: bool) ![][]u32 {
    var cfg = try config(shared, true);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .ring_len = ring };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    for (cases, streams) |c, *s| s.* = try stream(c);
    defer for (streams) |*s| s.deinit(gpa);
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    try t.expectEqual(@as(usize, 0), target.ringHeld());
    const out = try gpa.alloc([]u32, cases.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    return out;
}

fn freeAll(runs: [][]u32) void {
    for (runs) |r| gpa.free(r);
    gpa.free(runs);
}

test "forced drain: a thinking budget's close lands with its draws read, past the ring's wrap, greedy and sampled" {
    const cases = [_]Case{
        .{ .prompt = &p2, .budget = 9 },
        .{ .prompt = &p1, .budget = 30, .max_new = 140, .sampling = .{ .seed = 7 } },
        .{ .prompt = &p2, .budget = 2, .max_new = 100, .sampling = .{ .seed = 11, .temperature = 0.7 } },
    };
    for (cases) |c| {
        const want = try reference(c);
        defer gpa.free(want);
        try expectClose(want, c.budget - 1);
        try t.expect(c.max_new - (c.budget - 1 + close.len) > 80);
        const got = try decode(&.{c}, ring_len, false);
        defer freeAll(got);
        try t.expectEqualSlices(u32, want, got[0]);
        const unbounded = try decode(&.{c}, null, false);
        defer freeAll(unbounded);
        try t.expectEqualSlices(u32, unbounded[0], got[0]);
    }
}

test "forced drain: concurrent lone rounds on one ring each read through their own close" {
    const cases = [_]Case{
        .{ .prompt = &p1, .budget = 5, .max_new = 130 },
        .{ .prompt = &p2, .budget = 12, .max_new = 130, .sampling = .{ .seed = 3 } },
        .{ .prompt = &p2, .max_new = 130 },
    };
    const got = try decode(&cases, ring_len, false);
    defer freeAll(got);
    for (cases, got) |c, g| {
        const want = try reference(c);
        defer gpa.free(want);
        try t.expectEqualSlices(u32, want, g);
        if (c.budget > 0) try expectClose(g, c.budget - 1);
    }
}

/// Step `s` alone until its next landing is forced: the budget's cut, or a close token still owed.
fn stepToForced(engine: *Engine, s: *sm.Stream) !void {
    while (!(s.inflight != null and (s.cutsNext() or s.force.items.len > 0))) {
        try t.expect(!s.finished);
        try engine.step();
    }
}

test "forced drain: a shared round lands a forced token and frees its draw, then the lone stream wraps the ring" {
    var cfg = try config(true, true);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .ring_len = ring_len };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const ca: Case = .{ .prompt = &p2, .budget = 9, .max_new = 130 };
    const cb: Case = .{ .prompt = &p1, .max_new = 4 };
    var a = try stream(ca);
    defer a.deinit(gpa);
    var b = try stream(cb);
    defer b.deinit(gpa);
    try engine.addStream(&a);
    try stepToForced(&engine, &a);
    try t.expect(a.cutsNext());
    try engine.addStream(&b);
    try t.expectEqual(@as(usize, 2), target.ringHeld());
    try engine.step(); // both land their queued draws (a's forced) before the shared round
    try t.expect(a.inflight == null and b.inflight == null);
    try t.expectEqual(@as(usize, 0), target.ringHeld());
    while (engine.activeCount() > 0) try engine.step();
    try t.expectEqual(@as(usize, 0), target.ringHeld());
    const want_a = try reference(ca);
    defer gpa.free(want_a);
    const want_b = try reference(cb);
    defer gpa.free(want_b);
    try t.expectEqualSlices(u32, want_a, a.emitted());
    try t.expectEqualSlices(u32, want_b, b.emitted());
}

/// The loop guard's reply on a fake target that cycles in its reasoning, then in its answer after the close.
fn guarded(ring: ?usize, pipelined: bool) ![]u32 {
    var cfg = try config(false, pipelined);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .ring_len = ring, .cycle_after = 70, .probe_prompt = p2.len, .answer_cycles = true };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var s = try stream(.{ .prompt = &p2, .max_new = 480, .guard = true });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();
    try t.expectEqual(@as(usize, 0), target.ringHeld());
    try t.expectEqual(sm.Reason.length, s.reason);
    try t.expectEqual(@as(?u32, 3), s.loop_period);
    return gpa.dupe(u32, s.emitted());
}

test "forced drain: the loop guard's forced close lands with its draws read, the same windowed and unbounded" {
    const got = try guarded(ring_len, true);
    defer gpa.free(got);
    const at = std.mem.indexOfScalar(u32, got, close[0]).?;
    try expectClose(got, at);
    try t.expect(got.len - (at + close.len) > 80);
    try t.expectEqual(@as(usize, 1), std.mem.count(u32, got, close[0..1]));
    const unbounded = try guarded(null, true);
    defer gpa.free(unbounded);
    try t.expectEqualSlices(u32, unbounded, got);
    const windowed = try guarded(ring_len, false);
    defer gpa.free(windowed);
    try t.expectEqualSlices(u32, windowed, got);
}

/// One engine on a ring, its config and target kept in place for the engine's pointers.
const Rig = struct {
    cfg: Config,
    target: fake.Fake,
    clock: fake.FixedClock = .{},
    engine: Engine = undefined,

    fn init(r: *Rig) !void {
        r.clock = .{};
        r.cfg = try config(false, true);
        r.target = .{ .gpa = gpa, .ring_len = ring_len };
        r.engine = Engine.init(gpa, &r.cfg, r.target.backend(), r.clock.clock());
    }

    fn deinit(r: *Rig) void {
        r.engine.deinit();
        r.target.deinit();
        r.cfg.deinit(gpa);
    }

    /// A fresh stream decoded alone on the ring after whatever came before: past a wrap, as its reference.
    fn expectClean(r: *Rig) !void {
        const c: Case = .{ .prompt = &p1, .max_new = 100 };
        var s = try stream(c);
        defer s.deinit(gpa);
        try r.engine.addStream(&s);
        while (r.engine.activeCount() > 0) try r.engine.step();
        const want = try reference(c);
        defer gpa.free(want);
        try t.expectEqualSlices(u32, want, s.emitted());
        try t.expectEqual(@as(usize, 0), r.target.ringHeld());
    }
};

test "forced drain: a stream cancelled inside its close leaves no draw for the next stream's wrap" {
    for (0..close.len) |landed| {
        var r: Rig = undefined;
        try r.init();
        defer r.deinit();
        var a = try stream(.{ .prompt = &p2, .budget = 9, .max_new = 200 });
        defer a.deinit(gpa);
        try r.engine.addStream(&a);
        try stepToForced(&r.engine, &a);
        for (0..landed) |_| try r.engine.step();
        try t.expectEqual(@as(usize, 9 - 1 + landed), a.emitted().len);
        r.engine.discard(&a);
        try t.expectEqual(@as(usize, 0), r.target.ringHeld());
        try r.expectClean();
    }
}

test "forced drain: a drain step whose token is forced still reads the draw it lands" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const c: Case = .{ .prompt = &p2, .budget = 9, .max_new = 120 };
    var a = try stream(c);
    defer a.deinit(gpa);
    try r.engine.addStream(&a);
    try stepToForced(&r.engine, &a);
    a.mode = .drain; // as the lane host's backlog sets it: land the queued step and queue none
    try r.engine.step();
    try t.expect(a.inflight == null);
    try t.expectEqual(@as(usize, 0), r.target.ringHeld());
    try t.expectEqual(close[0], a.emitted()[a.emitted().len - 1]);
    while (r.engine.activeCount() > 0) try r.engine.step();
    const want = try reference(c);
    defer gpa.free(want);
    try t.expectEqualSlices(u32, want, a.emitted());
    try r.expectClean();
}

test "forced drain: a failed queue still reads the draw it would have landed, forced or not" {
    for ([_]u32{ 9, 0 }) |budget| {
        var r: Rig = undefined;
        try r.init();
        defer r.deinit();
        var a = try stream(.{ .prompt = &p2, .budget = budget, .max_new = 200 });
        defer a.deinit(gpa);
        try r.engine.addStream(&a);
        if (budget > 0) try stepToForced(&r.engine, &a) else for (0..5) |_| try r.engine.step();
        r.target.fail_queue = a.cache_len + 1;
        try t.expectError(error.GpuFailed, r.engine.step());
        try t.expect(a.inflight == null);
        try t.expectEqual(@as(usize, 0), r.target.ringHeld());
        r.target.fail_queue = null;
        r.engine.discard(&a);
        try r.expectClean();
    }
}

/// The landing before #8073: a forced token replaced the queued draw, and nothing read the draw.
fn unread(e: *Engine, s: *sm.Stream, _: bool) !u32 {
    var current: be.Feed = .{ .handle = s.inflight.? };
    s.inflight = null;
    if (try e.forcedNext(s)) |token| current = .{ .value = token };
    try e.queueNext(s, current);
    return e.readFeed(current);
}

/// Land `s`'s queued draws one at a time with `landing` until `max_new` or an error: the reply's length either way.
fn landAll(r: *Rig, s: *sm.Stream, landing: *const fn (*Engine, *sm.Stream, bool) anyerror!u32) !usize {
    while (!s.finished) {
        const token = landing(&r.engine, s, true) catch |err| {
            try t.expectEqual(error.HandleOutOfStep, err);
            return s.emitted().len;
        };
        _ = try s.commit(gpa, &.{token}, &.{});
        s.pending = token;
    }
    return s.emitted().len;
}

test "forced drain: control: without the read the ring refuses the draw 64 queues after the cut's" {
    const c: Case = .{ .prompt = &p2, .budget = 9, .max_new = 200 };
    const want = try reference(c);
    defer gpa.free(want);
    for ([_]bool{ false, true }) |fixed| {
        var r: Rig = undefined;
        try r.init();
        defer r.deinit();
        var a = try stream(c);
        defer a.deinit(gpa);
        try r.engine.addStream(&a);
        const reached = try landAll(&r, &a, if (fixed) &land else &unread);
        if (fixed) {
            try t.expectEqual(@as(usize, c.max_new), reached);
            try t.expectEqualSlices(u32, want, a.emitted());
        } else {
            // index i's draw takes slot i % 64: the cut's (8) stays held, and the queue for index 8 + 64 refuses
            try t.expectEqual(@as(usize, c.budget - 1 + ring_len - 1), reached);
            try t.expectEqualSlices(u32, want[0..reached], a.emitted());
            try t.expectEqual(@as(usize, close.len + 1), r.target.ringHeld()); // the close's and the refused landing's
        }
        r.engine.discard(&a);
    }
}
