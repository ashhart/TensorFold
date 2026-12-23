//! #11470: a thinking budget's forced close plans no row past the context window, alone or beside other streams.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const be = @import("backend.zig");
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const Sampling = @import("sampling.zig").Sampling;
const rounds = @import("engine_test.zig");
const t = std.testing;
const gpa = t.allocator;

const close = [_]u32{ 90, 91, 92 };
const think_end = 91;

/// The fake target behind a `max_context` window: a row past it fails the round, as a family's row table does.
const Limited = struct {
    target: fake.Fake,
    max_context: u64,
    vtable: be.Backend.VTable = undefined,
    inner: *const be.Backend.VTable = undefined,

    fn backend(l: *Limited) be.Backend {
        var b = l.target.backend();
        l.inner = b.vtable;
        l.vtable = b.vtable.*;
        l.vtable.verify = verify;
        l.vtable.queue = queue;
        b.vtable = &l.vtable;
        return b;
    }

    fn of(ptr: *anyopaque) *Limited {
        const target: *fake.Fake = @ptrCast(@alignCast(ptr));
        return @fieldParentPtr("target", target);
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const l = of(ptr);
        for (windows) |w| for (w.positions) |p| if (p > l.max_context) return error.PastLimit;
        return l.inner.verify(ptr, windows, out);
    }

    fn queue(ptr: *anyopaque, s: *sm.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const l = of(ptr);
        if (position > l.max_context) return error.PastLimit;
        return l.inner.queue(ptr, s, feed, position);
    }
};

const Case = struct {
    prompt: []const u32,
    max_new: u32,
    budget: u32 = 0,
    sampling: ?Sampling = null,
    drafts: bool = true,
};

/// The fake target's one-token decode with the budget's close forced at its cut, ended at `max_new`.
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

fn stream(c: Case, id: []const u8) !sm.Stream {
    return sm.Stream.init(gpa, .{ .id = id, .prompt = c.prompt, .max_new = c.max_new, .sampling = c.sampling, .drafts = c.drafts, .think_budget = c.budget, .think_close = &close, .think_end = think_end });
}

/// Each case's reply, all admitted together behind one `max_context` window and stepped to the end without error.
fn decode(cases: []const Case, max_context: u64, shared: bool, first_done: ?*[2]bool) ![][]u32 {
    var cfg = try rounds.model();
    defer cfg.deinit(gpa);
    cfg.family_streams = shared;
    var limited: Limited = .{ .target = .{ .gpa = gpa }, .max_context = max_context };
    defer limited.target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, limited.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    for (cases, streams, 0..) |c, *s, i| s.* = try stream(c, if (i == 0) "a" else "b");
    defer for (streams) |*s| s.deinit(gpa);
    for (streams) |*s| try engine.addStream(s);
    var steps: usize = 0;
    while (engine.activeCount() > 0) : (steps += 1) {
        try t.expect(steps < 1000);
        try engine.step();
        if (first_done) |seen| if (streams[0].finished and !seen[0]) {
            seen.* = .{ true, !streams[1].finished and streams[1].emitted().len < cases[1].max_new };
        };
    }
    for (streams) |*s| try t.expectEqual(sm.Reason.length, s.reason);
    const out = try gpa.alloc([]u32, cases.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    return out;
}

fn freeAll(runs: [][]u32) void {
    for (runs) |r| gpa.free(r);
    gpa.free(runs);
}

const p1 = rounds.p1;
const long_prompt = blk: {
    var p: [30]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast((i * 5 + 3) % 89);
    break :blk p;
};

test "forced room: a close cut one token before max_tokens at the context's end ends with length, gaps 0 to 2" {
    const max_new = 24;
    for ([_]u32{ 0, 1, 2 }) |gap| for ([_]bool{ true, false }) |drafts| for ([_]?Sampling{ null, .{ .seed = 7, .temperature = 0.7 } }) |sampling| {
        const c: Case = .{ .prompt = &p1, .max_new = max_new, .budget = max_new - gap, .sampling = sampling, .drafts = drafts };
        const want = try reference(c);
        defer gpa.free(want);
        try t.expectEqual(@as(usize, max_new), want.len);
        const kept: usize = @min(@as(usize, gap) + 1, close.len);
        try t.expectEqualSlices(u32, close[0..kept], want[max_new - kept ..]);
        for ([_]bool{ true, false }) |shared| {
            const got = try decode(&.{c}, p1.len + max_new, shared, null);
            defer freeAll(got);
            try t.expectEqualSlices(u32, want, got[0]);
        }
    };
}

test "forced room: a sibling stream's round keeps decoding while one stream's close meets the context's end" {
    const a_new = 20;
    const max_context = long_prompt.len + a_new;
    for ([_]?Sampling{ null, .{ .seed = 5, .temperature = 0.7 } }) |sampling| for ([_]bool{ true, false }) |shared| {
        const cases = [_]Case{
            .{ .prompt = &long_prompt, .max_new = a_new, .budget = a_new - 1, .sampling = sampling },
            .{ .prompt = &rounds.p2, .max_new = 36, .sampling = sampling },
        };
        try t.expect(rounds.p2.len + cases[1].max_new < max_context);
        const want_a = try reference(cases[0]);
        defer gpa.free(want_a);
        try t.expectEqualSlices(u32, close[0..2], want_a[a_new - 2 ..]);
        const want_b = try reference(cases[1]);
        defer gpa.free(want_b);
        var seen: [2]bool = .{ false, false };
        const got = try decode(&cases, max_context, shared, &seen);
        defer freeAll(got);
        try t.expectEqualSlices(u32, want_a, got[0]);
        try t.expectEqualSlices(u32, want_b, got[1]);
        try t.expect(seen[0] and seen[1]);
        const alone = try decode(cases[1..], max_context, shared, null);
        defer freeAll(alone);
        try t.expectEqualSlices(u32, alone[0], got[1]);
    };
}
