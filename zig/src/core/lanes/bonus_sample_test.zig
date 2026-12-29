//! A sampled chain whose next rate stopped moving while the target kept drawing the next token.
const std = @import("std");
const lanes = @import("lanes.zig");
const win = lanes.windows;
const t = std.testing;
const a = t.allocator;

const drafts = [_]u32{ 12, 13, 14, 15, 16, 17, 18 };

fn held(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
    @memcpy(out, drafts[0..out.len]);
}

// The short grant follows a rejection. The stream then keeps paying for just its first draft.
const times = [_]f64{ 56.74036, 62.025124, 66.11135, 70.704488, 75.455509, 78.295392, 82.089739, 85.595391 };
const prior = [_]f64{ 0.6384496593, 0.1365040495, 0.5513985375, 0.6742834531, 0.62685, 0.55, 0.5 };
const overhead = [_]f64{
    15.061736, 15.055672, 15.085967, 15.105790, 14.877138, 14.690645,
    14.512620, 14.448425, 14.374890, 14.352913, 14.479387, 14.752149,
};
const matches = [_]u32{ 1, 2, 2, 0, 1, 0, 2, 0, 0, 2, 5, 3 };
const offered = [_]u32{ 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2 };

const Outcome = enum { hit, miss, early };

fn replay(keep: bool, sampled: bool, top_k: u32, outcome: Outcome) !u32 {
    var costs: [times.len]lanes.config.Cost = undefined;
    for (&costs, times, 1..) |*c, ms, w| c.* = .{ .width = @intCast(w), .ms = ms };
    var cfg = try lanes.Config.init(a, .{
        .exact_width = 8,
        .drafts = 7,
        .mtp = true,
        .speculate = true,
        .draft_probabilities = true,
        .granted_depth = true,
        .plain_guard = true,
        .keep_probes = keep,
        .fixed_draft_block = true,
        .draft_prior = &prior,
        .window_costs = &costs,
        .lone_verify_costs = true,
        .batch_rows = 32,
    }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var back = target.backend();
    var vt = back.vtable.*;
    vt.held = held;
    vt.probabilities = null;
    back.vtable = &vt;
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, back, clock.clock());
    defer e.deinit();
    const prefix: [8134]u32 = @splat(1);
    var s = try lanes.Stream.init(a, .{
        .id = "chain",
        .prompt = &prefix,
        .max_new = 172,
        .sampling = if (sampled) .{ .seed = 1234, .top_k = top_k } else null,
    });
    defer s.deinit(a);
    s.cache_len = prefix.len;
    s.pending = 1;
    s.granted = 2;
    s.grant_short = true;
    const rates = try e.rule.rates(win.who(&s));
    try t.expectEqual(keep and sampled, s.depth.?.observed.len != 0);
    const history = if (sampled) &e.rule.overhead else &e.rule.greedy_overhead;
    try history.append(a, .{ .streams = 1, .ctx_bucket = 1, .ms = 0 });
    for (overhead, offered, matches, 0..) |ms, want, hits, i| {
        history.items[0].ms = ms;
        var who = win.who(&s);
        const n = try e.rule.headDepth(&who, null, win.probe(&e));
        try t.expectEqual(@as(i64, want), n);
        s.next = .{ .count = want };
        var plans = [_]win.Plan{try win.plan(&e, &s, null)};
        try win.allocate(&e, &plans);
        const p = plans[0];
        try t.expectEqual(null, p.probe_rows);
        if (i == overhead.len - 1) {
            try t.expectEqual(@as(u64, 8152), s.cache_len);
            if (keep and sampled) {
                const expected: f64 = if (outcome == .miss) 0.0986241758 else 0.2486241758;
                try t.expectApproxEqAbs(expected, rates[1], 1e-7);
                try t.expectEqual(10, s.depth.?.observed[1]);
            }
            if (p.held != 2) return s.granted.?;
        } else try t.expectEqual(if (i == 0) @as(u32, 2) else 1, p.held);
        const w = try win.build(&e, p, false);
        var drawn: [8]u32 = @splat(77);
        const good = if (i == 9) switch (outcome) {
            .hit => hits,
            .miss => 1,
            .early => 0,
        } else hits;
        @memcpy(drawn[0..good], drafts[0..good]);
        var tokens: [8]u32 = undefined;
        tokens[0] = w.pending;
        @memcpy(tokens[1..w.rows()], drafts[0..p.held]);
        const path = try win.rowParents(&e, w);
        const got = try e.conclude(&s, p, drawn[0..w.rows()], &.{}, tokens[0..w.rows()], path, w.positions);
        try t.expectEqualSlices(u32, drawn[0..got.got.len], got.got);
        try t.expectEqual(@min(good, p.held) + 1, got.got.len);
        try t.expectEqual(i + 1, s.depth.?.depth_rounds);
        if (i == overhead.len - 1) {
            try t.expectEqual(3, got.got.len);
            try t.expectEqual(2, s.granted);
            try t.expectApproxEqAbs(@as(f64, 0.36133055), rates[1], 1e-7);
            // Keep the same overhead as the stream resumes a wider, normally priced chain.
            var next = win.who(&s);
            const offer = try e.rule.headDepth(&next, null, win.probe(&e));
            try t.expectEqual(3, offer);
            s.next = .{ .count = @intCast(offer) };
            var restored = [_]win.Plan{try win.plan(&e, &s, null)};
            try win.allocate(&e, &restored);
            try t.expectEqual(3, restored[0].held);
            try t.expectEqual(null, restored[0].probe_rows);
            return p.held;
        }
        try t.expectEqual(i + 2, s.drafted);
        if (i == 9 and outcome == .early) {
            try t.expectApproxEqAbs(@as(f64, 0.11602844), rates[1], 1e-7);
            try t.expectEqual(1, s.depth.?.observed[1]);
            return s.granted.?;
        }
        if (i < 9) try t.expectApproxEqAbs(@as(f64, 0.11602844), rates[1], 1e-7);
    }
    unreachable;
}

test "stale bonus: a sampled stream pays for the next draft again without a forced verification" {
    try t.expectEqual(1, try replay(false, true, 20, .hit));
    try t.expectEqual(1, try replay(true, false, 20, .hit));
    try t.expectEqual(1, try replay(true, true, 20, .miss));
    try t.expectEqual(1, try replay(true, true, 20, .early));
    try t.expectEqual(2, try replay(true, true, 20, .hit));
    try t.expectEqual(2, try replay(true, true, 0, .hit));
}

test "stale bonus: a trim cannot refresh an unobserved rate or price an unheld token" {
    const bonus = @import("bonus_sample.zig");
    var cfg = try lanes.Config.init(a, .{
        .exact_width = 8,
        .drafts = 7,
        .mtp = true,
        .speculate = true,
        .draft_probabilities = true,
        .granted_depth = true,
        .plain_guard = true,
        .keep_probes = true,
        .draft_prior = &prior,
    }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var back = target.backend();
    var vt = back.vtable.*;
    vt.held = held;
    back.vtable = &vt;
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, back, clock.clock());
    defer e.deinit();
    var s = try lanes.Stream.init(a, .{ .id = "trim", .prompt = &.{1}, .max_new = 40, .sampling = .{ .seed = 9 } });
    defer s.deinit(a);
    const who = win.who(&s);
    const rates = try e.rule.rates(who);
    try t.expectEqual(prior.len, s.depth.?.observed.len);
    e.rule.k.depth_probe_every = 4;
    s.granted = 1;
    for (0..2) |_| try e.rule.observeDepth(who, 1, 1);
    var p: win.Plan = .{ .stream = &s, .position = 0, .kind = .head, .held = 3 };
    try t.expectEqual(null, try bonus.extra(&e, &p, 1));
    try e.rule.observeDepth(who, 2, 0);
    lanes.shared_drafts.markTrimmed(who, 1, 3);
    try t.expectEqual(3, s.depth.?.seen[1]);
    try t.expectEqual(0, s.depth.?.observed[1]);
    try t.expectEqual(null, try bonus.extra(&e, &p, 2));
    try t.expectEqual(null, try bonus.extra(&e, &p, 0));
    p.held = 1;
    try t.expectEqual(null, try bonus.extra(&e, &p, 1));
    p.held = 3;
    p.context_copy = true;
    try t.expectEqual(null, try bonus.extra(&e, &p, 1));
    p.context_copy = false;
    p.probe_rows = 1;
    try t.expectEqual(null, try bonus.extra(&e, &p, 1));
    p.probe_rows = null;
    s.granted = 2;
    try t.expectEqual(null, try bonus.extra(&e, &p, 2));
    try t.expectEqual(null, try bonus.extra(&e, &p, 1));
    s.granted = null;
    try t.expectEqual(null, try bonus.extra(&e, &p, 1));
    s.granted = 1;
    p.next_held = try bonus.extra(&e, &p, 1);
    try t.expect(p.next_held != null);
    try t.expectEqual(drafts[1], p.next_held.?.token);
    try e.rule.observeDepth(who, 1, 1);
    p.held = 1;
    const first = rates[0];
    const third = rates[2];
    bonus.learn(&p, drafts[0..2], e.rule.k.depth_rate);
    try t.expectEqual(first, rates[0]);
    try t.expectEqual(third, rates[2]);
    try t.expectApproxEqAbs(prior[1] + (1 - prior[1]) * e.rule.k.depth_rate, rates[1], 1e-12);
    try t.expectEqual(4, s.depth.?.observed[1]);
    try t.expectEqual(4, s.depth.?.seen[1]);
    p.held = 3;
    try t.expectEqual(null, try bonus.extra(&e, &p, 1));
}

test "stale bonus: the first drop from a wider grant leaves the next rate alone" {
    const costs = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 5 }, .{ .width = 2, .ms = 6 }, .{ .width = 3, .ms = 30 },
    };
    var cfg = try lanes.Config.init(a, .{
        .exact_width = 3,
        .drafts = 2,
        .mtp = true,
        .speculate = true,
        .draft_probabilities = true,
        .granted_depth = true,
        .plain_guard = true,
        .keep_probes = true,
        .draft_prior = &prior,
        .window_costs = &costs,
        .lone_verify_costs = true,
    }, 3, 2);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var back = target.backend();
    var vt = back.vtable.*;
    vt.held = held;
    vt.probabilities = null;
    back.vtable = &vt;
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, back, clock.clock());
    defer e.deinit();
    var s = try lanes.Stream.init(a, .{ .id = "drop", .prompt = &.{1}, .max_new = 32, .sampling = .{ .seed = 7 } });
    defer s.deinit(a);
    s.pending = 1;
    s.cache_len = 1;
    s.granted = 2;
    const who = win.who(&s);
    for (0..e.rule.k.depth_probe_every) |_| try e.rule.observeDepth(who, 1, 1);
    for (0..2) |i| {
        var plans = [_]win.Plan{.{ .stream = &s, .position = s.cache_len, .kind = .head, .held = 2 }};
        try win.allocate(&e, &plans);
        const p = plans[0];
        try t.expectEqual(1, s.granted);
        try t.expectEqual(1, p.held);
        try t.expectEqual(i != 0, p.next_held != null);
        _ = try e.conclude(&s, p, drafts[0..2], &.{}, &.{ 1, drafts[0] }, &.{ -1, 0 }, &.{ 2, 3 });
        if (i == 0) try t.expectEqual(prior[1], s.depth.?.p[1]);
    }
    try t.expect(s.depth.?.p[1] > prior[1]);
    // the same landed probe: only a drafter that keeps its probes has the next round ask without waiting
    const probe: win.Plan = .{ .stream = &s, .position = s.cache_len, .kind = .head, .held = 1, .probe_rows = 1 };
    for ([_]bool{ false, true }) |keep| {
        e.rule.k.keep_probes = keep;
        _ = try e.conclude(&s, probe, drafts[0..2], &.{}, &.{ 1, drafts[0] }, &.{ -1, 0 }, &.{ 2, 3 });
        try t.expectEqual(keep, s.depth.?.landed);
    }
}
