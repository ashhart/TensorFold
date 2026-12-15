//! adaptive_effort.zig: "auto" only where opted in, the unset path as the stream's, the landing's bounds and signal.
const std = @import("std");
const ae = @import("adaptive_effort.zig");
const Stream = @import("stream.zig").Stream;
const t = std.testing;

const close = [_]u32{ 90, 91, 92 };

test "adaptive effort: auto is only ever auto, exactly, where the server opted in" {
    for ([_][]const u8{ "auto", "none", "minimal", "low", "medium", "high", "xhigh", "max", "Auto", "AUTO", " auto", "" }) |v| {
        try t.expectEqual(ae.Kind.static, ae.classify(v, false));
        try t.expectEqual(if (std.mem.eql(u8, v, "auto")) ae.Kind.auto else ae.Kind.static, ae.classify(v, true));
    }
    try t.expectEqual(@as(?ae.Plan, null), try ae.admit(.static, 0, null));
    try t.expectEqual(@as(?ae.Plan, null), try ae.admit(.static, 4096, null));
    try t.expectError(error.EffortAutoNoBudget, ae.admit(.auto, 0, .{ .cue_len = 8, .lead = 64 }));
    try t.expectError(error.EffortAutoNoLanding, ae.admit(.auto, 4096, null));
    const p = (try ae.admit(.auto, 4096, .{ .cue_len = 8, .lead = 64 })).?;
    try t.expectEqual(ae.Plan{ .warn_at = 4031, .cue_len = 8, .close_at = 4095 }, p);
}

test "adaptive effort: with no plan every step and room is the real stream's own" {
    const gpa = t.allocator;
    for ([_]u32{ 0, 1, 2, 3, 7, 24 }) |budget| for ([_]usize{ 0, 1, 3 }) |close_len| for ([_]?bool{ null, true, false }) |open| {
        var s = try Stream.init(gpa, .{ .id = "u", .prompt = &.{1}, .max_new = 64, .think_budget = budget, .think_close = close[0..close_len], .think_end = 91, .think_open = open });
        defer s.deinit(gpa);
        while (true) {
            const n = s.emitted().len;
            const th: ae.Think = .{ .budget = budget, .open = s.think_open, .close_len = close_len };
            try t.expectEqual(s.cutsNext(), ae.step(th, null, n, false) == .close);
            try t.expectEqual(s.budgetWithin(1), ae.step(th, null, n, false) == .close);
            if (ae.room(th, null, n, false)) |r| try t.expectEqual(s.draftRoom(), @min(r, s.budgetLeft())) else try t.expectEqual(s.budgetLeft(), s.draftRoom());
            const toks = [_]u32{ 5, 6, 7, 8 };
            const cut = s.thinkCut(&toks);
            const want: ?usize = for (0..toks.len) |i| {
                if (ae.step(th, null, n + i, false) == .close) break i;
            } else null;
            try t.expectEqual(want, cut);
            if (s.cutsNext() or n >= 30) break;
            _ = try s.commit(gpa, &.{5}, &.{});
        }
    };
}

test "adaptive effort: a landing's cue, lead and budget are refused in order, and the tightest one fits" {
    try t.expectEqual(@as(?ae.Plan, null), try ae.plan(100, null));
    try t.expectEqual(@as(?ae.Plan, null), try ae.plan(0, .{ .cue_len = 0, .lead = 0 }));
    try t.expectError(error.LandingCue, ae.plan(100, .{ .cue_len = 0, .lead = 0 }));
    try t.expectError(error.LandingLead, ae.plan(100, .{ .cue_len = 4, .lead = 4 }));
    try t.expectError(error.LandingLead, ae.plan(1, .{ .cue_len = 4, .lead = 3 }));
    try t.expectError(error.LandingBudget, ae.plan(6, .{ .cue_len = 4, .lead = 5 }));
    try t.expectEqual(ae.Plan{ .warn_at = 1, .cue_len = 4, .close_at = 6 }, (try ae.plan(7, .{ .cue_len = 4, .lead = 5 })).?);
    const max = std.math.maxInt(u32);
    try t.expectError(error.LandingBudget, ae.plan(max, .{ .cue_len = max - 1, .lead = max }));
    try t.expectError(error.LandingBudget, ae.plan(max, .{ .cue_len = 1, .lead = max - 1 }));
    const big = (try ae.plan(max, .{ .cue_len = max - 3, .lead = max - 2 })).?;
    try t.expectEqual(ae.Plan{ .warn_at = 1, .cue_len = max - 3, .close_at = max - 1 }, big);
    for ([_]ae.Error{ error.EffortAutoNoBudget, error.EffortAutoNoLanding, error.LandingCue, error.LandingLead, error.LandingBudget, error.AutoSignal }) |e| try t.expect(ae.problem(e).len > 0);
}

fn walk(th: ae.Think, p: ae.Plan, round: usize, steps: []ae.Step) !void {
    var n: usize = 0;
    var cued = false;
    var cue_left: u32 = 0;
    while (n < steps.len) {
        const r = ae.room(th, p, n, cued).?;
        try t.expect(r >= 1);
        const take = @min(round, @as(usize, @intCast(r)), steps.len - n);
        for (0..take) |i| {
            const s: ae.Step = if (cue_left > 0) .free else ae.step(th, p, n + i, cued);
            try t.expect(s == .free or i + 1 == take);
            steps[n + i] = if (cue_left > 0) .cue else s;
            if (cue_left > 0) cue_left -= 1;
            if (s == .cue) {
                cued = true;
                cue_left = p.cue_len - 1;
            }
            if (s == .close) return;
        }
        n += take;
    }
}

test "adaptive effort: a round never crosses the cue, the cue lands whole, and the close keeps its index" {
    const th: ae.Think = .{ .budget = 40, .open = true, .close_len = close.len };
    const p = (try ae.plan(40, .{ .cue_len = 3, .lead = 7 })).?;
    try t.expectEqual(ae.Plan{ .warn_at = 32, .cue_len = 3, .close_at = 39 }, p);
    for ([_]usize{ 1, 2, 3, 4, 8, 16 }) |round| {
        var steps: [40]ae.Step = @splat(.free);
        try walk(th, p, round, &steps);
        for (steps, 0..) |s, i| {
            const want: ae.Step = if (i == 39) .close else if (i >= 32 and i < 35) .cue else .free;
            try t.expectEqual(want, s);
        }
    }
    try t.expectEqual(ae.Step.close, ae.step(th, p, 39, false));
    try t.expectEqual(ae.Step.free, ae.step(.{ .budget = 40, .open = false, .close_len = 3 }, p, 33, false));
    try t.expectEqual(ae.Step.free, ae.step(.{ .budget = 40, .open = true, .close_len = 0 }, p, 33, false));
}

test "adaptive effort: the reserved force list lets a cue or close armed mid-batch start without allocating" {
    const p = (try ae.plan(40, .{ .cue_len = 6, .lead = 9 })).?;
    try t.expectEqual(@as(usize, 2), ae.forceReserve(null, 3));
    try t.expectEqual(@as(usize, 0), ae.forceReserve(null, 0));
    try t.expectEqual(@as(usize, 5), ae.forceReserve(p, 3));
    try t.expectEqual(@as(usize, 7), ae.forceReserve(p, 8));
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    const gpa = failing.allocator();
    var s = try Stream.init(gpa, .{ .id = "f", .prompt = &.{1}, .max_new = 64, .think_budget = 2, .think_close = &close, .think_end = 91 });
    defer s.deinit(gpa);
    try s.force.ensureTotalCapacity(gpa, ae.forceReserve(p, close.len));
    _ = try s.commit(gpa, &.{5}, &.{});
    failing.fail_index = failing.alloc_index;
    try t.expect(s.cutsNext());
    try t.expectEqual(@as(u32, 90), try s.startClose(gpa));
    try t.expectEqualSlices(u32, &.{ 91, 92 }, s.force.items);
    s.force.clearRetainingCapacity();
    for (0..p.cue_len - 1) |i| s.force.appendAssumeCapacity(@intCast(i));
}

test "adaptive effort: the auto signal's settings are checked, and it settles exactly when the run is long enough" {
    try (ae.Auto{}).check();
    for ([_]ae.Auto{ .{ .alpha = 0 }, .{ .alpha = 1.5 }, .{ .alpha = std.math.nan(f32) }, .{ .settle_nll = 0 }, .{ .settle_nll = std.math.inf(f32) }, .{ .min_think = 0 }, .{ .settle_run = 0 } }) |a| try t.expectError(error.AutoSignal, a.check());
    var easy: ae.Auto = .{ .min_think = 8, .settle_run = 4 };
    for (0..10) |_| try t.expect(!easy.observe(0.1));
    try t.expect(easy.observe(0.1));
    var hard: ae.Auto = .{ .min_think = 8, .settle_run = 4 };
    for (0..4096) |_| try t.expect(!hard.observe(2.5));
    var spiky: ae.Auto = .{ .alpha = 1, .min_think = 1, .settle_run = 3 };
    try t.expect(!spiky.observe(0.1));
    try t.expect(!spiky.observe(0.1));
    try t.expect(!spiky.observe(std.math.nan(f32)));
    try t.expect(!spiky.observe(0.1));
    try t.expect(!spiky.observe(-1));
    try t.expect(!spiky.observe(5));
    try t.expect(!spiky.observe(0.1));
    try t.expect(!spiky.observe(0.1));
    try t.expect(spiky.observe(0.1));
}

test "adaptive effort: settling only moves a landing earlier, keeps its lead, and stays inside the budget" {
    var prng = std.Random.DefaultPrng.init(0x7696);
    const rnd = prng.random();
    for (0..20000) |_| {
        const budget = rnd.intRangeAtMost(u32, 1, 1 << 20);
        const cue = rnd.intRangeAtMost(u32, 0, 64);
        const lead = rnd.intRangeAtMost(u32, 0, 256);
        const p = (ae.plan(budget, .{ .cue_len = cue, .lead = lead }) catch continue).?;
        try t.expect(p.warn_at >= 1 and p.warn_at + p.cue_len < p.close_at and p.close_at + 1 == budget);
        const n = rnd.uintLessThan(usize, budget);
        const q = ae.settle(p, n);
        try t.expectEqual(p.lead(), q.lead());
        try t.expectEqual(p.cue_len, q.cue_len);
        try t.expect(q.warn_at <= p.warn_at and q.close_at <= p.close_at);
        try t.expectEqual(if (n >= p.warn_at) p.warn_at else @as(u32, @intCast(n)), q.warn_at);
        const th: ae.Think = .{ .budget = budget, .open = true, .close_len = close.len };
        try t.expectEqual(ae.Step.close, ae.step(th, p, p.close_at, false));
        try t.expectEqual(if (p.warn_at + 1 >= budget) ae.Step.close else ae.Step.cue, ae.step(th, p, p.warn_at, false));
    }
}

test "adaptive effort: a settled plan's close holds in step and room (R974's trace)" {
    const th: ae.Think = .{ .budget = 40, .open = true, .close_len = close.len };
    const p = (try ae.plan(40, .{ .cue_len = 3, .lead = 7 })).?;
    const q = ae.settle(p, 10);
    try t.expectEqual(ae.Plan{ .warn_at = 10, .cue_len = 3, .close_at = 17 }, q);
    try t.expectEqual(ae.Step.cue, ae.step(th, q, 10, false));
    try t.expectEqual(ae.Step.free, ae.step(th, q, 16, true));
    try t.expectEqual(ae.Step.close, ae.step(th, q, 17, true));
    try t.expectEqual(@as(?i64, 1), ae.room(th, q, 10, false));
    try t.expectEqual(@as(?i64, 5), ae.room(th, q, 13, true));
    try t.expectEqual(@as(?i64, 2), ae.room(th, q, 16, true)); // index 16, then the close at 17
}

/// step and room as the contract computed them before a settled close counted: the budget alone closes.
fn budgetStep(th: ae.Think, p: ?ae.Plan, n: usize, cued: bool) ae.Step {
    if (!(th.open and th.budget > 0 and th.close_len > 0)) return .free;
    if (n + 1 >= th.budget) return .close;
    const q = p orelse return .free;
    return if (!cued and n >= q.warn_at) .cue else .free;
}

fn budgetRoom(th: ae.Think, p: ?ae.Plan, n: usize, cued: bool) ?i64 {
    if (!(th.open and th.budget > 0 and th.close_len > 0)) return null;
    const at: i64 = @intCast(n);
    var r = @as(i64, th.budget) - at;
    if (p) |q| if (!cued) {
        r = @min(r, @as(i64, q.warn_at) + 1 - at);
    };
    return r;
}

test "adaptive effort: with no plan or an unsettled one, step and room are unchanged" {
    var prng = std.Random.DefaultPrng.init(0x7696_2);
    const rnd = prng.random();
    for (0..20000) |_| {
        const budget = rnd.intRangeAtMost(u32, 0, 4096);
        const th: ae.Think = .{ .budget = budget, .open = rnd.boolean(), .close_len = rnd.uintAtMost(usize, 3) };
        const p = ae.plan(budget, .{ .cue_len = rnd.intRangeAtMost(u32, 1, 16), .lead = rnd.intRangeAtMost(u32, 2, 64) }) catch null;
        const n = rnd.uintLessThan(usize, @as(usize, budget) + 1);
        const cued = rnd.boolean();
        for ([_]?ae.Plan{ null, p }) |plan| {
            try t.expectEqual(budgetStep(th, plan, n, cued), ae.step(th, plan, n, cued));
            try t.expectEqual(budgetRoom(th, plan, n, cued), ae.room(th, plan, n, cued));
        }
    }
}

/// `walk`, settling the plan at the first round boundary at or past `from`; returns the plan it ended on.
fn walkSettling(th: ae.Think, p: ae.Plan, from: usize, round: usize, steps: []ae.Step) !ae.Plan {
    var plan = p;
    var settled = false;
    var n: usize = 0;
    var cued = false;
    var cue_left: u32 = 0;
    while (n < steps.len) {
        if (!settled and n >= from) {
            plan = ae.settle(plan, n);
            settled = true;
        }
        const r = ae.room(th, plan, n, cued).?;
        try t.expect(r >= 1);
        const take = @min(round, @as(usize, @intCast(r)), steps.len - n);
        for (0..take) |i| {
            const s: ae.Step = if (cue_left > 0) .free else ae.step(th, plan, n + i, cued);
            try t.expect(s == .free or i + 1 == take); // a stage token ends its round
            steps[n + i] = if (cue_left > 0) .cue else s;
            if (cue_left > 0) cue_left -= 1;
            if (s == .cue) {
                cued = true;
                cue_left = plan.cue_len - 1;
            }
            if (s == .close) return plan;
        }
        n += take;
    }
    return plan;
}

test "adaptive effort: settled round walks land the cue and close where the settled plan says, at every width" {
    const th: ae.Think = .{ .budget = 40, .open = true, .close_len = close.len };
    const p = (try ae.plan(40, .{ .cue_len = 3, .lead = 7 })).?;
    for ([_]usize{ 1, 2, 3, 4, 8, 16 }) |round| {
        for ([_]usize{ 0, 5, 10, 20, 31, 32, 39 }) |from| {
            var steps: [40]ae.Step = @splat(.free);
            const q = try walkSettling(th, p, from, round, &steps);
            try t.expect(q.close_at <= p.close_at and q.lead() == p.lead());
            for (steps, 0..) |s, i| {
                const want: ae.Step = if (i == q.close_at) .close else if (i >= q.warn_at and i < q.warn_at + q.cue_len) .cue else .free;
                try t.expectEqual(want, s); // nothing past the settled close: the walk stopped there
            }
        }
        var steps: [40]ae.Step = @splat(.free);
        try walk(th, ae.settle(p, 10), round, &steps);
        for (steps, 0..) |s, i| try t.expectEqual(if (i == 17) ae.Step.close else if (i >= 10 and i < 13) ae.Step.cue else ae.Step.free, s);
    }
}
