//! Price next-round head rows before proposing, retaining the last full node prices through zero-grant rounds.
const std = @import("std");
const win = @import("windows.zig");
const alloc = @import("allocate.zig");
const Engine = @import("engine.zig").Engine;
const depth = @import("depth.zig");

pub fn budgets(e: *Engine, plans: []const win.Plan, heads: []const usize, out: []i64) !void {
    const a = e.arena.allocator();
    const fixed = try a.alloc(u32, plans.len);
    const probs = try a.alloc([]const f64, plans.len);
    const neural = try a.alloc(bool, plans.len);
    const sampled = win.anySampled(plans);
    const limits = try costLimits(e, plans, heads, sampled, out);
    var live: usize = 0;
    for (plans) |p| if (!p.stream.finished and !p.stream.paused) {
        live += 1;
    };
    const ladder_cap = e.cfg.sharedCapFor(live);
    for (plans, fixed, probs, neural, 0..) |p, *fx, *pr, *head, i| {
        const s = p.stream;
        fx.* = @intFromBool(!s.finished and !s.paused);
        pr.* = &.{};
        head.* = false;
        if (s.finished or s.paused) continue;
        if (s.force.items.len > 0) {
            fx.* += if (s.drafts) @as(u32, @intCast(@min(e.cfg.base_width - 1, s.force.items.len))) else 0;
            continue;
        }
        const copy = try win.copyProposal(e, s);
        if (copy.tokens.len > 0) {
            const rate = if (e.cfg.own_copy_rates) win.copiedRate(e, s, copy.recalled) else e.cfg.copy_rate;
            pr.* = try alloc.chainProbabilities(a, &.{rate}, copy.tokens.len);
            continue;
        }
        if (!s.drafts) continue;
        const cap = if (e.backend.vtable.draft_capacity) |f| f(e.backend.ptr, s) else e.cfg.most_drafts;
        const shared = if (e.cfg.shared_drafts > 0) e.cfg.shared_drafts else e.cfg.most_drafts; // Model.shared_drafts
        const chain = if (ladder_cap > 0) ladder_cap else e.cfg.most_drafts; // Model.shared_mtp_cap / shared_depth_ladder
        const most = @min(cap, shared, chain, e.cfg.most_drafts, if (limits) |l| l.depths[i] else e.cfg.most_drafts, @as(u32, @intCast(@max(0, s.draftRoom() - 1))));
        if (most == 0) continue;
        head.* = true;
        const cached = s.draft_chances.items;
        // a legacy cap prices by the rule's rates; a cut never starts the tail, so the measured prefix prices the rest
        const known = @min(s.draft_chances_cut orelse cached.len, cached.len, most);
        if (known > 0 and (limits == null or e.cfg.granted_depth)) {
            const prices = try a.alloc(f64, most);
            @memcpy(prices[0..known], cached[0..known]);
            const rates = try e.rule.rates(win.who(s));
            var chance = cached[known - 1];
            for (known..most) |j| {
                chance *= rates[@min(j, rates.len - 1)];
                prices[j] = chance;
            }
            pr.* = prices;
        } else {
            pr.* = try alloc.chainProbabilities(a, try e.rule.rates(win.who(s)), most);
        }
    }
    if (live == 0) {
        @memset(out, 0);
        return;
    }
    const paired = e.rule.sharedPrice(live, sampled);
    const counts = if (paired) |p|
        try alloc.allocateDrafts(a, fixed, probs, &e.cfg.shared_costs, if (e.rule.k.fixed_draft_block) p.plain else p.fixed, e.rule.row_cost.capRows(live, sampled, @max(live, e.cfg.batch_rows)), .{ .plain_ms = p.plain, .block_ms = if (e.rule.k.fixed_draft_block) p.fixed + p.head - p.plain else 0, .step_ms = if (e.rule.k.fixed_draft_block) 0 else e.cfg.mtp_step_ms, .extra_step_ms = if (e.rule.k.fixed_draft_block) 0 else e.cfg.draft_step_ms, .batched = e.cfg.draft_streams and alloc.pricedBatched(), .heads = neural, .row_ms = p.row, .least_rows = e.rule.row_cost.leastRows(live, sampled) })
    else
        try alloc.allocateDrafts(a, fixed, probs, &e.cfg.shared_costs, e.rule.overheadMs(@intCast(live), sampled), e.rule.row_cost.capRows(live, sampled, @max(live, e.cfg.batch_rows)), .{ .row_ms = e.rule.row_cost.extraMs(live, sampled), .least_rows = e.rule.row_cost.leastRows(live, sampled) });
    for (heads, out) |i, *budget| {
        budget.* = if (neural[i]) counts[i] else 0;
    }
    if (limits) |l| if (e.cfg.granted_depth) try payReserved(e, l.who, probs, heads, sampled, out);
}

// Copy lookups may advance a proposer's backoff; the reservation loop, not this depth cap, asks it once.
fn noCopy(_: *anyopaque, _: *const depth.Who) bool {
    return false;
}

const Limits = struct {
    depths: []const u32, // by plan: the most drafts the rule lets a head stream reserve
    who: []depth.Who, // by head: its last verified grant, repriced by payReserved to the rows reserved now
};

/// What the depth rule lets each head stream reserve; `out` is its scratch, `budgets` overwrites it.
fn costLimits(e: *Engine, plans: []const win.Plan, heads: []const usize, sampled: bool, out: []i64) !?Limits {
    if (!e.cfg.granted_depth and !e.cfg.limit_shared_drafts) return null;
    const a = e.arena.allocator();
    const who = try a.alloc(depth.Who, heads.len);
    for (heads, who) |i, *w| w.* = win.who(plans[i].stream);
    const probe: depth.Probe = .{ .ptr = e, .copy = noCopy };
    if (e.cfg.granted_depth) {
        for (who, out) |*w, *d| d.* = try e.rule.headDepth(w, null, probe); // each stream's grant plus slack, once
    } else if (e.cfg.plain_guard) {
        try e.rule.budgetsFor(who, probe, sampled, out, plans.len);
    } else try e.rule.budgets(who, probe, sampled, out);
    const limits = try a.alloc(u32, plans.len);
    @memset(limits, e.cfg.most_drafts);
    for (heads, out) |i, d| limits[i] = @intCast(@max(0, d));
    return .{ .depths = limits, .who = who };
}

/// Price only reserved holds; a historical zero-grant probe survives only if it received fresh rows.
fn payReserved(e: *Engine, who: []depth.Who, probs: []const []const f64, heads: []const usize, sampled: bool, out: []i64) !void {
    depth.Rule.capPass(out, e.rule.batch_rows);
    if (e.rule.k.hold_costs.len == 0) return;
    for (who, heads, out) |*w, i, d| {
        const last = w.granted orelse continue;
        if (last == 0 or d <= 0) continue;
        const kept: u32 = @intCast(@min(@as(i64, last), d)); // a grant prices no row that was not reserved
        w.granted = kept;
        var gain: f64 = 0;
        for (probs[i][0..@min(kept, probs[i].len)]) |chance| gain += chance;
        w.gain = gain;
    }
    if (e.cfg.plain_guard)
        try e.rule.payHoldsFor(who, sampled, out, probs.len)
    else
        try e.rule.payHolds(who, sampled, out);
}

test "shared draft prices: a short cached tree can grow when allocation returns more rows" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    var costs: [32]Cfg.Cost = undefined;
    for (&costs, 1..) |*c, width| c.* = .{ .width = @intCast(width), .ms = 1 };
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 32, .drafts = 15, .window_costs = &costs, .batch_rows = 32 }, 32, 15);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    var s = try @import("stream.zig").Stream.init(a, .{ .id = "growth", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try s.draft_chances.appendSlice(a, &.{ 0.8, 0.5 });
    const p: win.Plan = .{ .stream = &s, .position = 0, .kind = .none };
    var out: [1]i64 = undefined;
    try budgets(&e, &.{p}, &.{0}, &out);
    try std.testing.expectEqual(@as(i64, 15), out[0]);
}

test "shared draft prices: shared_drafts caps each stream of a round with no shared prices" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    var got: [2][2]i64 = undefined;
    for ([_]u32{ 0, 3 }, &got) |cap, *out| {
        var cfg = try Cfg.Config.init(a, .{ .exact_width = 32, .drafts = 15, .shared_drafts = cap, .batch_rows = 32 }, 32, 15);
        defer cfg.deinit(a);
        var fake: @import("fake.zig").Fake = .{ .gpa = a };
        defer fake.deinit();
        var clock: @import("fake.zig").FixedClock = .{};
        var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
        defer e.deinit();
        var one = try S.init(a, .{ .id = "one", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
        defer one.deinit(a);
        var two = try S.init(a, .{ .id = "two", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
        defer two.deinit(a);
        const plans = [_]win.Plan{ .{ .stream = &one, .position = 0, .kind = .none }, .{ .stream = &two, .position = 0, .kind = .none } };
        try budgets(&e, &plans, &.{ 0, 1 }, out);
    }
    try std.testing.expectEqualSlices(i64, &.{ 15, 15 }, &got[0]); // unpriced rows: every row the round may hold
    try std.testing.expectEqualSlices(i64, &.{ 3, 3 }, &got[1]);
}

test "shared draft prices: plain forced streams cost one row and paused streams release their rows" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    var costs: [8]Cfg.Cost = undefined;
    for (&costs, 1..) |*c, width| c.* = .{ .width = @intCast(width), .ms = 1 };
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 8, .drafts = 7, .window_costs = &costs, .batch_rows = 8 }, 8, 7);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    const S = @import("stream.zig").Stream;
    var head = try S.init(a, .{ .id = "head", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer head.deinit(a);
    var plain = try S.init(a, .{ .id = "plain", .prompt = &.{ 7, 13, 29 }, .max_new = 64, .drafts = false });
    defer plain.deinit(a);
    try head.draft_chances.appendNTimes(a, 1, 7);
    try plain.force.appendNTimes(a, 11, 5);
    const plans = [_]win.Plan{ .{ .stream = &head, .position = 0, .kind = .none }, .{ .stream = &plain, .position = 0, .kind = .forced } };
    var out: [1]i64 = undefined;
    try budgets(&e, &plans, &.{0}, &out);
    try std.testing.expectEqual(@as(i64, 6), out[0]);
    plain.paused = true;
    try budgets(&e, &plans, &.{0}, &out);
    try std.testing.expectEqual(@as(i64, 7), out[0]);
}

test "shared draft prices: a cut chance tail prices by the rule's rates, not as a measured zero" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 32, .drafts = 5, .batch_rows = 11 }, 32, 5);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    var cut = try S.init(a, .{ .id = "cut", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer cut.deinit(a);
    var zero = try S.init(a, .{ .id = "zero", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer zero.deinit(a);
    var grown = try S.init(a, .{ .id = "grown", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer grown.deinit(a);
    try cut.draft_chances.appendSlice(a, &.{ 0.9, 0.4, 0, 0, 0 });
    cut.draft_chances_cut = 2; // the chain cut left the last three chances unknown
    try zero.draft_chances.appendSlice(a, &.{ 0.9, 0.4, 0, 0, 0 }); // main's rule: that tail priced as measured zeros
    const rates = try e.rule.rates(win.who(&grown));
    var continuation = [_]f64{ 0.9, 0.4, 0, 0, 0 };
    for (continuation[2..], 2..) |*c, j| c.* = continuation[j - 1] * rates[@min(j, rates.len - 1)];
    try grown.draft_chances.appendSlice(a, &continuation);
    const cutp: win.Plan = .{ .stream = &cut, .position = 0, .kind = .none };
    const zerop: win.Plan = .{ .stream = &zero, .position = 0, .kind = .none };
    const grownp: win.Plan = .{ .stream = &grown, .position = 0, .kind = .none };
    var out: [3]i64 = undefined;
    try budgets(&e, &.{ cutp, grownp, zerop }, &.{ 0, 1, 2 }, &out);
    try std.testing.expect(out[0] > out[2]); // main's rule prices the cut tail as measured zeros
    try std.testing.expectEqual(out[1], out[0]); // the cut stream prices as the rate continuation
}

test "shared draft prices: batch-scaled depth ladder caps C1-2->7, C3-4->3, C5-8->2, C9+->1" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    var cfg = try Cfg.Config.init(a, .{
        .exact_width = 8,
        .drafts = 7,
        .shared_depth_ladder = .{ 7, 3, 2, 1, 3, 3 },
        .batch_rows = 64,
    }, 8, 7);
    defer cfg.deinit(a);
    try std.testing.expectEqual(@as(u32, 7), cfg.sharedCapFor(1));
    try std.testing.expectEqual(@as(u32, 7), cfg.sharedCapFor(2));
    try std.testing.expectEqual(@as(u32, 3), cfg.sharedCapFor(3));
    try std.testing.expectEqual(@as(u32, 3), cfg.sharedCapFor(4));
    try std.testing.expectEqual(@as(u32, 2), cfg.sharedCapFor(5));
    try std.testing.expectEqual(@as(u32, 2), cfg.sharedCapFor(8));
    try std.testing.expectEqual(@as(u32, 1), cfg.sharedCapFor(9));
    try std.testing.expectEqual(@as(u32, 1), cfg.sharedCapFor(16));
    try std.testing.expectEqual(@as(u32, 3), cfg.sharedCapFor(32));
    try std.testing.expectEqual(@as(u32, 3), cfg.sharedCapFor(64));
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    var ss: [16]S = undefined;
    var plans: [16]win.Plan = undefined;
    var heads: [16]usize = undefined;
    var out: [16]i64 = undefined;
    for (0..16) |i| {
        ss[i] = try S.init(a, .{ .id = "s", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
        plans[i] = .{ .stream = &ss[i], .position = 0, .kind = .none };
        heads[i] = i;
    }
    defer for (&ss) |*s| s.deinit(a);
    for ([_][2]usize{ .{ 2, 7 }, .{ 4, 3 }, .{ 8, 2 }, .{ 16, 1 } }) |case| {
        try budgets(&e, plans[0..case[0]], heads[0..case[0]], out[0..case[0]]);
        for (out[0..case[0]]) |got| try std.testing.expectEqual(@as(i64, @intCast(case[1])), got);
    }
}
