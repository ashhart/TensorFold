//! Price next-round head rows before proposing, retaining the last full node prices through zero-grant rounds.
const std = @import("std");
const win = @import("windows.zig");
const alloc = @import("allocate.zig");
const Engine = @import("engine.zig").Engine;
const depth = @import("depth.zig");

pub fn budgets(e: *Engine, plans: []const win.Plan, heads: []const usize, out: []i64) !void {
    return budgetsWithPolicy(e, plans, heads, out, win.AdaptiveDepthPolicy.fromEnv());
}

pub fn budgetsWithPolicy(e: *Engine, plans: []const win.Plan, heads: []const usize, out: []i64, policy: win.AdaptiveDepthPolicy) !void {
    const a = e.arena.allocator();
    const fixed = try a.alloc(u32, plans.len);
    const probs = try a.alloc([]const f64, plans.len);
    const neural = try a.alloc(bool, plans.len);
    const sampled = win.anySampled(plans);
    var live: usize = 0;
    for (plans) |p| if (!p.stream.finished and !p.stream.paused) {
        live += 1;
    };
    const uniform = policy.isUniform(e.cfg.uniform_shared_min_b, live);
    const limits = if (uniform) null else try costLimits(e, plans, heads, sampled, out);
    const ladder_cap = if (uniform) policy.depthCapFor(e.cfg, live) else e.cfg.sharedCapFor(live);
    const caps = try a.alloc(u32, if (uniform) plans.len else 0);
    if (uniform) @memset(caps, 0);
    var n_copy: u64 = 0;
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
            n_copy += 1;
            if (!uniform) {
                const rate = if (e.cfg.own_copy_rates) win.copiedRate(e, s, copy.recalled) else e.cfg.copy_rate;
                pr.* = try alloc.chainProbabilities(a, &.{rate}, copy.tokens.len);
            }
            continue;
        }
        if (!s.drafts) continue;
        const cap = if (e.backend.vtable.draft_capacity) |f| f(e.backend.ptr, s) else e.cfg.most_drafts;
        const shared = if (e.cfg.shared_drafts > 0) e.cfg.shared_drafts else e.cfg.most_drafts; // Model.shared_drafts
        const chain = if (ladder_cap > 0) ladder_cap else e.cfg.most_drafts; // Model.shared_mtp_cap / shared_depth_ladder
        const most = @min(cap, shared, chain, e.cfg.most_drafts, if (limits) |l| l.depths[i] else e.cfg.most_drafts, @as(u32, @intCast(@max(0, s.draftRoom() - 1))));
        if (most == 0) continue;
        head.* = true;
        if (uniform) {
            caps[i] = most;
            continue;
        }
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
    if (uniform) {
        var fixed_rows: u64 = 0;
        var n_neural: u64 = 0;
        for (fixed, neural) |fx, is_head| {
            fixed_rows += fx;
            n_neural += @intFromBool(is_head);
        }
        const n_slots = n_neural + n_copy;
        const max_rows: u64 = @max(@as(u64, live), @as(u64, e.cfg.batch_rows));
        const per_lane: u32 = if (n_slots > 0)
            @intCast(@min(@as(u64, e.cfg.most_drafts), (max_rows -| fixed_rows) / n_slots))
        else
            0;
        for (heads, out) |i, *budget| {
            budget.* = if (neural[i]) @min(caps[i], per_lane) else 0;
        }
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
    // Batched drafters (`draft_streams == true`, no separate `hold_costs` table) read drafter weights 1x across all
    // active streams in the round. When at least one peer is drafting, never lock live peers into serial zero-grant
    // plain backoff (`probePlain` 8..64 rounds): lift their cap to slack so `allocateDrafts` prices every stream
    // fairly on its acceptance curve (`0` starved streams at C=64).
    if (e.cfg.draft_streams and e.cfg.granted_depth and e.cfg.plain_guard and heads.len >= 2 and e.rule.k.hold_costs.len == 0) {
        var any_positive = false;
        for (out) |d| if (d > 0) {
            any_positive = true;
            break;
        };
        if (any_positive) {
            const lift: i64 = @intCast(@min(e.cfg.most_drafts, @max(@as(u32, 1), e.cfg.k.draft_slack)));
            for (heads, who, out) |i, w, *d| {
                if (d.* != 0) continue;
                const s = plans[i].stream;
                if (s.finished or s.paused or !s.drafts or s.force.items.len > 0) continue;
                if (s.draftRoom() <= 1) continue;
                if ((w.granted orelse 1) == 0) d.* = lift;
            }
        }
    }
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

test "V14-P1 shared draft prices: batched=true eliminates C=64 starvation cliff vs batched=false" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    const n_streams: usize = 64;
    const shared_costs = [_]Cfg.Cost{
        .{ .width = 1, .ms = 12.0 },
        .{ .width = 64, .ms = 68.0 },
        .{ .width = 128, .ms = 80.0 },
        .{ .width = 256, .ms = 104.0 },
        .{ .width = 320, .ms = 116.0 },
    };

    var starved_serial: usize = 0;
    var starved_batched: usize = 0;
    for ([_]bool{ false, true }) |is_batched| {
        var cfg = try Cfg.Config.init(a, .{
            .exact_width = 16,
            .drafts = 15,
            .draft_probabilities = true,
            .granted_depth = true,
            .plain_guard = true,
            .draft_streams = is_batched,
            .fixed_draft_block = true,
            .draft_slack = 4,
            .shared_costs = &shared_costs,
            .shared_depth_ladder = .{ 15, 7, 5, 4, 4, 4 },
            .batch_rows = 320,
            .max_streams = 64,
        }, 16, 15);
        defer cfg.deinit(a);
        var fake: @import("fake.zig").Fake = .{ .gpa = a };
        defer fake.deinit();
        var clock: @import("fake.zig").FixedClock = .{};
        var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
        defer e.deinit();

        var ss: [n_streams]S = undefined;
        var plans: [n_streams]win.Plan = undefined;
        var heads: [n_streams]usize = undefined;
        var out: [n_streams]i64 = undefined;
        for (0..n_streams) |i| {
            ss[i] = try S.init(a, .{ .id = "c64", .prompt = &.{ 7, 13, 29 }, .max_new = 128 });
            try ss[i].draft_chances.appendSlice(a, &.{ 0.88, 0.72, 0.58, 0.45 });
            // Simulate half the cohort hitting an early zero-grant round (triggers probePlain backoff on serial drafter)
            ss[i].granted = if (i % 2 == 0) 3 else 0;
            plans[i] = .{ .stream = &ss[i], .position = 0, .kind = .none };
            heads[i] = i;
        }
        defer for (&ss) |*s| s.deinit(a);

        // Two rounds: round 1 puts zero-grant streams into probePlain backoff on serial; round 2 shows starvation vs batched fairness
        try budgets(&e, &plans, &heads, &out);
        try budgets(&e, &plans, &heads, &out);

        var zeros: usize = 0;
        for (out) |b| if (b == 0) {
            zeros += 1;
        };
        if (is_batched) starved_batched = zeros else starved_serial = zeros;
    }
    try std.testing.expect(starved_serial > 0);
    try std.testing.expectEqual(@as(usize, 0), starved_batched);
}

test "V14-P1B uniform shared depth produces 1 constant total_verify_rows across heterogeneous C=64 streams while honoring draftRoom and batch_rows" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    const n_streams: usize = 64;
    const shared_costs = [_]Cfg.Cost{
        .{ .width = 1, .ms = 12.0 },
        .{ .width = 64, .ms = 68.0 },
        .{ .width = 128, .ms = 80.0 },
        .{ .width = 192, .ms = 92.0 },
        .{ .width = 256, .ms = 104.0 },
        .{ .width = 320, .ms = 116.0 },
    };

    var cfg = try Cfg.Config.init(a, .{
        .exact_width = 16,
        .drafts = 15,
        .allocate_shared_drafts = true,
        .draft_probabilities = true,
        .granted_depth = true,
        .plain_guard = true,
        .draft_streams = true,
        .fixed_draft_block = true,
        .draft_slack = 15,
        .shared_costs = &shared_costs,
        .shared_depth_ladder = .{ 15, 7, 5, 4, 4, 3 },
        .uniform_shared_min_b = 8,
        .batch_rows = 512,
        .max_streams = 64,
    }, 16, 15);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();

    var ss: [n_streams]S = undefined;
    var plans: [n_streams]win.Plan = undefined;
    var heads: [n_streams]usize = undefined;
    var out: [n_streams]i64 = undefined;
    for (0..n_streams) |i| {
        ss[i] = try S.init(a, .{ .id = "u64", .prompt = &.{ 7, 13, 29 }, .max_new = 128 });
        // Wildly heterogeneous cached confidences & initial held depths (simulating Round 0 open.zig + conf_m variance)
        const base_p: f64 = 0.25 + 0.01 * @as(f64, @floatFromInt(i % 64));
        try ss[i].draft_chances.appendSlice(a, &.{ base_p, base_p * 0.6, base_p * 0.3, base_p * 0.1 });
        ss[i].granted = @as(u32, @intCast(i % 4));
        plans[i] = .{ .stream = &ss[i], .position = 0, .kind = .head, .held = @intCast(3 + (i % 5)) };
        heads[i] = i;
    }
    defer for (&ss) |*s| s.deinit(a);

    // 1. win.allocate snaps all heterogeneous plans cleanly to uniform ladder depth 3 -> total_verify_rows = 64 * 4 = 256!
    try win.allocate(&e, &plans);
    var total_rows: usize = 0;
    for (plans) |p| {
        try std.testing.expectEqual(@as(usize, 3), p.count());
        total_rows += 1 + p.count();
    }
    try std.testing.expectEqual(@as(usize, 256), total_rows);

    // 2. shared_drafts.budgets assigns exact uniform depth 3 to every active lane (zero variance across streams)
    try budgets(&e, &plans, &heads, &out);
    for (out) |d| try std.testing.expectEqual(@as(i64, 3), d);

    // 3. Per-slot draftRoom cap honored cleanly for a finishing stream (max_new=2 -> draftRoom=2 -> depth=1)
    ss[63].max_new = 2;
    try budgets(&e, &plans, &heads, &out);
    for (out[0..63]) |d| try std.testing.expectEqual(@as(i64, 3), d);
    try std.testing.expectEqual(@as(i64, 1), out[63]);

    // 4. Tight batch_rows budget (192 -> 64 fixed + 64 * 2 drafts) caps all lanes uniformly at 2
    cfg.batch_rows = 192;
    ss[63].max_new = 128;
    try budgets(&e, &plans, &heads, &out);
    for (out) |d| try std.testing.expectEqual(@as(i64, 2), d);
}

test "V15-C5 dynamic drain-tail depth escalation: deterministic B=64..1 alignment and zero graph bucket explosion" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    const n_streams: usize = 64;
    const shared_costs = [_]Cfg.Cost{
        .{ .width = 1, .ms = 12.0 },
        .{ .width = 64, .ms = 68.0 },
        .{ .width = 128, .ms = 80.0 },
        .{ .width = 192, .ms = 92.0 },
        .{ .width = 256, .ms = 104.0 },
        .{ .width = 320, .ms = 116.0 },
    };

    const GraphShape = struct { lanes: usize, total_rows: usize, widest: usize };
    const policy = win.AdaptiveDepthPolicy.parse("1");

    for ([_]u32{ 2, 3 }) |c64_d| {
        var cfg = try Cfg.Config.init(a, .{
            .exact_width = 16,
            .drafts = 15,
            .allocate_shared_drafts = true,
            .draft_probabilities = true,
            .granted_depth = true,
            .plain_guard = true,
            .draft_streams = true,
            .fixed_draft_block = true,
            .draft_slack = 15,
            .shared_costs = &shared_costs,
            .shared_depth_ladder = .{ 15, 7, 5, 4, 4, c64_d },
            .uniform_shared_min_b = 8,
            .batch_rows = 512,
            .max_streams = 64,
        }, 16, 15);
        defer cfg.deinit(a);
        var fake: @import("fake.zig").Fake = .{ .gpa = a };
        defer fake.deinit();
        var clock: @import("fake.zig").FixedClock = .{};
        var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
        defer e.deinit();

        var ss: [n_streams]S = undefined;
        var plans: [n_streams]win.Plan = undefined;
        var heads: [n_streams]usize = undefined;
        var out: [n_streams]i64 = undefined;
        for (0..n_streams) |i| {
            ss[i] = try S.init(a, .{ .id = "drain", .prompt = &.{ 7, 13, 29 }, .max_new = 256 });
            const base_p: f64 = 0.25 + 0.01 * @as(f64, @floatFromInt(i % 64));
            try ss[i].draft_chances.appendSlice(a, &.{ base_p, base_p * 0.7, base_p * 0.4, base_p * 0.2 });
            ss[i].granted = @as(u32, @intCast(i % 5));
            heads[i] = i;
        }
        defer for (&ss) |*s| s.deinit(a);

        // Drain sweep across all bucket boundaries and inside each bucket:
        const drain_bs = [_]usize{ 64, 48, 33, 32, 24, 17, 16, 12, 9, 8, 6, 4, 2 };
        var unique_shapes = std.AutoHashMap(GraphShape, void).init(a);
        defer unique_shapes.deinit();

        for (drain_bs) |b| {
            const exp_d: u32 = if (b > 32)
                c64_d
            else if (b > 16)
                (if (c64_d == 2) @as(u32, 3) else @as(u32, 4))
            else if (b > 8)
                4
            else
                6;

            // Simulate 8 consecutive rounds at fixed `b` with varying held depths & per-stream confidences:
            // must produce 1 IDENTICAL uniform shape every single round (zero graph bucket thrash!).
            for (0..8) |round_idx| {
                for (0..b) |i| {
                    ss[i].finished = false;
                    ss[i].paused = false;
                    plans[i] = .{
                        .stream = &ss[i],
                        .position = round_idx,
                        .kind = .head,
                        .held = @intCast(exp_d + ((i + round_idx) % 4)),
                    };
                }
                try budgetsWithPolicy(&e, plans[0..b], heads[0..b], out[0..b], policy);
                for (out[0..b]) |d| try std.testing.expectEqual(@as(i64, exp_d), d);

                try win.allocateWithPolicy(&e, plans[0..b], policy);
                var total_rows: usize = 0;
                var widest: usize = 0;
                for (plans[0..b]) |p| {
                    try std.testing.expectEqual(@as(usize, exp_d), p.count());
                    const rows = 1 + p.count();
                    total_rows += rows;
                    widest = @max(widest, rows);
                }
                try std.testing.expectEqual(b * (exp_d + 1), total_rows);
                try std.testing.expectEqual(@as(usize, exp_d + 1), widest);
                try unique_shapes.put(.{ .lanes = b, .total_rows = total_rows, .widest = widest }, {});
            }
        }
        // Exactly 1 graph shape per distinct `B` tested (13 shapes across 13*8 = 104 rounds -> zero graph explosion!).
        try std.testing.expectEqual(drain_bs.len, unique_shapes.count());

        // B = 1 remains dynamic solo (non-uniform), keeping full up-to-15 depth capability.
        try std.testing.expect(!policy.isUniform(cfg.uniform_shared_min_b, 1));
    }
}
