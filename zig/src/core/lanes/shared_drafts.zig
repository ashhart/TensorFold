//! Price next-round head rows before proposing, retaining the last full node prices through zero-grant rounds.
const std = @import("std");
const win = @import("windows.zig");
const alloc = @import("allocate.zig");
const Engine = @import("engine.zig").Engine;
const depth = @import("depth.zig");
const ctx = @import("ctx_bucket.zig");

/// Model.pair_drafts: a round whose head drafts go to exactly two readers caps each reader at `most` (0: off).
pub fn pairCap(most: u32, depths: []i64) void {
    var readers: usize = 0;
    for (depths) |d| readers += @intFromBool(d > 0);
    if (most == 0 or readers != 2) return;
    for (depths) |*d| d.* = @min(d.*, most);
}

pub fn budgets(e: *Engine, plans: []const win.Plan, heads: []const usize, out: []i64) !void {
    const a = e.arena.allocator();
    const fixed = try a.alloc(u32, plans.len);
    const probs = try a.alloc([]const f64, plans.len);
    const neural = try a.alloc(bool, plans.len);
    const sampled = win.anySampled(plans);
    const limits = try costLimits(e, plans, heads, sampled, out);
    var total_live: usize = 0;
    for (plans) |p| total_live += @intFromBool(!p.stream.finished and !p.stream.paused);
    var live: usize = 0;
    var ctx_sum: u128 = 0;
    for (plans, fixed, probs, neural, 0..) |p, *fx, *pr, *head, i| {
        const s = p.stream;
        fx.* = @intFromBool(!s.finished and !s.paused);
        pr.* = &.{};
        head.* = false;
        if (s.finished or s.paused) continue;
        live += 1;
        ctx_sum += ctx.planPos(p);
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
        if (!s.drafts or !e.cfg.shared_heads) continue; // Model.shared_heads: no head drafts in a shared round
        const cap = if (e.backend.vtable.draft_capacity) |f| f(e.backend.ptr, s) else e.cfg.most_drafts;
        const shared = if (e.cfg.shared_drafts > 0) e.cfg.shared_drafts else e.cfg.most_drafts; // Model.shared_drafts
        const raw_chain = if (e.cfg.shared_mtp_cap > 0) e.cfg.shared_mtp_cap else e.cfg.most_drafts; // Model.shared_mtp_cap
        const chain = if (total_live >= 4 and e.cfg.shared_mtp_cap > 0)
            @min(raw_chain, @as(u32, @intCast(@max(@as(usize, 1), e.cfg.batch_rows / total_live -| 1))))
        else
            raw_chain;
        const most = @min(cap, shared, chain, e.cfg.most_drafts, if (limits) |l| l.depths[i] else e.cfg.most_drafts, @as(u32, @intCast(@max(0, s.draftRoom() - 1))));
        if (most == 0) continue;
        head.* = true;
        const cached = s.draft_chances.items;
        // a legacy cap prices by the rule's rates; a cut never starts the tail, so the measured prefix prices the rest
        const known = @min(s.draft_chances_cut orelse cached.len, cached.len, most);
        if (known > 0 and (limits == null or e.cfg.granted_depth)) {
            const prices = try a.alloc(f64, most);
            @memcpy(prices[0..known], cached[0..known]);
            const w = win.who(s);
            var chance = cached[known - 1];
            for (known..most) |j| {
                chance *= try tailRate(&e.rule, w, j);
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
    const bucket = ctx.of(@intCast(ctx_sum / live));
    const paired = e.rule.sharedPriceAt(live, bucket, sampled);
    const least_rows = e.rule.row_cost.leastRowsAt(live, bucket, sampled);
    const counts = if (paired) |p|
        try alloc.allocateDrafts(a, fixed, probs, &e.cfg.shared_costs, if (e.rule.k.fixed_draft_block) p.plain else p.fixed, e.rule.row_cost.capRowsAt(live, bucket, sampled, @max(live, e.cfg.batch_rows)), .{ .plain_ms = p.plain, .block_ms = if (e.rule.k.fixed_draft_block) p.fixed + p.head - p.plain else 0, .step_ms = if (e.rule.k.fixed_draft_block) 0 else e.cfg.mtp_step_ms, .extra_step_ms = if (e.rule.k.fixed_draft_block) 0 else e.cfg.draft_step_ms, .batched = e.cfg.draft_streams and alloc.pricedBatched(), .heads = neural, .row_ms = p.row, .least_rows = least_rows })
    else
        try alloc.allocateDrafts(a, fixed, probs, &e.cfg.shared_costs, e.rule.overheadMsAt(@intCast(live), bucket, sampled), e.rule.row_cost.capRowsAt(live, bucket, sampled, @max(live, e.cfg.batch_rows)), .{ .row_ms = e.rule.row_cost.extraMsAt(live, bucket, sampled), .least_rows = least_rows });
    // Snap flat-bucket hardware tiles up to their ceiling (16/32/64 rows) so C=1 and C=4 never waste free tile slots
    // or thrash CUDA graph captures with uneven splits.
    var snap_on = true;
    if (std.c.getenv("TF_MG_BUCKET_SNAP")) |v| {
        const sv = std.mem.span(v);
        snap_on = !(std.mem.eql(u8, sv, "0") or std.mem.eql(u8, sv, "false"));
    }
    if (snap_on and !e.cfg.shared_costs.empty() and heads.len == live and (live == 1 or live == 2 or live == 4)) {
        var all_n = true;
        var tot_r: usize = 0;
        for (plans, fixed, counts, neural) |p, fx, cnt, is_n| {
            if (p.stream.finished or p.stream.paused) continue;
            if (!is_n) all_n = false;
            tot_r += fx + (if (is_n) cnt else 0);
        }
        if (all_n and tot_r > live) {
            const target_tot: usize = if (tot_r > 32) 64 else if (tot_r > 16) 32 else 16;
            if (target_tot > 0 and target_tot <= e.cfg.batch_rows) {
                const c_cur = e.cfg.shared_costs.get(@intCast(tot_r));
                const c_tgt = e.cfg.shared_costs.get(@intCast(target_tot));
                if (c_cur != null and c_tgt != null and c_cur.? == c_tgt.?) {
                    const per_s: u32 = @intCast(target_tot / live - 1);
                    for (heads) |i| counts[i] = @min(per_s, @as(u32, @intCast(probs[i].len)));
                }
            }
        }
    }
    for (heads, out) |i, *budget| {
        budget.* = if (neural[i]) counts[i] else 0;
    }
    if (limits) |l| {
        if (e.cfg.granted_depth) {
            try payReserved(e, l.who, probs, heads, sampled, bucket, out);
        } else if (e.rule.k.hold_costs.len > 0) try payPass(e, l.who, probs, heads, sampled, out);
    }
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
    const bucket = ctx.ofPlans(plans);
    if (e.cfg.granted_depth) {
        for (who, out) |*w, *d| d.* = try e.rule.headDepth(w, null, probe); // each stream's grant plus slack, once
    } else if (e.cfg.plain_guard) {
        try e.rule.budgetsForAt(who, probe, sampled, out, plans.len, bucket);
    } else try e.rule.budgetsForAt(who, probe, sampled, out, who.len, bucket);
    const limits = try a.alloc(u32, plans.len);
    @memset(limits, e.cfg.most_drafts);
    for (heads, out) |i, d| limits[i] = @intCast(@max(0, d));
    return .{ .depths = limits, .who = who };
}

/// Freshly observed rate at `at`, else prior-scaled miss rate from the nearest fresh shallower depth.
pub fn tailRate(r: *depth.Rule, who: depth.Who, at: usize) !f64 {
    const p = try r.rates(who);
    const st = &who.state.*.?;
    const idx = @min(at, p.len - 1);
    const every = r.k.depth_probe_every;
    if (idx < st.seen.len and st.seen[idx] > 0 and (every == 0 or st.depth_rounds - st.seen[idx] < every)) return p[idx];
    var k = idx;
    while (k > 0) {
        k -= 1;
        if (k < st.seen.len and st.seen[k] > 0 and (every == 0 or st.depth_rounds - st.seen[k] < every)) {
            const prior_k = r.prior[@min(k, r.prior.len - 1)];
            const prior_i = r.prior[@min(idx, r.prior.len - 1)];
            if (prior_k >= 1.0) return p[k];
            return std.math.clamp(1.0 - (1.0 - p[k]) * (1.0 - prior_i) / (1.0 - prior_k), 0.0, 1.0);
        }
    }
    return p[idx];
}

/// Mark trimmed shared drafts `[kept, offered)` fresh at `depth_rounds` to cool down re-probing.
pub fn markTrimmed(who: depth.Who, kept: usize, offered: usize) void {
    const st = &(who.state.* orelse return);
    if (st.depth_rounds == 0) return;
    const end = @min(offered, st.seen.len);
    if (kept >= end) return; // a grant past the stream's seen table (prior shorter than the drafts) marks nothing
    for (kept..end) |j| st.seen[j] = st.depth_rounds;
}

/// Price only reserved holds; a historical zero-grant probe survives only if it received fresh rows.
fn payReserved(e: *Engine, who: []depth.Who, probs: []const []const f64, heads: []const usize, sampled: bool, bucket: u8, out: []i64) !void {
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
        try e.rule.payHoldsForAt(who, sampled, out, probs.len, bucket)
    else
        try e.rule.payHoldsForAt(who, sampled, out, who.len, bucket);
}

/// A drafter's timed hold pass under a legacy cap: each head's reserved depth is the hold the rule prices.
fn payPass(e: *Engine, who: []depth.Who, probs: []const []const f64, heads: []const usize, sampled: bool, out: []i64) !void {
    for (who, heads, out) |*w, i, d| {
        if (d <= 0) continue;
        const kept: usize = @intCast(@min(d, @as(i64, @intCast(probs[i].len))));
        w.granted = @intCast(kept); // its rows and expected tokens this round, not its last verified grant
        var gain: f64 = 0;
        for (probs[i][0..kept]) |chance| gain += chance;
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

test "shared draft prices: high-acceptance streams escape a three-draft prior cap to a wider tile without crossing an expensive cliff" {
    const a = std.testing.allocator;
    const Cfg = @import("config.zig");
    const S = @import("stream.zig").Stream;
    var costs: [32]Cfg.Cost = undefined;
    for (&costs, 1..) |*c, row| {
        const ms: f64 = if (row <= 8) 88.0 else if (row <= 16) 157.0 else 320.0;
        c.* = .{ .width = @intCast(row), .ms = ms };
    }
    var cfg = try Cfg.Config.init(a, .{ .exact_width = 16, .drafts = 15, .allocate_shared_drafts = true, .draft_probabilities = true, .draft_streams = true, .hidden_rows = true, .window_costs = &costs, .batch_rows = 32 }, 16, 15);
    defer cfg.deinit(a);
    var fake: @import("fake.zig").Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();

    var s1 = try S.init(a, .{ .id = "high1", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s1.deinit(a);
    var s2 = try S.init(a, .{ .id = "high2", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s2.deinit(a);
    try s1.draft_chances.appendSlice(a, &.{ 0.99, 0.98, 0.97 });
    try s2.draft_chances.appendSlice(a, &.{ 0.99, 0.98, 0.97 });
    const plans = [_]win.Plan{ .{ .stream = &s1, .position = 0, .kind = .none }, .{ .stream = &s2, .position = 0, .kind = .none } };
    var out: [2]i64 = undefined;

    // Prior tail alone keeps both streams at rows=8 (3+3 drafts).
    try budgets(&e, &plans, &.{ 0, 1 }, &out);
    try std.testing.expectEqual(@as(i64, 6), out[0] + out[1]);

    // Low acceptance keeps them at rows<=8.
    for (0..20) |_| {
        try e.rule.observeDepth(win.who(&s1), 3, 1);
        try e.rule.observeDepth(win.who(&s2), 3, 1);
    }
    try budgets(&e, &plans, &.{ 0, 1 }, &out);
    try std.testing.expect(out[0] + out[1] <= 6);

    // High acceptance escapes rows=8 -> rows=16 (14 drafts) without crossing the 17-row cliff.
    for (0..25) |_| {
        try e.rule.observeDepth(win.who(&s1), 3, 3);
        try e.rule.observeDepth(win.who(&s2), 3, 3);
    }
    try budgets(&e, &plans, &.{ 0, 1 }, &out);
    try std.testing.expectEqual(@as(i64, 14), out[0] + out[1]);
}

test "tailRate: unobserved tail scales from last fresh depth without mutating prior, and markTrimmed cools down" {
    const a = std.testing.allocator;
    const empty: @import("table.zig").Table = .{};
    const prior = [_]f64{ 0.85, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50 };
    var r: depth.Rule = .{
        .gpa = a,
        .prior = &prior,
        .most_drafts = 7,
        .family_costs = &empty,
        .shared_costs = &empty,
        .mtp_step_ms = 0,
        .plain_guard = false,
        .node_probabilities = true,
        .batch_rows = 32,
    };
    defer r.deinit();
    var st: ?depth.State = null;
    defer if (st) |*s| s.deinit(a);
    const w: depth.Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };

    // Before any observation, tailRate returns the untouched prior.
    try std.testing.expectApproxEqAbs(prior[3], try tailRate(&r, w, 3), 1e-12);

    // 20 rounds accepting all 3 granted drafts move p[0..3], leave p[3..] untouched, and raise tailRate(3).
    for (0..20) |_| try r.observeDepth(w, 3, 3);
    const rates = try r.rates(w);
    try std.testing.expectEqual(prior[3], rates[3]);
    const want = 1.0 - (1.0 - rates[2]) * (1.0 - prior[3]) / (1.0 - prior[2]);
    try std.testing.expect(want > 0.90);
    try std.testing.expectApproxEqAbs(want, try tailRate(&r, w, 3), 1e-12);

    // Trimming a speculative deeper tail cools down depth 3..7 for depth_probe_every rounds.
    markTrimmed(w, 3, 7);
    for (0..r.k.depth_probe_every - 1) |_| {
        try r.observeDepth(w, 3, 3);
        try std.testing.expectApproxEqAbs(prior[3], try tailRate(&r, w, 3), 1e-12);
    }
    try r.observeDepth(w, 3, 3);
    const updated = 1.0 - (1.0 - (try r.rates(w))[2]) * (1.0 - prior[3]) / (1.0 - prior[2]);
    try std.testing.expectApproxEqAbs(updated, try tailRate(&r, w, 3), 1e-12);
}

test "markTrimmed: a grant past the stream's seen table marks nothing" {
    const a = std.testing.allocator;
    const empty: @import("table.zig").Table = .{};
    const prior = [_]f64{ 0.85, 0.75 };
    var r: depth.Rule = .{
        .gpa = a,
        .prior = &prior,
        .most_drafts = 2,
        .family_costs = &empty,
        .shared_costs = &empty,
        .mtp_step_ms = 0,
        .plain_guard = false,
        .node_probabilities = true,
        .batch_rows = 32,
    };
    defer r.deinit();
    var st: ?depth.State = null;
    defer if (st) |*s| s.deinit(a);
    const w: depth.Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    try r.observeDepth(w, 2, 2);
    const before = st.?.seen[0..2].*;
    markTrimmed(w, 3, 7);
    try std.testing.expectEqualSlices(u64, &before, st.?.seen);
}

test "shared draft prices: the pair cap takes rounds of exactly two drafting readers only" {
    const Case = struct { most: u32, in: []const i64, want: []const i64 };
    const cases = [_]Case{
        .{ .most = 3, .in = &.{ 7, 7 }, .want = &.{ 3, 3 } },
        .{ .most = 3, .in = &.{ 2, 7 }, .want = &.{ 2, 3 } },
        .{ .most = 3, .in = &.{ 7, 0, 5 }, .want = &.{ 3, 0, 3 } },
        .{ .most = 3, .in = &.{7}, .want = &.{7} },
        .{ .most = 3, .in = &.{ 7, 0 }, .want = &.{ 7, 0 } },
        .{ .most = 3, .in = &.{ 7, 7, 7 }, .want = &.{ 7, 7, 7 } },
        .{ .most = 3, .in = &.{ 7, 7, 7, 7 }, .want = &.{ 7, 7, 7, 7 } },
        .{ .most = 0, .in = &.{ 7, 7 }, .want = &.{ 7, 7 } },
    };
    for (cases) |c| {
        var depths: [4]i64 = undefined;
        @memcpy(depths[0..c.in.len], c.in);
        pairCap(c.most, depths[0..c.in.len]);
        try std.testing.expectEqualSlices(i64, c.want, depths[0..c.in.len]);
    }
}
