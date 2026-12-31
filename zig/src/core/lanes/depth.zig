//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth and FamilyRounds._head_depth).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Predictor = @import("adaptive_depth.zig").Predictor;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");
const ctx = @import("ctx_bucket.zig");
pub const pricedBatched = alloc.pricedBatched;
pub const Constants = @import("depth_constants.zig").Constants;
pub const HoldCost = @import("hold_price.zig").HoldCost;
const hold_price = @import("hold_price.zig");

/// A stream's acceptance by depth and probe counters (Python `_depth_state[stream]`).
pub const State = struct {
    p: []f64,
    rounds: u64 = 0,
    last: ?i64 = null, // the depth this rule last chose: another must beat it by depth_margin
    probe: ?i64 = null, // a probe's depth for the next round (a lone window keeps it)
    landed: bool = false, // the last round kept a probe and it landed: this one asks without waiting
    probes: u32 = 0, // asks in a row after a grant of none
    plain: ?u64 = null,
    wait: ?u64 = null,
    ms: ?Table = null, // plain_guard: the stream's own round times for the active context bucket
    ms_bucket: u8 = 0,
    ms_ctx: ctx.StateTables = .{},
    copy_ms: ?Table = null, // opt-in copy prices, independent of the head depth rule
    copy_plain: ?u64 = null,
    copy_wait: ?u64 = null,
    copy_band: ?usize = null,
    copy_rounds: u64 = 0,
    predictors: []Predictor = &.{},
    seen: []u64 = &.{},
    observed: []u64 = &.{}, // sampled probes: the last real outcome at each depth
    depth_rounds: u64 = 0,
    adjusted: u64 = 0, // TF_ADAPTIVE_DEPTH's forecasts in place of the fixed-rate step (#8034's adjusted_estimates)
    reprobe: @import("shared_reprobe.zig").Track = .{},
    gain: @import("block_gain.zig").Gain = .{},

    pub fn deinit(st: *State, gpa: Allocator) void {
        gpa.free(st.p);
        gpa.free(st.predictors);
        if (st.seen.len > 0) gpa.free(st.seen);
        gpa.free(st.observed);
        if (st.ms) |*t| t.deinit(gpa);
        st.ms_ctx.deinit(gpa);
        if (st.copy_ms) |*t| t.deinit(gpa);
    }

    pub fn selectMs(st: *State, bucket: u8) *Table {
        return st.ms_ctx.select(&st.ms, &st.ms_bucket, bucket);
    }

    pub fn syncMs(st: *State, bucket: u8) void {
        st.ms_ctx.sync(&st.ms, &st.ms_bucket, bucket);
    }
};

/// What the rule reads of a stream when it decides.
pub const Who = struct {
    state: *?State,
    draft_room: i64,
    finished: bool,
    forced: bool,
    granted: ?u32 = null,
    grant_short: bool = false, // the last grant left some held drafts unverified (the width did not bind)
    gain: ?f64 = null, // the drafts its last grant expected to keep (null: none priced)
    stream: ?*anyopaque = null,
    sampled: bool = false, // keyed draws: host work a row that a greedy round does not have
    lone: bool = false, // a lone round priced from the stream's own times (lone_costs), whatever plain_guard says
    streams: usize = 1, // the round's streams, copies and greedy ones too
    ctx_bucket: u8 = 0,
    ctx_pos: ?u64 = null,
    first_costs: ?*const Table = null,
};

/// Whether a copied continuation is ahead of a stream (the round loop proposes; Python `_copy_proposal`).
pub const Probe = struct {
    ptr: *anyopaque,
    copy: *const fn (ptr: *anyopaque, who: *const Who) bool,
};

/// A shared round's time past its forward: `ms` without its head steps, `head` the steps' modeled time.
pub const Overhead = struct { streams: u32, ctx_bucket: u8 = 0, ms: f64, head: f64 = 0.0 };

pub const Rule = struct {
    pub const copyRows = @import("copy_rule.zig").rows;
    gpa: Allocator,
    k: Constants = .{},
    prior: []const f64,
    most_drafts: u32,
    shared_cap: u32 = 0, // Model.shared_mtp_cap: most a shared round chains a stream; a lone one chains most_drafts (0: off)
    family_costs: *const Table,
    shared_costs: *const Table,
    lone_verify_costs: bool = false, // a lone round reads family_costs, as shared_costs hold a group's
    mtp_step_ms: f64,
    draft_step_ms: f64 = 0, // a shared round's draft past a stream's first (budgets price it)
    plain_guard: bool,
    copy_guard: bool = false, // copy_rule.zig only; existing head pricing never reads it
    node_probabilities: bool,
    granted_depth: bool = false, // node_probabilities: a stream drafts its last grant plus draft_slack, lone ones too
    confidence_floor: ?f64 = null,
    plain_streams: u32 = 0, // a shared round with this many streams or more drafts none (0: off; a family's switch)
    batch_rows: u32,
    batched_heads: bool = false, // one batch drafts every stream of a shared round (steps: the deepest stream's)
    row_cost: @import("row_cost.zig").RowCost = .{}, // what a row costs past shared_costs here, under k.learn_rows
    round_ms: Table = .{}, // a round's wall time by drafts (ctx_bucket 0): what sampled streams price by
    round_ms_ctx: ctx.ExtraTables = .{},
    overhead: std.ArrayList(Overhead) = .empty, // a shared round's ms past its forward, by streams and ctx_bucket
    greedy_ms: Table = .{}, // round_ms from greedy rounds alone (ctx_bucket 0): what greedy streams price by
    greedy_ms_ctx: ctx.ExtraTables = .{},
    shared_rounds: u64 = 0,
    greedy_overhead: std.ArrayList(Overhead) = .empty, // overhead from rounds without a sampled stream
    shared_price: @import("shared_price.zig").Prices = .{},
    hold_order: []usize = &.{}, // reused hold ordering, at most batch_rows entries

    pub fn deinit(r: *Rule) void {
        r.shared_price.deinit(r.gpa);
        r.gpa.free(r.hold_order);
        r.row_cost.deinit(r.gpa);
        r.round_ms.deinit(r.gpa);
        r.round_ms_ctx.deinit(r.gpa);
        r.overhead.deinit(r.gpa);
        r.greedy_ms.deinit(r.gpa);
        r.greedy_ms_ctx.deinit(r.gpa);
        r.greedy_overhead.deinit(r.gpa);
    }

    pub fn rates(r: *Rule, who: Who) ![]f64 {
        if (who.state.* == null) {
            const n = @min(r.prior.len, @max(1, r.most_drafts));
            const p = try r.gpa.dupe(f64, r.prior[0..n]);
            errdefer r.gpa.free(p);
            const seen = try r.gpa.alloc(u64, n);
            errdefer r.gpa.free(seen);
            @memset(seen, 0);
            const watch = r.granted_depth and r.plain_guard and r.k.keep_probes and who.sampled;
            const observed: []u64 = if (watch) try r.gpa.dupe(u64, seen) else &.{};
            errdefer r.gpa.free(observed);
            const predictors: []Predictor = if (r.k.adaptive_depth) try r.gpa.alloc(Predictor, n) else &.{};
            for (predictors, 0..) |*predictor, i| predictor.* = .init(p[i]);
            who.state.* = .{ .p = p, .seen = seen, .observed = observed, .predictors = predictors };
        }
        return who.state.*.?.p;
    }

    /// Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves toward whether it was kept.
    pub fn observeDepth(r: *Rule, who: Who, proposed: i64, accepted: i64) !void {
        const p = try r.rates(who);
        const st = &who.state.*.?;
        st.depth_rounds += 1;
        const n = @min(@max(proposed, 0), @as(i64, @intCast(p.len)));
        var expected: f64 = 0;
        var chain: f64 = 1;
        for (p[0..@intCast(n)]) |x| {
            chain *= x;
            expected += chain;
        }
        st.reprobe.observed(expected, accepted, @max(1, r.k.reprobe_after / 2));
        for (0..@intCast(n)) |at| {
            if (accepted < at) break;
            @import("bonus_sample.zig").note(st, at, accepted > at, r.k.depth_rate);
        }
    }

    /// Round times by depth and context bucket: the stream's own under `plain_guard` or for a lone round, else shared.
    fn costs(r: *Rule, who: ?Who) !*Table {
        const w = who orelse return &r.round_ms;
        if (!r.plain_guard and !w.lone) return if (w.sampled) r.round_ms_ctx.at(&r.round_ms, w.ctx_bucket) else r.greedy_ms_ctx.at(&r.greedy_ms, w.ctx_bucket);
        return r.ownCosts(w);
    }

    /// The stream's own round times by depth and context bucket (plain_guard's, and a copy's: lanes/copy_price.zig).
    pub fn ownCosts(r: *Rule, w: Who) !*Table {
        _ = try r.rates(w);
        return w.state.*.?.selectMs(w.ctx_bucket);
    }

    /// A stream's first round carries the prefill-to-decode switch: its time stays out of the costs.
    pub fn observeCost(r: *Rule, drafts: i64, ms: f64, initializing: bool, who: ?Who) !void {
        if (drafts < 0 or (drafts == 0 and !r.plain_guard) or initializing) return;
        const table = try r.costs(who);
        try r.blend(table, drafts, ms);
        if (!r.plain_guard) if (who) |w| if (!w.sampled) {
            try r.blend(r.round_ms_ctx.at(&r.round_ms, w.ctx_bucket), drafts, ms);
        };
    }

    fn blend(r: *Rule, table: *Table, drafts: i64, ms: f64) !void {
        const before = table.get(drafts);
        try table.put(r.gpa, drafts, if (before) |b| b + r.k.cost_rate * (ms - b) else ms);
    }

    pub fn draftHeadMs(r: *const Rule, drafts: i64) f64 {
        const steps: f64 = if (r.k.fixed_draft_block) @floatFromInt(if (drafts > 0) r.most_drafts else 0) else @floatFromInt(drafts);
        return r.mtp_step_ms * steps;
    }

    /// Measured round time when there is one, else the load-time forward cost plus head steps.
    pub fn roundCost(r: *Rule, drafts: i64, who: ?Who) !?f64 {
        const table = try r.costs(who);
        if (table.get(drafts)) |v| return v;
        if (who) |w| if (w.ctx_bucket > 0) {
            const fallback = if (r.plain_guard) blk: {
                const st = &w.state.*.?;
                break :blk st.ms_ctx.nearestGet(st.ms, st.ms_bucket, w.ctx_bucket, drafts);
            } else if (w.sampled) r.round_ms_ctx.nearestGet(r.round_ms, w.ctx_bucket, drafts) else r.greedy_ms_ctx.nearestGet(r.greedy_ms, w.ctx_bucket, drafts);
            return ctx.estimateCtx(table.*, fallback, r.family_costs, drafts, r);
        };
        const first = if (who) |w| w.first_costs else null;
        const opening = if (drafts > 0 and first != null) first.?.get(drafts + 1) else null;
        const forward = opening orelse r.family_costs.get(drafts + 1) orelse return null;
        var modeled = forward + r.draftHeadMs(drafts);
        if (r.plain_guard) {
            // untimed: its model plus the least time a row of a timed round took beyond its model
            var least: ?f64 = null;
            for (table.slots, 0..) |slot, d| {
                const ms = slot orelse continue;
                const fc = r.family_costs.get(@intCast(d + 1)) orelse continue;
                const beyond = (ms - fc - r.draftHeadMs(@intCast(d))) / @as(f64, @floatFromInt(d + 1));
                least = if (least) |l| (if (beyond < l) beyond else l) else beyond;
            }
            const floor = least orelse 0.0;
            modeled += @as(f64, @floatFromInt(drafts + 1)) * (if (floor > 0.0) floor else 0.0);
        }
        return modeled;
    }

    /// The most expected tokens a ms, probing one depth farther every `depth_probe_every` rounds.
    pub fn depth(r: *Rule, who: Who) !i64 {
        const most = @min(@as(i64, r.most_drafts), who.draft_room - 1);
        if (most <= 0 or r.k.lane_depth > 0) return @max(0, @min(most, r.k.lane_depth));
        if (r.confidence_floor != null and !who.sampled and !r.k.floor_rates) return most;
        const p = try r.rates(who);
        if (r.family_costs.empty()) {
            const want: i64 = if (p[0] < 0.8) 1 else if (p[0] < 0.9) 2 else if (r.shared_cap != 0) r.most_drafts else 3;
            return @max(1, @min(most, want));
        }
        const st = try r.state(who);
        if (r.k.lone_chances) return @import("block_gain.zig").ask(r, st, most);
        var best = (try r.bestRows(who, p, most, st.last)).rows;
        st.rounds += 1;
        if (best == 0) {
            st.last, st.probe = .{ null, null }; // plain holds no depth: the next drafted depth is chosen fresh
            return @intFromBool(r.probePlain(st));
        }
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        st.last, st.probe = .{ best, null };
        if (best < most and st.rounds % r.k.depth_probe_every == 0) {
            best += 1;
            st.probe = best;
        }
        return best;
    }

    /// The stream's estimate state, allocated from its prior on first use.
    fn state(r: *Rule, who: Who) !*State {
        _ = try r.rates(who);
        return &who.state.*.?;
    }

    /// The rows with the most expected tokens a ms (0: plain); `hold` stays unless another beats it by depth_margin.
    fn bestRows(r: *Rule, who: Who, chances: []const f64, most: i64, hold: ?i64) !struct { rows: i64, drafted: i64 } {
        var best: i64 = 1;
        var best_rate: f64 = -1.0;
        if (r.plain_guard) {
            if (try r.roundCost(0, who)) |plain| {
                if (plain != 0.0) { // a draft must beat plain by plain_margin: estimates near the line are noise
                    best = 0;
                    best_rate = r.k.plain_margin / plain;
                }
            }
        }
        var drafted: i64 = 1;
        var drafted_rate: f64 = -1.0;
        var held_rate: f64 = -1.0;
        var expected: f64 = 1.0;
        var run: f64 = 1.0;
        var d: i64 = 1;
        while (d <= most) : (d += 1) {
            const cost = (try r.roundCost(d, who)) orelse break;
            const at: usize = @intCast(d - 1);
            run *= if (at < chances.len) chances[at] else chances[chances.len - 1];
            expected += run;
            const rate = expected / cost;
            if (hold != null and d == hold.?) held_rate = rate;
            if (rate > best_rate) {
                best = d;
                best_rate = rate;
            }
            if (rate > drafted_rate) {
                drafted = d;
                drafted_rate = rate;
            }
        }
        // a noisy round must not flip a held depth: another wins it only by depth_margin
        if (hold) |h| {
            if (best != 0 and h >= 1 and h <= most and h != best and held_rate >= 0.0 and best_rate < held_rate * r.k.depth_margin) best = h;
        }
        return .{ .rows = best, .drafted = drafted };
    }

    /// One draft after `wait` plain rounds in a row; each probe doubles the wait until drafting wins again.
    pub fn probePlain(r: *const Rule, st: *State) bool {
        st.plain = (st.plain orelse 0) + 1;
        const wait = st.wait orelse r.k.depth_probe_every;
        if (st.plain.? < wait) return false;
        st.plain = 0;
        st.wait = @min(2 * wait, r.k.plain_wait_most);
        return true;
    }

    /// Drafts past a grant: none when it stopped short of the held drafts (the width did not bind), else grant_slack.
    fn slack(r: *const Rule, who: Who) i64 {
        return if (who.grant_short) r.k.short_slack else r.k.grant_slack;
    }

    /// The last grant plus its slack (the deepest chain before any); after a grant of none, a probe of draft_slack.
    fn grantDepth(r: *Rule, who: Who) !i64 {
        const most = @min(@as(i64, r.most_drafts), @max(1, who.draft_room - 1));
        const granted = who.granted orelse return most;
        _ = try r.rates(who);
        const st = &who.state.*.?;
        @import("kept_probes.zig").limitWait(r, who);
        if (granted == 0 and r.plain_guard and !st.landed and !r.probePlain(st)) return 0;
        return @import("kept_probes.zig").ask(r, who, most, r.slack(who));
    }

    /// Python `_head_depth`: the next round's head drafts for a stream (0 when forced, 1 or none with a copy ahead).
    pub fn headDepth(r: *Rule, who: *const Who, budget: ?i64, probe: Probe) !i64 {
        // one token left: a verify of the pending row alone gives it
        const d: i64 = if (who.finished or who.draft_room <= 1) 0 else if (r.k.lane_depth > 0) @min(r.k.lane_depth, who.draft_room - 1) else if (budget) |b| b else if (r.granted_depth)
            try r.grantDepth(who.*)
        else if (r.node_probabilities and !(r.k.floor_rates or (who.sampled and r.confidence_floor != null)))
            @min(@as(i64, r.most_drafts), @max(1, who.draft_room - 1))
        else
            try r.depth(who.*);
        if (who.forced) return 0;
        if (d != 0 and probe.copy(probe.ptr, who)) return @intFromBool(!r.k.copy_first);
        return d;
    }

    /// A shared hold pads every block to its deepest: depths cut so the drafting streams' blocks fit `rows` (one pass).
    pub fn capPass(out: []i64, rows: u32) void {
        var n: i64 = 0;
        for (out) |d| n += @intFromBool(d > 0);
        if (n == 0) return;
        const most = @max(1, @divFloor(@as(i64, rows), n));
        for (out) |*d| d.* = @min(d.*, most);
    }

    /// Granted holds kept, most expected drafts a row first, while they raise the next round's expected tokens a ms.
    pub fn payHolds(r: *Rule, whos: []const Who, sampled: bool, out: []i64) !void {
        return r.payHoldsForAt(whos, sampled, out, whos.len, ctx.ofWhos(whos));
    }

    pub fn payHoldsFor(r: *Rule, whos: []const Who, sampled: bool, out: []i64, total_streams: usize) !void {
        return r.payHoldsForAt(whos, sampled, out, total_streams, ctx.ofWhos(whos));
    }

    pub fn payHoldsForAt(r: *Rule, whos: []const Who, sampled: bool, out: []i64, total_streams: usize, bucket: u8) !void {
        return hold_price.payHolds(r, whos, sampled, out, total_streams, bucket);
    }

    /// Head drafts for the streams of a shared round, sized by allocation over their chain chances.
    pub fn budgets(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64) !void {
        return r.budgetsForAt(whos, probe, sampled, out, whos.len, ctx.ofWhos(whos));
    }

    /// Non-head streams still contribute their plain rows to a shared round's width and exact-count price.
    pub fn budgetsFor(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64, total_streams: usize) !void {
        return r.budgetsForAt(whos, probe, sampled, out, total_streams, ctx.ofWhos(whos));
    }

    pub fn budgetsForAt(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64, total_streams: usize, bucket: u8) !void {
        const paired = r.sharedPriceAt(total_streams, bucket, sampled);
        const streams = if (paired != null) total_streams else whos.len;
        // drafts lose here: none asked, no head pass
        if (r.plain_streams > 0 and whos.len >= r.plain_streams) return @memset(out, 0);
        const top: i64 = if (r.shared_cap != 0) @min(r.most_drafts, r.shared_cap) else r.most_drafts;
        if (r.confidence_floor != null) {
            for (whos, out) |*w, *o| o.* = @min(try r.headDepth(w, null, probe), top);
            return;
        }
        if (r.node_probabilities) {
            for (whos, out) |*w, *o| {
                const inner = @min(try r.headDepth(w, null, probe), top);
                o.* = if (r.granted_depth) inner else try r.headDepth(w, @min(inner, @as(i64, w.granted orelse r.most_drafts) + r.k.draft_slack), probe);
            }
            if (r.granted_depth) capPass(out, r.batch_rows);
            if (r.granted_depth and r.k.hold_costs.len > 0) try r.payHoldsForAt(whos, sampled, out, total_streams, bucket);
            return;
        }
        const most = try r.gpa.alloc(i64, whos.len);
        defer r.gpa.free(most);
        const probs = try r.gpa.alloc([]f64, streams);
        @memset(probs, &.{});
        defer r.gpa.free(probs);
        var made: usize = 0;
        defer for (probs[0..made]) |p| r.gpa.free(p);
        for (whos, most, probs[0..whos.len]) |w, *m, *p| {
            m.* = @min(top, @max(1, w.draft_room - 1));
            p.* = try alloc.chainProbabilities(r.gpa, try r.rates(w), @intCast(m.*));
            made += 1;
        }
        const ones = try r.gpa.alloc(u32, streams);
        defer r.gpa.free(ones);
        @memset(ones, 1);
        const head: alloc.HeadCost = .{ .step_ms = r.sharedStepMs(), .batched = r.batched_heads, .row_ms = r.row_cost.extraMsAt(whos.len, bucket, sampled), .least_rows = r.row_cost.leastRowsAt(whos.len, bucket, sampled) };
        const all_counts = if (paired) |p|
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, if (r.k.fixed_draft_block) p.plain else p.fixed, r.row_cost.capRowsAt(streams, bucket, sampled, @max(streams, r.batch_rows)), .{ .plain_ms = p.plain, .block_ms = if (r.k.fixed_draft_block) p.fixed + p.head - p.plain else 0, .step_ms = if (r.k.fixed_draft_block) 0 else r.sharedStepMs(), .extra_step_ms = if (r.k.fixed_draft_block) 0 else r.draft_step_ms, .batched = r.batched_heads and pricedBatched(), .row_ms = p.row, .least_rows = r.row_cost.leastRowsAt(streams, bucket, sampled) })
        else if (r.draft_step_ms != 0)
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, r.overheadMsAt(whos.len, bucket, sampled), r.row_cost.capRowsAt(whos.len, bucket, sampled, @max(whos.len, r.batch_rows)), .{ .step_ms = r.draft_step_ms, .batched = r.batched_heads and pricedBatched(), .free_first = true, .row_ms = r.row_cost.extraMsAt(whos.len, bucket, sampled), .least_rows = head.least_rows })
        else
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, r.fixedMsAt(whos.len, bucket, sampled), r.row_cost.capRowsAt(whos.len, bucket, sampled, @max(whos.len, r.batch_rows)), head);
        defer r.gpa.free(all_counts);
        const counts = all_counts[0..whos.len];
        if (streams == whos.len) r.probeShared(whos, most, counts);
        if (r.plain_guard) {
            // no draft where none pays; a probe after a growing run of plain rounds
            for (whos, counts) |w, *c| {
                const st = &w.state.*.?;
                st.rounds += 1;
                if (c.* != 0) {
                    st.plain = 0;
                    st.wait = r.k.depth_probe_every;
                } else c.* = @intFromBool(r.probePlain(st));
            }
            for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @as(i64, c)), probe);
            return;
        }
        for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @max(1, @as(i64, c))), probe);
    }

    // One extra offered row, rotating streams; the normal window allocator still prices and trims it.
    fn probeShared(r: *Rule, whos: []const Who, most: []const i64, counts: []u32) void {
        r.shared_rounds +%= 1;
        const every = r.k.depth_probe_every;
        if (whos.len == 0 or every == 0 or r.shared_rounds % every != 0) return;
        var rows: u64 = whos.len;
        for (counts) |c| rows += c;
        if (rows >= @max(whos.len, r.batch_rows)) return;
        const first: usize = @intCast((r.shared_rounds / every -% 1) % whos.len);
        for (0..whos.len) |offset| {
            const i = (first + offset) % whos.len;
            if (whos[i].finished or whos[i].forced or counts[i] == 0 or counts[i] >= most[i]) continue;
            counts[i] += 1;
            return;
        }
    }

    /// A plain measurement changes only the zero-draft option, never the existing drafted curve.
    pub fn sharedPrice(r: *const Rule, streams: usize, sampled: bool) ?@import("shared_price.zig").Price {
        return r.sharedPriceAt(streams, 0, sampled);
    }

    pub fn sharedPriceAt(r: *const Rule, streams: usize, bucket: u8, sampled: bool) ?@import("shared_price.zig").Price {
        if (streams < 2 or !r.plain_guard or r.confidence_floor != null) return null;
        const head = if (r.nearestAt(streams, bucket, sampled)) |o| o.head else 0;
        const row = r.row_cost.extraMsAt(streams, bucket, sampled);
        var price = (if (r.k.fixed_draft_block)
            r.shared_price.blockPriceFor(streams, bucket, sampled, r.fixedMsAt(streams, bucket, sampled), head, row)
        else
            r.shared_price.priceFor(streams, bucket, sampled, row)) orelse return null;
        if (r.k.learn_rows) {
            price.fixed = price.plain;
            price.row = row;
        }
        if (!r.k.fixed_draft_block) price.head = head;
        return price;
    }

    /// Held drafts have already run; every verify option retains the round's same head fixed cost.
    pub fn verifyPrice(r: *const Rule, streams: usize, sampled: bool) ?@import("shared_price.zig").Price {
        return r.verifyPriceAt(streams, 0, sampled);
    }

    pub fn verifyPriceAt(r: *const Rule, streams: usize, bucket: u8, sampled: bool) ?@import("shared_price.zig").Price {
        var price = r.sharedPriceAt(streams, bucket, sampled) orelse return null;
        const head = price.head;
        price.plain += head;
        price.fixed += head;
        return price;
    }

    /// Only completed timed shared rounds advance this count/context/mode's calibration clock.
    pub fn observeShared(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64, plain: bool, calibration: bool) !void {
        return r.observeSharedAt(streams, 0, rows, ms, sampled, head_ms, plain, calibration);
    }

    pub fn observeSharedAt(r: *Rule, streams: u32, bucket: u8, rows: u64, ms: f64, sampled: bool, head_ms: f64, plain: bool, calibration: bool) !void {
        try r.observeSharedPriceAt(streams, bucket, rows, ms, sampled, head_ms, plain, calibration);
        try r.observeOverheadAt(streams, bucket, rows, ms, sampled, head_ms);
    }

    /// The independent residual uses the same batching policy as next-draft allocation.
    pub fn observeSharedPrice(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64, plain: bool, calibration: bool) !void {
        return r.observeSharedPriceAt(streams, 0, rows, ms, sampled, head_ms, plain, calibration);
    }

    pub fn observeSharedPriceAt(r: *Rule, streams: u32, bucket: u8, rows: u64, ms: f64, sampled: bool, head_ms: f64, plain: bool, calibration: bool) !void {
        if (streams > 1 and r.plain_guard and r.confidence_floor == null) {
            const table = r.shared_costs.get(@intCast(rows));
            if (table) |forward| try r.shared_price.observeTableFor(r.gpa, streams, bucket, sampled, ms - head_ms, forward);
            const residual = if (table) |forward| ms - forward - head_ms else std.math.nan(f64);
            try r.shared_price.observeHeadFor(r.gpa, streams, bucket, rows, residual, head_ms, sampled, plain, calibration);
        }
    }

    /// A shared round's ms beyond its forward at this many streams and context bucket (nearest measured on ties).
    pub fn overheadMs(r: *const Rule, streams: usize, sampled: bool) f64 {
        return r.overheadMsAt(streams, 0, sampled);
    }

    pub fn overheadMsAt(r: *const Rule, streams: usize, bucket: u8, sampled: bool) f64 {
        const o = r.nearestAt(streams, bucket, sampled) orelse return 8.0;
        return o.ms + o.head;
    }

    /// overheadMs without the head steps the measured rounds drafted.
    pub fn fixedMs(r: *const Rule, streams: usize, sampled: bool) f64 {
        return r.fixedMsAt(streams, 0, sampled);
    }

    pub fn fixedMsAt(r: *const Rule, streams: usize, bucket: u8, sampled: bool) f64 {
        const o = r.nearestAt(streams, bucket, sampled) orelse return 8.0;
        return o.ms;
    }

    fn nearestAt(r: *const Rule, streams: usize, bucket: u8, sampled: bool) ?Overhead {
        return ctx.nearestOverhead(Overhead, if (sampled) r.overhead.items else r.greedy_overhead.items, streams, bucket);
    }

    /// Shared pricing can retain a family policy while lone rounds use a measured head step.
    pub fn sharedStepMs(r: *const Rule) f64 {
        return r.k.shared_step_ms orelse r.mtp_step_ms;
    }

    /// The modeled time of a shared round's head steps for the depths it drafted.
    pub fn headMs(r: *const Rule, depths: []const i64) f64 {
        return r.headCost(depths, r.batched_heads);
    }

    pub fn pricedHeadMs(r: *const Rule, depths: []const i64) f64 {
        return r.headCost(depths, r.batched_heads and pricedBatched());
    }

    /// The depths a round's head cost is read from: a timed fixed block's resolved holds, else the budgets as before.
    pub fn heldDepths(r: *const Rule, asked: []const i64, held: []const i64) []const i64 {
        return if (r.k.fixed_draft_block and r.k.hold_costs.len > 0) held else asked;
    }

    fn headCost(r: *const Rule, depths: []const i64, batched: bool) f64 {
        if (r.k.fixed_draft_block and r.k.hold_costs.len > 0) { // a whole block a holding stream, as timed
            var holds: usize = 0;
            for (depths) |d| holds += @intFromBool(d > 0);
            return if (holds == 0) 0 else hold_price.holdMs(r.k.hold_costs, holds, r.most_drafts);
        }
        var steps: i64 = 0;
        for (depths) |d| steps = if (batched) @max(steps, d) else steps + d;
        return r.sharedStepMs() * @as(f64, @floatFromInt(steps));
    }

    /// `sampled`: the round drew keyed samples, so it counts for sampled streams' overhead alone; `head_ms` its drafts.
    pub fn observeOverhead(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64) !void {
        return r.observeOverheadAt(streams, 0, rows, ms, sampled, head_ms);
    }

    pub fn observeOverheadAt(r: *Rule, streams: u32, bucket: u8, rows: u64, ms: f64, sampled: bool, head_ms: f64) !void {
        const prices = if (streams == 1 and r.lone_verify_costs) r.family_costs else r.shared_costs;
        const forward = prices.get(@intCast(rows)) orelse return;
        if (r.k.learn_rows) try r.row_cost.observeAt(r.gpa, streams, bucket, rows, ms - forward - head_ms, sampled);
        // rows the table underprices are no fixed cost: called fixed, they would make the next draft look cheaper
        const row_ms = r.row_cost.extraMsAt(streams, bucket, sampled);
        // no fit yet: a wide round's excess may be its rows, and adding it to the overhead draws the next round wider
        if (r.k.learn_rows and streams > 1 and row_ms == 0 and rows > streams) return;
        const paid = alloc.rowTerm(prices, true, .{ .row_ms = row_ms }, rows, streams);
        const extra = if (ms - forward - paid > 0.0) ms - forward - paid else 0.0;
        const fixed = if (extra - head_ms > 0.0) extra - head_ms else 0.0;
        try ctx.addOverhead(Overhead, r.gpa, &r.overhead, streams, bucket, fixed, extra - fixed);
        if (!sampled) try ctx.addOverhead(Overhead, r.gpa, &r.greedy_overhead, streams, bucket, fixed, extra - fixed);
    }
};

test {
    _ = @import("depth_test.zig");
    _ = @import("ctx_depth_test.zig");
    _ = @import("shared_price_test.zig");
    _ = @import("shared_verify_price_test.zig");
    _ = @import("shared_warm_price_test.zig");
    _ = @import("shared_calibration_test.zig");
    _ = @import("shared_warmup_test.zig");
    _ = @import("shared_head_price_test.zig");
    _ = @import("shared_price_learning_test.zig");
    _ = @import("shared_price_8_test.zig");
    _ = @import("shared_price_modes_test.zig");
    _ = @import("shared_hold_pass_test.zig");
    _ = @import("shared_reprobe.zig");
    _ = @import("shared_step_test.zig");
}
