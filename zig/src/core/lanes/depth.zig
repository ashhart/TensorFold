//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth and FamilyRounds._head_depth).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");
pub const pricedBatched = alloc.pricedBatched;
pub const Constants = @import("depth_constants.zig").Constants;
pub const HoldCost = @import("hold_price.zig").HoldCost;
const holdMs = @import("hold_price.zig").holdMs;

/// V16.2 opt-in mid-concurrency (`17 <= live <= 48`, C32 band) speculative draft depth override (`TF_THOR_V162_C32_DEPTH`).
/// Default unset/`0` = OFF (100% invariance). Strictly untouched for `live <= 16` (C1/C8/C16) and `live >= 49` (C64).
pub const v162_c32_depth_env = "TF_THOR_V162_C32_DEPTH";
pub const v162_c32_band_min: usize = 17;
pub const v162_c32_band_max: usize = 48;
/// V16.4-L3d opt-in multi-lane (`live >= 2`) speculative draft depth ceiling (`TF_THOR_V164_MULTI_MAX_DEPTH`).
/// Default unset/`0` = OFF (100% V16.3 invariant). Strictly NEVER caps solo `live == 1` (preserves C1 `code_edit`).
pub const v164_multi_max_depth_env = "TF_THOR_V164_MULTI_MAX_DEPTH";
/// V18 opt-in drain-tail `M >= 128` tcgen05 floor (`TF_THOR_V18_DRAIN_MIN_M128`, default `0` = OFF).
/// Prevents draining batches (`live in [min_b, 25]`, where `live * (4 + 1) < 128`) from falling off Thor's
/// `M >= 128` tcgen05 tensor-core cliff onto `+10 ms/rd` slower QMMF/RHT4 kernels, raising depth to
/// `ceil(128 / live) - 1` (clamped `<= 7`, so `B=22..25 -> d=5`, `19..21 -> d=6`, `16..18 -> d=7`).
/// Value `1`/`true`/`on` uses default `min_b = 16`; an integer in `[16..25]` sets custom `min_b`.
/// Strictly NEVER affects `live == 1` (solo C1), `live >= 26` (steady C32/C64), or `live < min_b`.
pub const v18_drain_min_m128_env = "TF_THOR_V18_DRAIN_MIN_M128";
pub const v18_drain_m128_default_min_b: usize = 16;
pub const v18_drain_m128_max_b: usize = 25;
pub const v18_drain_m128_max_depth: u32 = 7;

pub fn parseV18DrainMinM128MinB(raw: ?[]const u8) ?usize {
    const s = raw orelse return null;
    const t = std.mem.trim(u8, s, " \t\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
        return null;
    }
    if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on")) {
        return v18_drain_m128_default_min_b;
    }
    const v = std.fmt.parseInt(usize, t, 10) catch return null;
    if (v < v18_drain_m128_default_min_b or v > v18_drain_m128_max_b) return null;
    return v;
}

pub fn v18DrainMinM128DepthFor(raw: ?[]const u8, live: usize) ?u32 {
    const min_b = parseV18DrainMinM128MinB(raw) orelse return null;
    if (live < min_b or live > v18_drain_m128_max_b) return null;
    const rows_needed: usize = (128 + live - 1) / live;
    const d: u32 = @intCast(rows_needed -| 1);
    return @min(v18_drain_m128_max_depth, @max(@as(u32, 4), d));
}
/// Shared override acceptance bounds consumed by `config.zig:sharedCapWith` and `windows.zig:depthCapForWith`:
/// `live >= 2` strictly protects solo `live == 1`, while `c32DepthOverrideFor` enforces `[17..48]` for V16.2.
pub const v162_c32_min_live: usize = 2;
pub const v162_c32_max_live: usize = std.math.maxInt(usize);

pub fn parseC32DepthOverride(raw: ?[]const u8) ?u32 {
    const s = raw orelse return null;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
        return null;
    }
    const v = std.fmt.parseInt(u32, t, 10) catch return null;
    return if (v > 0) v else null;
}

pub fn parseMultiMaxDepth(raw: ?[]const u8) ?u32 {
    return parseC32DepthOverride(raw);
}

pub fn c32DepthOverrideFor(raw: ?[]const u8, live: usize) ?u32 {
    if (live < v162_c32_band_min or live > v162_c32_band_max) return null;
    return parseC32DepthOverride(raw);
}

pub fn multiMaxDepthFor(raw: ?[]const u8, live: usize) ?u32 {
    if (live < 2) return null;
    return parseMultiMaxDepth(raw);
}

pub fn multiMaxDepth(live: usize) ?u32 {
    if (live < 2) return null;
    const raw = std.c.getenv(v164_multi_max_depth_env) orelse return null;
    return parseMultiMaxDepth(std.mem.span(raw));
}

/// Resolve the combined V16.2 C32 override + V16.4-L3d multi-lane ceiling (`live >= 2`; always `null` for solo `live == 1`).
/// Only returns `multi_max` when the baseline depth for `live` would exceed `multi_max` (never raises a lower depth).
pub fn resolvedDepthOverrideFor(
    c32_raw: ?[]const u8,
    multi_max_raw: ?[]const u8,
    adaptive_raw: ?[]const u8,
    c64_depth_raw: ?[]const u8,
    live: usize,
) ?u32 {
    if (live < 2) return null;
    const c32_ov = c32DepthOverrideFor(c32_raw, live);
    const max_cap = multiMaxDepthFor(multi_max_raw, live) orelse return c32_ov;
    if (c32_ov) |ov| return @min(ov, max_cap);
    const policy = @import("windows.zig").AdaptiveDepthPolicy.parse(adaptive_raw);
    if (policy.enabled) {
        const c64_d: u32 = if (policy.d64 > 0) policy.d64 else (parseC32DepthOverride(c64_depth_raw) orelse 3);
        const est: u32 = if (live <= 8)
            policy.d8
        else if (live <= 16)
            policy.d16
        else if (live <= 32)
            (if (policy.d32 > 0) policy.d32 else @max(@as(u32, 3), @min(@as(u32, 4), c64_d + 1)))
        else
            c64_d;
        return if (est > max_cap) max_cap else null;
    }
    const ladder_est: u32 = if (live <= 2) 15 else if (live <= 4) 7 else if (live <= 8) 5 else if (live <= 32) 4 else 3;
    return if (ladder_est > max_cap) max_cap else null;
}

pub fn c32DepthOverride(live: usize) ?u32 {
    if (live < 2) return null;
    const m128_raw = if (std.c.getenv(v18_drain_min_m128_env)) |v| std.mem.span(v) else null;
    if (v18DrainMinM128DepthFor(m128_raw, live)) |d128| return d128;
    const c32_raw = if (std.c.getenv(v162_c32_depth_env)) |v| std.mem.span(v) else null;
    const multi_raw = if (std.c.getenv(v164_multi_max_depth_env)) |v| std.mem.span(v) else null;
    if (multi_raw == null) return c32DepthOverrideFor(c32_raw, live);
    const adaptive_raw = if (std.c.getenv("TF_THOR_V15_ADAPTIVE_DEPTH")) |v| std.mem.span(v) else null;
    const c64_raw = if (std.c.getenv("TF_THOR_V14_DSPARK_C64_DEPTH")) |v| std.mem.span(v) else null;
    return resolvedDepthOverrideFor(c32_raw, multi_raw, adaptive_raw, c64_raw, live);
}

/// A stream's acceptance by depth and probe counters (Python `_depth_state[stream]`).
pub const State = struct {
    p: []f64,
    rounds: u64 = 0,
    last: ?i64 = null, // the depth this rule last chose: another must beat it by depth_margin
    probe: ?i64 = null, // a probe's depth for the next round (a lone window keeps it)
    plain: ?u64 = null,
    wait: ?u64 = null,
    ms: ?Table = null, // plain_guard: the stream's own round times
    copy_ms: ?Table = null, // opt-in copy prices, independent of the head depth rule
    copy_plain: ?u64 = null,
    copy_wait: ?u64 = null,
    copy_band: ?usize = null,
    copy_rounds: u64 = 0,

    pub fn deinit(st: *State, gpa: Allocator) void {
        gpa.free(st.p);
        if (st.ms) |*t| t.deinit(gpa);
        if (st.copy_ms) |*t| t.deinit(gpa);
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
};

/// Whether a copied continuation is ahead of a stream (the round loop proposes; Python `_copy_proposal`).
pub const Probe = struct {
    ptr: *anyopaque,
    copy: *const fn (ptr: *anyopaque, who: *const Who) bool,
};

/// A shared round's time past its forward: `ms` without its head steps, `head` the steps' modeled time.
pub const Overhead = struct { streams: u32, ms: f64, head: f64 = 0.0 };

pub const Rule = struct {
    pub const copyRows = @import("copy_rule.zig").rows;
    gpa: Allocator,
    k: Constants = .{},
    prior: []const f64,
    most_drafts: u32,
    shared_cap: u32 = 0, // Model.shared_mtp_cap: most a shared round chains a stream; a lone one chains most_drafts (0: off)
    shared_depth_ladder: [6]u32 = .{ 0, 0, 0, 0, 0, 0 }, // Model.shared_depth_ladder: [C1-2, C3-4, C5-8, C9-16, C17-32, C33+] caps (0: off)
    family_costs: *const Table,
    shared_costs: *const Table,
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
    round_ms: Table = .{}, // a round's wall time by drafts, every stream's: what sampled streams price by
    overhead: std.ArrayList(Overhead) = .empty, // a shared round's ms past its forward, by streams (insertion order)
    greedy_ms: Table = .{}, // round_ms from greedy rounds alone: what greedy streams price by
    shared_rounds: u64 = 0,
    greedy_overhead: std.ArrayList(Overhead) = .empty, // overhead from rounds without a sampled stream

    shared_price: @import("shared_price.zig").Prices = .{},

    hold_order: []usize = &.{}, // reused hold ordering, at most batch_rows entries

    pub fn deinit(r: *Rule) void {
        r.shared_price.deinit(r.gpa);
        r.gpa.free(r.hold_order);
        r.row_cost.deinit(r.gpa);
        r.round_ms.deinit(r.gpa);
        r.overhead.deinit(r.gpa);
        r.greedy_ms.deinit(r.gpa);
        r.greedy_overhead.deinit(r.gpa);
    }

    pub fn rates(r: *Rule, who: Who) ![]f64 {
        if (who.state.* == null) {
            const n = @min(r.prior.len, @max(1, r.most_drafts));
            who.state.* = .{ .p = try r.gpa.dupe(f64, r.prior[0..n]) };
        }
        return who.state.*.?.p;
    }

    /// Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves toward whether it was kept.
    pub fn observeDepth(r: *Rule, who: Who, proposed: i64, accepted: i64) !void {
        const p = try r.rates(who);
        const n = @min(@max(proposed, 0), @as(i64, @intCast(p.len)));
        var j: i64 = 0;
        while (j < n) : (j += 1) {
            if (accepted < j) break;
            const hit: f64 = if (accepted > j) 1.0 else 0.0;
            const at: usize = @intCast(j);
            p[at] += r.k.depth_rate * (hit - p[at]);
        }
    }

    /// Round times by depth: the stream's own under `plain_guard`, else greedy rounds' for a greedy stream.
    fn costs(r: *Rule, who: ?Who) !*Table {
        const w = who orelse return &r.round_ms;
        if (!r.plain_guard) return if (w.sampled) &r.round_ms else &r.greedy_ms;
        _ = try r.rates(w);
        const st = &w.state.*.?;
        if (st.ms == null) st.ms = .{};
        return &st.ms.?;
    }

    /// A stream's first round carries the prefill-to-decode switch: its time stays out of the costs.
    pub fn observeCost(r: *Rule, drafts: i64, ms: f64, initializing: bool, who: ?Who) !void {
        if (drafts < 0 or (drafts == 0 and !r.plain_guard) or initializing) return;
        const table = try r.costs(who);
        try r.blend(table, drafts, ms);
        if (table == &r.greedy_ms) try r.blend(&r.round_ms, drafts, ms); // a greedy round counts for every stream too
    }

    fn blend(r: *Rule, table: *Table, drafts: i64, ms: f64) !void {
        const before = table.get(drafts);
        try table.put(r.gpa, drafts, if (before) |b| b + r.k.cost_rate * (ms - b) else ms);
    }

    fn draftHeadMs(r: *const Rule, drafts: i64) f64 {
        const steps: f64 = if (r.k.fixed_draft_block) @floatFromInt(if (drafts > 0) r.most_drafts else 0) else @floatFromInt(drafts);
        return r.mtp_step_ms * steps;
    }

    /// Measured round time when there is one, else the load-time forward cost plus head steps.
    pub fn roundCost(r: *Rule, drafts: i64, who: ?Who) !?f64 {
        const table = try r.costs(who);
        if (table.get(drafts)) |v| return v;
        const forward = r.family_costs.get(drafts + 1) orelse return null;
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
        const most = @min(@as(i64, r.most_drafts), @max(1, who.draft_room - 1));
        if (most <= 0) return 0;
        if (r.confidence_floor != null and !who.sampled and !r.k.floor_rates) return most;
        const p = try r.rates(who);
        if (r.family_costs.empty()) {
            const want: i64 = if (p[0] < 0.8) 1 else if (p[0] < 0.9) 2 else if (r.shared_cap != 0 or r.shared_depth_ladder[0] != 0) r.most_drafts else 3;
            return @max(1, @min(most, want));
        }
        const st = try r.state(who);
        var best = (try r.bestRows(who, p, most, st.last)).rows;
        st.rounds += 1;
        if (best == 0) {
            st.last = null; // plain holds no depth: the next drafted depth is chosen fresh
            st.probe = null;
            return @intFromBool(r.probePlain(st));
        }
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        st.last = best;
        st.probe = null;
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
    fn probePlain(r: *Rule, st: *State) bool {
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
        if (granted == 0) return if (!r.plain_guard or r.probePlain(st)) @min(most, r.k.draft_slack) else 0;
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        return @min(most, @as(i64, granted) + r.slack(who));
    }

    /// Python `_head_depth`: the next round's head drafts for a stream (0 when forced, 1 or none with a copy ahead).
    pub fn headDepth(r: *Rule, who: *const Who, budget: ?i64, probe: Probe) !i64 {
        const d: i64 = if (who.finished) 0 else if (budget) |b| b else if (r.granted_depth)
            try r.grantDepth(who.*)
        else if (r.node_probabilities and !((who.sampled or r.k.floor_rates) and r.confidence_floor != null))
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
        return r.payHoldsFor(whos, sampled, out, whos.len);
    }

    pub fn payHoldsFor(r: *Rule, whos: []const Who, sampled: bool, out: []i64, total_streams: usize) !void {
        if (whos.len > r.batch_rows) return error.BadHoldStreamCount;
        if (r.hold_order.len == 0) r.hold_order = try r.gpa.alloc(usize, r.batch_rows);
        const order = r.hold_order[0..whos.len];
        var m: usize = 0;
        var probes: usize = 0; // a probe after a grant of none keeps its hold: it measures the stream again
        var deepest: i64 = 0;
        for (whos, out, 0..) |w, d, i| {
            if (d <= 0) continue;
            if (w.granted == @as(?u32, 0)) {
                probes += 1;
                deepest = @max(deepest, d);
            } else {
                order[m] = i;
                m += 1;
            }
        }
        if (m == 0) return;
        const Ctx = struct {
            r: *Rule,
            whos: []const Who,
            fn less(c: @This(), x: usize, y: usize) bool {
                const gx = c.r.gainOf(c.whos[x]) catch 0;
                const gy = c.r.gainOf(c.whos[y]) catch 0;
                return gx * rowsOf(c.whos[y]) > gy * rowsOf(c.whos[x]) or (gx * rowsOf(c.whos[y]) == gy * rowsOf(c.whos[x]) and x < y);
            }
        };
        std.mem.sort(usize, order[0..m], Ctx{ .r = r, .whos = whos }, Ctx.less);
        const paired = r.sharedPrice(total_streams, sampled);
        const streams = if (paired != null) total_streams else whos.len;
        const fixed = if (paired) |p| p.fixed else r.fixedMs(streams, sampled);
        var rows: f64 = @floatFromInt(streams);
        var tokens = rows;
        const plain = r.shared_costs.get(@intCast(streams)) orelse return;
        const probe_ms = if (probes > 0) holdMs(r.k.hold_costs, probes, deepest) else 0;
        var best = tokens / (plain + (if (paired) |p| p.plain else fixed) + probe_ms);
        var keep: usize = 0;
        for (order[0..m], 1..) |i, k| {
            rows += rowsOf(whos[i]);
            tokens += try r.gainOf(whos[i]);
            deepest = @max(deepest, out[i]);
            const verify = r.shared_costs.get(@intFromFloat(@ceil(rows))) orelse break;
            const extra = (if (paired) |p| p.row else r.row_cost.extraMs(streams, sampled)) * (rows - @as(f64, @floatFromInt(streams)));
            const now = tokens / (verify + (if (extra < 0) @max(extra, plain - verify) else extra) + fixed + holdMs(r.k.hold_costs, k + probes, deepest));
            if (now > best) {
                best = now;
                keep = k;
            }
        }
        for (order[keep..m]) |i| out[i] = 0;
    }

    /// The drafts a granted stream's next round is expected to keep: its last grant's, or its first draft's rate.
    fn gainOf(r: *Rule, w: Who) !f64 {
        if (w.gain) |g| if (w.granted != null) return g;
        return (try r.rates(w))[0];
    }

    fn rowsOf(w: Who) f64 {
        return @floatFromInt(@max(1, w.granted orelse 1));
    }

    /// Head drafts for the streams of a shared round, sized by allocation over their chain chances.
    pub fn budgets(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64) !void {
        return r.budgetsFor(whos, probe, sampled, out, whos.len);
    }

    /// Non-head streams still contribute their plain rows to a shared round's width and exact-count price.
    pub fn budgetsFor(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64, total_streams: usize) !void {
        const c32_raw = if (std.c.getenv(v162_c32_depth_env)) |v| std.mem.span(v) else null;
        return r.budgetsForWithLimits(whos, probe, sampled, out, total_streams, c32DepthOverrideFor(c32_raw, total_streams), multiMaxDepth(total_streams));
    }

    pub fn budgetsForWith(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64, total_streams: usize, c32_override: ?u32) !void {
        return r.budgetsForWithLimits(whos, probe, sampled, out, total_streams, c32_override, null);
    }

    pub fn budgetsForWithLimits(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64, total_streams: usize, c32_override: ?u32, multi_max: ?u32) !void {
        const paired = r.sharedPrice(total_streams, sampled);
        const streams = if (paired != null) total_streams else whos.len;
        // drafts lose here: none asked, no head pass
        if (r.plain_streams > 0 and whos.len >= r.plain_streams) return @memset(out, 0);
        const in_c32_band = total_streams >= v162_c32_band_min and total_streams <= v162_c32_band_max;
        const c32_band_ov: ?u32 = if (in_c32_band) c32_override else null;
        const eff_cap_raw = @import("config.zig").Config.sharedCapWith(r.shared_cap, r.shared_depth_ladder, total_streams, c32_band_ov);
        const eff_cap: u32 = if (total_streams >= 2) blk: {
            if (multi_max) |cap| if (cap > 0) {
                break :blk if (eff_cap_raw != 0) @min(eff_cap_raw, cap) else cap;
            };
            break :blk eff_cap_raw;
        } else eff_cap_raw;
        const top: i64 = if (eff_cap != 0) @min(r.most_drafts, eff_cap) else r.most_drafts;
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
            if (r.granted_depth and r.k.hold_costs.len > 0) try r.payHoldsFor(whos, sampled, out, total_streams);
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
        const head: alloc.HeadCost = .{ .step_ms = r.sharedStepMs(), .batched = r.batched_heads, .row_ms = r.row_cost.extraMs(whos.len, sampled), .least_rows = r.row_cost.leastRows(whos.len, sampled) };
        const all_counts = if (paired) |p|
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, if (r.k.fixed_draft_block) p.plain else p.fixed, r.row_cost.capRows(streams, sampled, @max(streams, r.batch_rows)), .{ .plain_ms = p.plain, .block_ms = if (r.k.fixed_draft_block) p.fixed + p.head - p.plain else 0, .step_ms = if (r.k.fixed_draft_block) 0 else r.sharedStepMs(), .extra_step_ms = if (r.k.fixed_draft_block) 0 else r.draft_step_ms, .batched = r.batched_heads and pricedBatched(), .row_ms = p.row, .least_rows = r.row_cost.leastRows(streams, sampled) })
        else if (r.draft_step_ms != 0)
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, r.overheadMs(whos.len, sampled), r.row_cost.capRows(whos.len, sampled, @max(whos.len, r.batch_rows)), .{ .step_ms = r.draft_step_ms, .batched = r.batched_heads and pricedBatched(), .free_first = true, .row_ms = r.row_cost.extraMs(whos.len, sampled), .least_rows = head.least_rows })
        else
            try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, r.fixedMs(whos.len, sampled), r.row_cost.capRows(whos.len, sampled, @max(whos.len, r.batch_rows)), head);
        defer r.gpa.free(all_counts);
        const counts = all_counts[0..whos.len];
        if (streams == whos.len) r.probeShared(whos, most, counts);
        if (in_c32_band) {
            if (c32_band_ov) |ov| if (ov > 0 and whos.len > 0) {
                const avail_rows: usize = @max(total_streams, @as(usize, r.batch_rows)) -| total_streams;
                const per_lane: i64 = @intCast(avail_rows / whos.len);
                const target_cap: i64 = @min(top, per_lane);
                for (whos, most, counts) |w, m, *c| {
                    if (w.finished or w.forced or w.draft_room <= 1) continue;
                    const want: i64 = @min(m, target_cap);
                    if (want > c.*) c.* = @intCast(want);
                }
            };
        }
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
        if (streams < 2 or !r.plain_guard or r.confidence_floor != null) return null;
        const head = if (r.nearest(streams, sampled)) |o| o.head else 0;
        const row = r.row_cost.extraMs(streams, sampled);
        var price = (if (r.k.fixed_draft_block)
            r.shared_price.blockPrice(streams, sampled, r.fixedMs(streams, sampled), head, row)
        else
            r.shared_price.price(streams, sampled, row)) orelse return null;
        if (r.k.learn_rows) {
            price.fixed = price.plain;
            price.row = row;
        }
        if (!r.k.fixed_draft_block) price.head = head;
        return price;
    }

    /// Held drafts have already run; every verify option retains the round's same head fixed cost.
    pub fn verifyPrice(r: *const Rule, streams: usize, sampled: bool) ?@import("shared_price.zig").Price {
        var price = r.sharedPrice(streams, sampled) orelse return null;
        const head = price.head;
        price.plain += head;
        price.fixed += head;
        return price;
    }

    /// Only completed timed shared rounds advance this count/mode's calibration clock.
    pub fn observeShared(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64, plain: bool, calibration: bool) !void {
        try r.observeSharedPrice(streams, rows, ms, sampled, head_ms, plain, calibration);
        try r.observeOverhead(streams, rows, ms, sampled, head_ms);
    }

    /// The independent residual uses the same batching policy as next-draft allocation.
    pub fn observeSharedPrice(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64, plain: bool, calibration: bool) !void {
        if (streams > 1 and r.plain_guard and r.confidence_floor == null) {
            const residual = if (r.shared_costs.get(@intCast(rows))) |forward| ms - forward - head_ms else std.math.nan(f64);
            try r.shared_price.observeHead(r.gpa, streams, rows, residual, head_ms, sampled, plain, calibration, r.k.fixed_draft_block);
        }
    }

    /// A shared round's ms beyond its forward at this many streams (the nearest measured count, first seen on ties).
    pub fn overheadMs(r: *const Rule, streams: usize, sampled: bool) f64 {
        const o = r.nearest(streams, sampled) orelse return 8.0;
        return o.ms + o.head;
    }

    /// overheadMs without the head steps the measured rounds drafted.
    pub fn fixedMs(r: *const Rule, streams: usize, sampled: bool) f64 {
        const o = r.nearest(streams, sampled) orelse return 8.0;
        return o.ms;
    }

    fn nearest(r: *const Rule, streams: usize, sampled: bool) ?Overhead {
        const list = if (sampled) r.overhead.items else r.greedy_overhead.items;
        if (list.len == 0) return null;
        var best = list[0];
        for (list[1..]) |o| {
            if (distance(o.streams, streams) < distance(best.streams, streams)) best = o;
        }
        return best;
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

    fn headCost(r: *const Rule, depths: []const i64, batched: bool) f64 {
        var steps: i64 = 0;
        for (depths) |d| steps = if (batched) @max(steps, d) else steps + d;
        return r.sharedStepMs() * @as(f64, @floatFromInt(steps));
    }

    /// `sampled`: the round drew keyed samples, so it counts for sampled streams' overhead alone; `head_ms` its drafts.
    pub fn observeOverhead(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64) !void {
        const forward = r.shared_costs.get(@intCast(rows)) orelse return;
        if (r.k.learn_rows) try r.row_cost.observe(r.gpa, streams, rows, ms - forward - head_ms, sampled);
        // rows the table underprices are no fixed cost: called fixed, they would make the next draft look cheaper
        const row_ms = r.row_cost.extraMs(streams, sampled);
        // no fit yet: a wide round's excess may be its rows, and adding it to the overhead draws the next round wider
        if (r.k.learn_rows and streams > 1 and row_ms == 0 and rows > streams) return;
        const paid = alloc.rowTerm(r.shared_costs, true, .{ .row_ms = row_ms }, rows, streams);
        const extra = if (ms - forward - paid > 0.0) ms - forward - paid else 0.0;
        const fixed = if (extra - head_ms > 0.0) extra - head_ms else 0.0;
        try r.addOverhead(&r.overhead, streams, fixed, extra - fixed);
        if (!sampled) try r.addOverhead(&r.greedy_overhead, streams, fixed, extra - fixed);
    }

    fn addOverhead(r: *Rule, list: *std.ArrayList(Overhead), streams: u32, fixed: f64, head: f64) !void {
        for (list.items) |*o| {
            if (o.streams == streams) {
                o.ms = o.ms + 0.2 * (fixed - o.ms);
                o.head = o.head + 0.2 * (head - o.head);
                return;
            }
        }
        try list.append(r.gpa, .{ .streams = streams, .ms = fixed, .head = head });
    }
};

fn distance(a: u32, b: usize) usize {
    const x: usize = a;
    return if (x > b) x - b else b - x;
}

test {
    _ = @import("depth_test.zig");
    _ = @import("shared_price_test.zig");
    _ = @import("shared_verify_price_test.zig");
    _ = @import("shared_warm_price_test.zig");
    _ = @import("shared_calibration_test.zig");
    _ = @import("shared_warmup_test.zig");
    _ = @import("shared_head_price_test.zig");
    _ = @import("shared_price_learning_test.zig");
    _ = @import("shared_price_8_test.zig");
    _ = @import("shared_price_modes_test.zig");
}

test {
    _ = @import("shared_step_test.zig");
}

test "V16.2 C32 depth override: parser, band isolation [17..48], and Rule.budgetsForWith clamping" {
    const gpa = std.testing.allocator;
    const t = std.testing;

    // 1. Parser OFF / malformed invariance
    for ([_]?[]const u8{ null, "", "0", " 0 ", "false", "FALSE", "off", "OFF", "-1", "abc" }) |raw| {
        try t.expectEqual(@as(?u32, null), parseC32DepthOverride(raw));
        try t.expectEqual(@as(?u32, null), c32DepthOverrideFor(raw, 32));
    }
    try t.expectEqual(@as(?u32, 5), parseC32DepthOverride("5"));
    try t.expectEqual(@as(?u32, 6), parseC32DepthOverride(" 6 \n"));
    try t.expectEqual(@as(?u32, 7), parseC32DepthOverride("7"));

    // 2. Band isolation: strictly active for 17 <= live <= 48; strictly null for C1/C8/C16 and C64
    for ([_]usize{ 1, 2, 4, 8, 12, 16, 49, 56, 64 }) |live| {
        try t.expectEqual(@as(?u32, null), c32DepthOverrideFor("6", live));
    }
    for ([_]usize{ 17, 24, 32, 40, 48 }) |live| {
        try t.expectEqual(@as(?u32, 5), c32DepthOverrideFor("5", live));
        try t.expectEqual(@as(?u32, 6), c32DepthOverrideFor("6", live));
    }

    // 3. Rule.budgetsForWith: OFF invariance vs active target 5/6 in [17..48] with clamping, untouched at 1,8,16,64
    const No = struct {
        fn copy(_: *anyopaque, _: *const Who) bool {
            return false;
        }
    };
    var unused: u8 = 0;
    const probe: Probe = .{ .ptr = &unused, .copy = No.copy };

    var shared: Table = .{};
    defer shared.deinit(gpa);
    for (1..513) |w| try shared.put(gpa, @intCast(w), 12.0 + 0.5 * @as(f64, @floatFromInt(w)));
    const empty: Table = .{};

    var rule: Rule = .{
        .gpa = gpa,
        .prior = &.{ 0.88, 0.80, 0.74, 0.69, 0.64, 0.59, 0.55 },
        .most_drafts = 15,
        .shared_depth_ladder = .{ 15, 7, 5, 4, 4, 3 },
        .family_costs = &empty,
        .shared_costs = &shared,
        .mtp_step_ms = 0.16,
        .plain_guard = true,
        .node_probabilities = false,
        .batch_rows = 512,
        .batched_heads = true,
    };
    defer rule.deinit();

    var states: [64]?State = @splat(null);
    defer for (&states) |*s| if (s.*) |*x| x.deinit(gpa);
    var whos: [64]Who = undefined;
    for (&whos, &states) |*w, *st| w.* = .{ .state = st, .draft_room = 100, .finished = false, .forced = false };

    // Untouched outside [17..48]: OFF vs override="6" produce identical budgets at live=1,8,16,64
    var out_off: [64]i64 = undefined;
    var out_ov: [64]i64 = undefined;
    for ([_]usize{ 1, 8, 16, 64 }) |live| {
        const saved_rounds = rule.shared_rounds;
        try rule.budgetsForWith(whos[0..live], probe, false, out_off[0..live], live, null);
        rule.shared_rounds = saved_rounds;
        try rule.budgetsForWith(whos[0..live], probe, false, out_ov[0..live], live, 6);
        try t.expectEqualSlices(i64, out_off[0..live], out_ov[0..live]);
    }

    // Active at live = 24, 32, 40: exact target depth 5 and 6
    for ([_]usize{ 24, 32, 40 }) |live| {
        for ([_]u32{ 5, 6 }) |want| {
            try rule.budgetsForWith(whos[0..live], probe, false, out_ov[0..live], live, want);
            for (out_ov[0..live]) |d| try t.expectEqual(@as(i64, want), d);
        }
    }

    // Clamping checks at live=32: remaining draft_room (max_new), finished, forced, most_drafts, and batch_rows
    whos[0].draft_room = 4; // 3 drafts left
    whos[1].finished = true;
    whos[2].forced = true;
    try rule.budgetsForWith(whos[0..32], probe, false, out_ov[0..32], 32, 6);
    try t.expectEqual(@as(i64, 3), out_ov[0]);
    try t.expectEqual(@as(i64, 0), out_ov[1]);
    try t.expectEqual(@as(i64, 0), out_ov[2]);
    for (out_ov[3..32]) |d| try t.expectEqual(@as(i64, 6), d);

    // Clamped to most_drafts when override exceeds most_drafts
    whos[0].draft_room = 100;
    whos[1].finished = false;
    whos[2].forced = false;
    rule.most_drafts = 5;
    try rule.budgetsForWith(whos[0..32], probe, false, out_ov[0..32], 32, 9);
    for (out_ov[0..32]) |d| try t.expectEqual(@as(i64, 5), d);

    // Clamped to batch_rows (192 -> 32 fixed + 32*5 drafts)
    rule.most_drafts = 15;
    rule.batch_rows = 192;
    try rule.budgetsForWith(whos[0..32], probe, false, out_ov[0..32], 32, 7);
    for (out_ov[0..32]) |d| try t.expectEqual(@as(i64, 5), d);
}

test "V16.2 C32 depth override: live env Round-0 firstDepthFor, Config.sharedCapFor, AdaptiveDepthPolicy, and uniform C32 pass" {
    const gpa = std.testing.allocator;
    const t = std.testing;
    const env = @import("sys").env;
    const Cfg = @import("config.zig");
    const win = @import("windows.zig");
    const open = @import("open.zig");
    const shared_drafts = @import("shared_drafts.zig");
    const Engine = @import("engine.zig").Engine;
    const Stream = @import("stream.zig").Stream;
    const Fake = @import("fake.zig").Fake;
    const FixedClock = @import("fake.zig").FixedClock;

    const old = if (std.c.getenv(v162_c32_depth_env)) |v| try gpa.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old) |v| {
            _ = env.setenv(v162_c32_depth_env, v, 1);
            gpa.free(v);
        } else _ = env.unsetenv(v162_c32_depth_env);
    }

    var window_costs: [16]Cfg.Cost = undefined;
    for (&window_costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 11.5 + 0.42 * @as(f64, @floatFromInt(w - 1)) };
    const prior = [_]f64{ 0.88, 0.80, 0.74, 0.69, 0.64, 0.59, 0.55, 0.50 };
    var cfg = try Cfg.Config.init(gpa, .{
        .exact_width = 16,
        .mtp = true,
        .speculate = true,
        .drafts = 15,
        .fixed_draft_block = true,
        .allocate_shared_drafts = true,
        .draft_probabilities = true,
        .granted_depth = true,
        .plain_guard = true,
        .draft_streams = true,
        .draft_prior = &prior,
        .window_costs = &window_costs,
        .mtp_step_ms = 2.4 / 15.0,
        .shared_depth_ladder = .{ 15, 7, 5, 4, 4, 3 },
        .uniform_shared_min_b = 8,
        .batch_rows = 512,
        .max_streams = 64,
    }, 16, 15);
    defer cfg.deinit(gpa);

    var fake: Fake = .{ .gpa = gpa };
    defer fake.deinit();
    var clock: FixedClock = .{};
    var e = Engine.init(gpa, &cfg, fake.backend(), clock.clock());
    defer e.deinit();

    const p_off: win.AdaptiveDepthPolicy = .{};
    const p_on = win.AdaptiveDepthPolicy.parse("1");

    // 1. Strict OFF invariance (unset and "0")
    for ([_]?[:0]const u8{ null, "0" }) |val| {
        if (val) |v| try t.expectEqual(@as(c_int, 0), env.setenv(v162_c32_depth_env, v, 1)) else _ = env.unsetenv(v162_c32_depth_env);
        try t.expectEqual(@as(u32, 15), cfg.sharedCapFor(1));
        try t.expectEqual(@as(u32, 5), cfg.sharedCapFor(8));
        try t.expectEqual(@as(u32, 4), cfg.sharedCapFor(16));
        try t.expectEqual(@as(u32, 4), cfg.sharedCapFor(32));
        try t.expectEqual(@as(u32, 3), cfg.sharedCapFor(40));
        try t.expectEqual(@as(u32, 3), cfg.sharedCapFor(64));
        try t.expectEqual(@as(u32, 4), p_off.depthCapFor(&cfg, 32));
        try t.expectEqual(@as(u32, 4), p_on.depthCapFor(&cfg, 32));
        try t.expectEqual(@as(u32, 3), p_off.depthCapFor(&cfg, 64));
        try t.expectEqual(@as(u32, 3), p_on.depthCapFor(&cfg, 64));

        var s = try Stream.init(gpa, .{ .id = "off", .prompt = &.{ 1, 2, 3 }, .max_new = 64 });
        defer s.deinit(gpa);
        try t.expectEqual(@as(u32, 4), try open.firstDepthFor(&e, &s, .rule, 32));
        try t.expectEqual(@as(u32, 3), try open.firstDepthFor(&e, &s, .rule, 64));
    }

    // 2. Active TF_THOR_V162_C32_DEPTH=5 and 6: applies strictly to 17 <= live <= 48, works with & without adaptive depth
    for ([_]struct { env_val: [:0]const u8, want: u32 }{
        .{ .env_val = "5", .want = 5 },
        .{ .env_val = "6", .want = 6 },
    }) |case| {
        try t.expectEqual(@as(c_int, 0), env.setenv(v162_c32_depth_env, case.env_val, 1));

        // C1, C8, C16, C64 strictly untouched across Config.sharedCapFor & AdaptiveDepthPolicy.depthCapFor
        try t.expectEqual(@as(u32, 15), cfg.sharedCapFor(1));
        try t.expectEqual(@as(u32, 5), cfg.sharedCapFor(8));
        try t.expectEqual(@as(u32, 4), cfg.sharedCapFor(16));
        try t.expectEqual(@as(u32, 3), cfg.sharedCapFor(49));
        try t.expectEqual(@as(u32, 3), cfg.sharedCapFor(64));
        try t.expectEqual(@as(u32, 15), p_off.depthCapFor(&cfg, 1));
        try t.expectEqual(@as(u32, 5), p_off.depthCapFor(&cfg, 8));
        try t.expectEqual(@as(u32, 6), p_on.depthCapFor(&cfg, 8));
        try t.expectEqual(@as(u32, 4), p_off.depthCapFor(&cfg, 16));
        try t.expectEqual(@as(u32, 4), p_on.depthCapFor(&cfg, 16));
        try t.expectEqual(@as(u32, 3), p_off.depthCapFor(&cfg, 64));
        try t.expectEqual(@as(u32, 3), p_on.depthCapFor(&cfg, 64));

        // Mid-concurrency band [17..48]: exact target depth both with and without TF_THOR_V15_ADAPTIVE_DEPTH
        for ([_]usize{ 17, 24, 32, 40, 48 }) |live| {
            try t.expectEqual(case.want, cfg.sharedCapFor(live));
            try t.expectEqual(case.want, p_off.depthCapFor(&cfg, live));
            try t.expectEqual(case.want, p_on.depthCapFor(&cfg, live));
        }

        // Round-0 firstDepthFor: exact target at live=24,32,40; untouched at 1,8,16,64; clamped to remaining max_new
        var s = try Stream.init(gpa, .{ .id = "r0", .prompt = &.{ 1, 2, 3 }, .max_new = 64 });
        defer s.deinit(gpa);
        try t.expectEqual(@as(u32, 6), try open.firstDepthFor(&e, &s, .rule, 1));
        try t.expectEqual(@as(u32, 5), try open.firstDepthFor(&e, &s, .rule, 8));
        try t.expectEqual(@as(u32, 4), try open.firstDepthFor(&e, &s, .rule, 16));
        try t.expectEqual(case.want, try open.firstDepthFor(&e, &s, .rule, 24));
        try t.expectEqual(case.want, try open.firstDepthFor(&e, &s, .rule, 32));
        try t.expectEqual(case.want, try open.firstDepthFor(&e, &s, .rule, 40));
        try t.expectEqual(@as(u32, 3), try open.firstDepthFor(&e, &s, .rule, 64));

        var short = try Stream.init(gpa, .{ .id = "short", .prompt = &.{ 1, 2, 3 }, .max_new = 4 });
        defer short.deinit(gpa);
        try t.expectEqual(@as(u32, 3), try open.firstDepthFor(&e, &short, .rule, 32));

        // Steady-state uniform C32 pass (batched_dspark): M = 32 * (want + 1) = 192 / 224 verify rows
        var ss: [32]Stream = undefined;
        var plans: [32]win.Plan = undefined;
        var heads: [32]usize = undefined;
        var budgets_out: [32]i64 = undefined;
        for (0..32) |i| {
            ss[i] = try Stream.init(gpa, .{ .id = "c32", .prompt = &.{ 1, 2, 3 }, .max_new = 128 });
            plans[i] = .{ .stream = &ss[i], .position = 0, .kind = .head, .held = case.want + 2 };
            heads[i] = i;
        }
        defer for (&ss) |*st| st.deinit(gpa);

        try win.allocateWithPolicy(&e, &plans, p_off);
        var total_rows: usize = 0;
        for (plans) |p| {
            try t.expectEqual(@as(usize, case.want), p.count());
            total_rows += 1 + p.count();
        }
        try t.expectEqual(@as(usize, 32 * (case.want + 1)), total_rows);

        try shared_drafts.budgetsWithPolicy(&e, &plans, &heads, &budgets_out, p_off);
        for (budgets_out) |d| try t.expectEqual(@as(i64, case.want), d);
    }

    // 3. Clamp to most_drafts when TF_THOR_V162_C32_DEPTH > most_drafts
    try t.expectEqual(@as(c_int, 0), env.setenv(v162_c32_depth_env, "99", 1));
    try t.expectEqual(@as(u32, 15), cfg.sharedCapFor(32));
    try t.expectEqual(@as(u32, 15), p_off.depthCapFor(&cfg, 32));
    try t.expectEqual(@as(u32, 15), p_on.depthCapFor(&cfg, 32));
}

test "V16.4-L3d TF_THOR_V164_MULTI_MAX_DEPTH caps multi-lane stragglers (live>=2) while leaving solo live==1 untouched" {
    const gpa = std.testing.allocator;
    const t = std.testing;
    const env = @import("sys").env;
    const Cfg = @import("config.zig");
    const win = @import("windows.zig");
    const open = @import("open.zig");
    const shared_drafts = @import("shared_drafts.zig");
    const Engine = @import("engine.zig").Engine;
    const Stream = @import("stream.zig").Stream;
    const Fake = @import("fake.zig").Fake;
    const FixedClock = @import("fake.zig").FixedClock;

    // 1. Parser invariance + solo live==1 exclusion
    for ([_]?[]const u8{ null, "", "0", " 0 ", "false", "off", "-1", "abc" }) |raw| {
        try t.expectEqual(@as(?u32, null), parseMultiMaxDepth(raw));
        try t.expectEqual(@as(?u32, null), multiMaxDepthFor(raw, 4));
    }
    try t.expectEqual(@as(?u32, null), multiMaxDepthFor("4", 1));
    try t.expectEqual(@as(?u32, 4), multiMaxDepthFor("4", 2));
    try t.expectEqual(@as(?u32, 4), multiMaxDepthFor(" 4 \n", 8));

    // Pure resolver: never touches live==1; caps d8=6 -> 4; never raises d64=3 or d8=3 up to 4.
    try t.expectEqual(@as(?u32, null), resolvedDepthOverrideFor(null, "4", "1", null, 1));
    try t.expectEqual(@as(?u32, 4), resolvedDepthOverrideFor(null, "4", "1", null, 2));
    try t.expectEqual(@as(?u32, 4), resolvedDepthOverrideFor(null, "4", "1", null, 8));
    try t.expectEqual(@as(?u32, null), resolvedDepthOverrideFor(null, "4", "1", null, 16));
    try t.expectEqual(@as(?u32, null), resolvedDepthOverrideFor(null, "4", "1", null, 32));
    try t.expectEqual(@as(?u32, null), resolvedDepthOverrideFor(null, "4", "1", null, 64));
    try t.expectEqual(@as(?u32, null), resolvedDepthOverrideFor(null, "4", "3,3,3,2", null, 4));
    try t.expectEqual(@as(?u32, 4), resolvedDepthOverrideFor("6", "4", "1", null, 32));
    try t.expectEqual(@as(?u32, 2), resolvedDepthOverrideFor(null, "2", "1", null, 64));

    const old_c32 = if (std.c.getenv(v162_c32_depth_env)) |v| try gpa.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old_c32) |v| {
            _ = env.setenv(v162_c32_depth_env, v, 1);
            gpa.free(v);
        } else _ = env.unsetenv(v162_c32_depth_env);
    }
    const old_multi = if (std.c.getenv(v164_multi_max_depth_env)) |v| try gpa.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old_multi) |v| {
            _ = env.setenv(v164_multi_max_depth_env, v, 1);
            gpa.free(v);
        } else _ = env.unsetenv(v164_multi_max_depth_env);
    }
    const old_adap = if (std.c.getenv("TF_THOR_V15_ADAPTIVE_DEPTH")) |v| try gpa.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old_adap) |v| {
            _ = env.setenv("TF_THOR_V15_ADAPTIVE_DEPTH", v, 1);
            gpa.free(v);
        } else _ = env.unsetenv("TF_THOR_V15_ADAPTIVE_DEPTH");
    }
    _ = env.unsetenv(v162_c32_depth_env);

    var window_costs: [16]Cfg.Cost = undefined;
    for (&window_costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 11.5 + 0.42 * @as(f64, @floatFromInt(w - 1)) };
    const prior = [_]f64{ 0.88, 0.80, 0.74, 0.69, 0.64, 0.59, 0.55, 0.50 };
    var cfg = try Cfg.Config.init(gpa, .{
        .exact_width = 16,
        .mtp = true,
        .speculate = true,
        .drafts = 15,
        .fixed_draft_block = true,
        .allocate_shared_drafts = true,
        .draft_probabilities = true,
        .granted_depth = true,
        .plain_guard = true,
        .draft_streams = true,
        .draft_prior = &prior,
        .window_costs = &window_costs,
        .mtp_step_ms = 2.4 / 15.0,
        .shared_depth_ladder = .{ 15, 7, 5, 4, 4, 3 },
        .uniform_shared_min_b = 8,
        .batch_rows = 512,
        .max_streams = 64,
    }, 16, 15);
    defer cfg.deinit(gpa);

    var fake: Fake = .{ .gpa = gpa };
    defer fake.deinit();
    var clock: FixedClock = .{};
    var e = Engine.init(gpa, &cfg, fake.backend(), clock.clock());
    defer e.deinit();

    const p_off: win.AdaptiveDepthPolicy = .{};
    const p_on = win.AdaptiveDepthPolicy.parse("1");

    // 2. Live env: TF_THOR_V164_MULTI_MAX_DEPTH=4 with adaptive depth ON caps C32 stragglers (live=2..8: 6 -> 4)
    // while leaving solo C1 (live=1) at full 15 and C64 (live=64) at 3!
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_THOR_V15_ADAPTIVE_DEPTH", "1", 1));
    try t.expectEqual(@as(c_int, 0), env.setenv(v164_multi_max_depth_env, "4", 1));

    try t.expectEqual(@as(u32, 15), cfg.sharedCapFor(1));
    try t.expectEqual(@as(u32, 15), p_off.depthCapFor(&cfg, 1));
    try t.expectEqual(@as(u32, 15), p_on.depthCapFor(&cfg, 1));
    for ([_]usize{ 2, 4, 6, 8 }) |live| {
        try t.expectEqual(@as(u32, 4), cfg.sharedCapFor(live));
        try t.expectEqual(@as(u32, 4), p_off.depthCapFor(&cfg, live));
        try t.expectEqual(@as(u32, 4), p_on.depthCapFor(&cfg, live));
    }
    try t.expectEqual(@as(u32, 4), p_on.depthCapFor(&cfg, 16));
    try t.expectEqual(@as(u32, 4), p_on.depthCapFor(&cfg, 32));
    try t.expectEqual(@as(u32, 3), p_on.depthCapFor(&cfg, 64));
    try t.expectEqual(@as(u32, 3), cfg.sharedCapFor(64));

    // Solo live=1 firstDepthFor keeps full 6 (untouched); straggler live=4 is capped to 4!
    var s_solo = try Stream.init(gpa, .{ .id = "solo", .prompt = &.{ 1, 2, 3 }, .max_new = 64 });
    defer s_solo.deinit(gpa);
    try t.expectEqual(@as(u32, 6), try open.firstDepthFor(&e, &s_solo, .rule, 1));
    try t.expectEqual(@as(u32, 4), try open.firstDepthFor(&e, &s_solo, .rule, 4));
    try t.expectEqual(@as(u32, 3), try open.firstDepthFor(&e, &s_solo, .rule, 64));

    // Uniform C32 straggler pass (4 live streams under TF_THOR_V15_ADAPTIVE_DEPTH=1): capped to 4 (not 6!).
    var ss: [4]Stream = undefined;
    var plans: [4]win.Plan = undefined;
    var heads: [4]usize = undefined;
    var budgets_out: [4]i64 = undefined;
    for (0..4) |i| {
        ss[i] = try Stream.init(gpa, .{ .id = "straggler", .prompt = &.{ 1, 2, 3 }, .max_new = 128 });
        plans[i] = .{ .stream = &ss[i], .position = 0, .kind = .head, .held = 6 };
        heads[i] = i;
    }
    defer for (&ss) |*st| st.deinit(gpa);
    try win.allocateWithPolicy(&e, &plans, p_on);
    for (plans) |p| try t.expectEqual(@as(usize, 4), p.count());
    try shared_drafts.budgetsWithPolicy(&e, &plans, &heads, &budgets_out, p_on);
    for (budgets_out) |d| try t.expectEqual(@as(i64, 4), d);

    // 3. Rule.budgetsForWithLimits: live==1 untouched; live==4 capped to 4 even without adaptive depth.
    const No = struct {
        fn copy(_: *anyopaque, _: *const Who) bool {
            return false;
        }
    };
    var unused: u8 = 0;
    const probe: Probe = .{ .ptr = &unused, .copy = No.copy };
    var shared_tbl: Table = .{};
    defer shared_tbl.deinit(gpa);
    for (1..129) |w| try shared_tbl.put(gpa, @intCast(w), 12.0 + 0.5 * @as(f64, @floatFromInt(w)));
    const empty: Table = .{};
    var rule: Rule = .{
        .gpa = gpa,
        .prior = &.{ 0.95, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82 },
        .most_drafts = 15,
        .shared_depth_ladder = .{ 15, 7, 5, 4, 4, 3 },
        .family_costs = &empty,
        .shared_costs = &shared_tbl,
        .mtp_step_ms = 0.16,
        .plain_guard = false,
        .node_probabilities = false,
        .batch_rows = 512,
        .batched_heads = true,
    };
    defer rule.deinit();
    var states: [4]?State = @splat(null);
    defer for (&states) |*s| if (s.*) |*x| x.deinit(gpa);
    var whos: [4]Who = undefined;
    for (&whos, &states) |*w, *st| w.* = .{ .state = st, .draft_room = 100, .finished = false, .forced = false };
    var out_solo_off: [1]i64 = undefined;
    var out_solo_cap: [1]i64 = undefined;
    try rule.budgetsForWithLimits(whos[0..1], probe, false, &out_solo_off, 1, null, null);
    try rule.budgetsForWithLimits(whos[0..1], probe, false, &out_solo_cap, 1, null, 4);
    try t.expectEqual(out_solo_off[0], out_solo_cap[0]);
    try t.expect(out_solo_cap[0] > 4); // solo live==1 stays > 4!
    var out_multi: [4]i64 = undefined;
    try rule.budgetsForWithLimits(&whos, probe, false, &out_multi, 4, null, 4);
    for (out_multi) |d| try t.expect(d <= 4);
}

test "V18 drain min M>=128 floor: default OFF, preserves solo and B>=26, keeps B*(d+1)>=128 in [min_b..25]" {
    const t = std.testing;
    try t.expectEqual(@as(?usize, null), parseV18DrainMinM128MinB(null));
    try t.expectEqual(@as(?usize, null), parseV18DrainMinM128MinB("0"));
    try t.expectEqual(@as(?usize, null), parseV18DrainMinM128MinB("off"));
    try t.expectEqual(@as(?usize, 16), parseV18DrainMinM128MinB("1"));
    try t.expectEqual(@as(?usize, 16), parseV18DrainMinM128MinB("on"));
    try t.expectEqual(@as(?usize, 20), parseV18DrainMinM128MinB("20"));
    try t.expectEqual(@as(?usize, null), parseV18DrainMinM128MinB("2"));
    try t.expectEqual(@as(?usize, 18), parseV18DrainMinM128MinB("18"));

    // OFF -> null everywhere
    try t.expectEqual(@as(?u32, null), v18DrainMinM128DepthFor(null, 24));
    try t.expectEqual(@as(?u32, null), v18DrainMinM128DepthFor("0", 24));
    // Solo & B < min_b & B >= 26 -> null (untouched!)
    try t.expectEqual(@as(?u32, null), v18DrainMinM128DepthFor("1", 1));
    try t.expectEqual(@as(?u32, null), v18DrainMinM128DepthFor("1", 15));
    try t.expectEqual(@as(?u32, null), v18DrainMinM128DepthFor("1", 26));
    try t.expectEqual(@as(?u32, null), v18DrainMinM128DepthFor("1", 32));
    try t.expectEqual(@as(?u32, null), v18DrainMinM128DepthFor("1", 64));

    // Active drain window [16..25]: every B achieves B * (d + 1) >= 128 and d <= 7!
    for (16..26) |b| {
        const d = v18DrainMinM128DepthFor("1", b).?;
        try t.expect(d >= 5 and d <= 7);
        try t.expect(b * (d + 1) >= 128);
    }
    try t.expectEqual(@as(?u32, 5), v18DrainMinM128DepthFor("1", 25)); // 25*6 = 150
    try t.expectEqual(@as(?u32, 5), v18DrainMinM128DepthFor("1", 22)); // 22*6 = 132
    try t.expectEqual(@as(?u32, 6), v18DrainMinM128DepthFor("1", 21)); // 21*7 = 147
    try t.expectEqual(@as(?u32, 6), v18DrainMinM128DepthFor("1", 19)); // 19*7 = 133
    try t.expectEqual(@as(?u32, 7), v18DrainMinM128DepthFor("1", 18)); // 18*8 = 144
    try t.expectEqual(@as(?u32, 7), v18DrainMinM128DepthFor("1", 16)); // 16*8 = 128
}
