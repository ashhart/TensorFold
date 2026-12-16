//! Cost-derived DSpark depth: verify the k drafts maximizing E(k) - lambda verify[k]; clock-free, so ranks agree.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Costs = @import("costs.zig").Costs;
const calib = @import("calib.zig");
const joint = @import("joint.zig");
const tree = @import("tree.zig");

pub const rate_window = 16; // rounds in a slot's running rate
pub const slot_rows = 16; // a slot's window at most

pub const Mode = enum { cost, static };

/// The knobs (TF_DSV41_DEPTH, _DRAFT_DEPTH, _DRAFT_SKIP, _DEPTH_JOINT, _DEPTH_FAIR, _DEPTH_HOST_MS, _GRAPH_ROWS_MAX).
pub const Settings = struct {
    mode: Mode = .cost,
    cap: usize = 5,
    skip: bool = true,
    joint: u2 = 1,
    fair: f64 = joint.fair,
    host_ms: f64 = joint.host_ms,
    max_rows: u64 = 64,
    code_accept: bool = false, // TF_DSV41_CODE_ACCEPT: expand high-acceptance short-context chains
    context_bucket: u64 = 2048, // TF_DSV41_GRAPH_BUCKET; short contexts only use its linear buckets
    plain_streams: usize = 0, // TF_DSV41_DRAFT_PLAIN_STREAMS: a round with this many active streams or more decodes plain; 0 = off
    adapt_bypass_streams: usize = 0, // TF_DSV41_ADAPT_BYPASS: min active streams for hysteresis-gated adaptive bypass (0 = off)
    sampled_cal: bool = false, // TF_DSV41_SAMPLED_CAL: separate greedy (T=0) and sampled (T>0) calibration
    diag: bool = false, // TF_DSV41_DIAG: compact row-bucket & margin calibration summary logs
    narrow_width: usize = 0, // TF_DSV41_DSPARK_NARROW: adaptive narrow width (0 = off) for width-aware D[S,W] pricing
    w2_on: bool = true, // TF_DSV41_DSPARK_W2: include W=2 (FULL2) in S>=2 portfolio
    w1_on: bool = false, // TF_DSV41_DSPARK_W1: include W=1 (FULL1) challenger in S>=3 portfolio
    force_w: u32 = 0, // TF_DSV41_DSPARK_FORCE_W: force explicit width W (1..block) for controlled ablations
    emit_j: u32 = 0, // TF_DSV41_DSPARK_EMIT_J: decoupled FULL emission depth J (0 => J==W, else min(J,W))
    ds_compact: bool = true, // TF_DSV41_DS_COMPACT: post-final-attention W=3->J=2 compaction at S>=3
};

/// [E(0) .. E(len)]: tokens a round verifying k drafts commits on average, into `out` (len + 1).
pub fn expectedTokens(qs: []const f64, out: []f64) void {
    var run: f64 = 1.0;
    var e: f64 = 1.0;
    out[0] = 1.0;
    for (qs, out[1..]) |q, *o| {
        run *= q;
        e += run;
        o.* = e;
    }
}

pub const Best = struct { k: usize, surplus: f64 };

/// The k from `least` to len(qs) (bounded by the table) maximizing E(k) - rate verify[k]; ties to the smaller k.
pub fn bestK(qs: []const f64, verify: []const f64, rate: f64, least: usize) Best {
    var es: [slot_rows + 1]f64 = undefined;
    const n = @min(qs.len, slot_rows);
    expectedTokens(qs[0..n], es[0 .. n + 1]);
    const top = @min(n, verify.len - 1);
    var best: Best = .{ .k = 0, .surplus = -std.math.inf(f64) };
    var k = least;
    while (k <= top) : (k += 1) {
        const s = es[k] - rate * verify[k];
        if (s > best.surplus + 1e-12) best = .{ .k = k, .surplus = s };
    }
    return best;
}

pub const Round = struct { tokens: f64, ms: f64 };

/// The last `rate_window` rounds: (tokens, modelled ms), oldest first.
pub const Ring = struct {
    items: [rate_window]Round = undefined,
    len: usize = 0,
    head: usize = 0,

    pub fn push(r: *Ring, x: Round) void {
        r.items[(r.head + r.len) % rate_window] = x;
        if (r.len < rate_window) r.len += 1 else r.head = (r.head + 1) % rate_window;
    }

    fn sums(r: Ring) Round {
        var tokens: f64 = 0.0; // whole tokens: exact
        var ms: joint.PySum = .{};
        for (0..r.len) |i| {
            const x = r.items[(r.head + i) % rate_window];
            tokens += x.tokens;
            ms.add(x.ms);
        }
        return .{ .tokens = tokens, .ms = ms.total() };
    }
};

const First = struct { pos: usize = 0, token: u32, p: f64, m: f64 = -1.0 };

pub const Slot = struct {
    rounds: Ring = .{},
    used: [slot_rows]f64 = undefined, // this window's confidences
    used_margin: [slot_rows]f64 = @splat(-1.0), // coupled-Gumbel margins for this window
    used_len: usize = 0,
    drafted: bool = false,
    draft_wide: bool = false,
    draft_width: u32 = 0,
    sampled: bool = false,
    first: ?First = null, // a zero-depth round's first draft, until its bonus
    q1: ?f64 = null,
    rows: usize = 0,
    keep: usize = 0,
    ms: ?f64 = null, // a tree round's modelled ms
    /// Causal per-position calibrated acceptance EMA for aggregate width economics U(W).
    q_ema: [5]f64 = .{ 0.65, 0.55, 0.48, 0.42, 0.38 },
    q_seen: [5]bool = @splat(false),

    fn noteQs(st: *Slot, qs: []const f64) void {
        const lim = @min(qs.len, st.q_ema.len);
        for (0..lim) |j| {
            const q = @min(@max(qs[j], 0.0), calib.q_max);
            st.q_ema[j] = if (st.q_seen[j]) 0.70 * st.q_ema[j] + 0.30 * q else q;
            st.q_seen[j] = true;
        }
    }

    fn use(st: *Slot, conf: []const f64) void {
        st.useWithMargin(conf, &.{});
    }

    fn useWithMargin(st: *Slot, conf: []const f64, margins: []const f64) void {
        st.used_len = @min(conf.len, slot_rows);
        @memcpy(st.used[0..st.used_len], conf[0..st.used_len]);
        @memset(st.used_margin[0..st.used_len], -1.0);
        const ml = @min(margins.len, st.used_len);
        @memcpy(st.used_margin[0..ml], margins[0..ml]);
    }
};

const Acc = struct { slot: u32, tokens: f64, rows: u64, drafted: bool, draft_wide: bool = false, draft_width: u32 = 0, sampled: bool = false };

pub const Depth = struct {
    gpa: Allocator,
    set: Settings,
    costs: Costs,
    cal: calib.Calibration,
    sampled_cal: ?calib.Calibration = null, // active when set.sampled_cal is true (T>0 streams)
    stats: calib.Stats,
    slots: std.ArrayList(?Slot) = .empty,
    acc: std.ArrayList(Acc) = .empty, // the open round's commits, in commit order
    agg: [costs_rows + 1]Ring = @splat(.{}), // by windows in a round: recent (tokens, modelled ms)
    expanded_rounds: u64 = 0,
    expanded_rows: u64 = 0,
    forward_rows: u64 = 16, // Lanes.model supplies the real forward cap, not the allocator's graph limit
    // Adaptive whole-round pre-draft bypass state (rank 0 deterministic, updated in close()).
    bypass_on: bool = false,
    bypass_low_streak: u32 = 0,
    bypass_rounds: u32 = 0,
    bypass_probe_left: u32 = 0,
    bypass_probe_tokens: f64 = 0.0,
    bypass_probe_ms: f64 = 0.0,
    bypass_total_rounds: u64 = 0,
    // Compact diagnostic histogram of real total rows per round (1..16+) and width/zero-depth counters.
    diag_rows: [17]u64 = @splat(0),
    diag_rounds: u64 = 0,
    diag_wide_picks: u64 = 0,
    diag_narrow_picks: u64 = 0,
    diag_w_picks: [6]u64 = @splat(0),
    last_round_width: u32 = 0,
    diag_zero_depth: u64 = 0,

    const costs_rows = 64;

    /// `costs` is copied; `block` is the DSpark block (the calibration's positions).
    pub fn init(gpa: Allocator, costs: Costs, block: usize, set: Settings) !Depth {
        var cal = try calib.Calibration.init(gpa, block);
        errdefer cal.deinit(gpa);
        var sampled_cal: ?calib.Calibration = if (set.sampled_cal) try calib.Calibration.init(gpa, block) else null;
        errdefer if (sampled_cal) |*sc| sc.deinit(gpa);
        return .{ .gpa = gpa, .set = set, .costs = try costs.clone(gpa), .cal = cal, .sampled_cal = sampled_cal, .stats = .{ .positions = block } };
    }

    pub fn deinit(d: *Depth) void {
        d.costs.deinit(d.gpa);
        d.cal.deinit(d.gpa);
        if (d.sampled_cal) |*sc| sc.deinit(d.gpa);
        d.slots.deinit(d.gpa);
        d.acc.deinit(d.gpa);
    }

    /// Active calibration table for this regime (sampled_cal when split mode is on and T>0, else cal).
    pub fn calFor(d: *Depth, is_sampled: bool) *calib.Calibration {
        if (is_sampled) if (d.sampled_cal) |*sc| return sc;
        return &d.cal;
    }

    pub fn calForConst(d: *const Depth, is_sampled: bool) *const calib.Calibration {
        if (is_sampled) if (d.sampled_cal) |*sc| return sc;
        return &d.cal;
    }

    pub fn reset(d: *Depth, slot: u32) void {
        if (slot < d.slots.items.len) d.slots.items[slot] = null;
    }

    pub fn state(d: *Depth, slot: u32) !*Slot {
        while (d.slots.items.len <= slot) try d.slots.append(d.gpa, null);
        const s = &d.slots.items[slot];
        if (s.* == null) s.* = .{};
        return &s.*.?;
    }

    /// The slot's committed tokens per modelled ms over its recent rounds (two a drafting 2-row round before any).
    pub fn rate(d: *Depth, slot: u32) !f64 {
        const st = try d.state(slot);
        if (st.rounds.len > 0) {
            const s = st.rounds.sums();
            return s.tokens / s.ms;
        }
        return 2.0 / (d.costs.windowMs(2) + d.costs.draftMs(1, d.set.narrow_width == 0));
    }

    fn least(d: *const Depth, alone: bool, first: ?u32) usize {
        return if (d.set.skip and alone and first != null) 0 else 1;
    }

    /// Drafts to verify of `conf` (1 .. min(most, len, cap); 0 .. when alone with zero depth on and `first` known).
    pub fn choose(d: *Depth, slot: u32, conf: []const f64, most: usize, alone: bool, first: ?u32) !usize {
        return d.chooseFor(slot, conf, most, alone, first, false);
    }

    /// `choose` parameterized by whether the slot's sampling regime is stochastic (T>0).
    pub fn chooseFor(d: *Depth, slot: u32, conf: []const f64, most: usize, alone: bool, first: ?u32, is_sampled: bool) !usize {
        return d.chooseForMargin(slot, conf, &.{}, most, alone, first, is_sampled);
    }

    pub fn chooseForMargin(d: *Depth, slot: u32, conf: []const f64, margins: []const f64, most: usize, alone: bool, first: ?u32, is_sampled: bool) !usize {
        return d.chooseForTokens(slot, conf, margins, &.{}, most, alone, first, is_sampled);
    }

    pub fn chooseForTokens(d: *Depth, slot: u32, conf: []const f64, margins: []const f64, tokens: []const u32, most: usize, alone: bool, first: ?u32, is_sampled: bool) !usize {
        const top = @min(@min(most, conf.len), d.set.cap);
        const st = try d.state(slot);
        st.first = null;
        st.q1 = null;
        st.ms = null;
        st.sampled = is_sampled;
        if (top == 0) {
            st.used_len = 0;
            st.drafted = false;
            return 0;
        }
        var k = top;
        if (d.set.mode == .cost) {
            const cal = d.calForConst(is_sampled);
            var qs: [slot_rows]f64 = undefined;
            for (conf[0..top], qs[0..top], 0..) |p, *q, j| {
                const m: f64 = if (is_sampled and j < margins.len) margins[j] else -1.0;
                q.* = cal.qWithMargin(j, p, m);
            }
            st.noteQs(qs[0..top]);
            const lo = d.least(alone, first);
            const r = try d.rate(slot);
            if (is_sampled) {
                var v_solo: [slot_rows]f64 = undefined;
                const vn = @min(d.costs.verify.len, slot_rows);
                for (0..vn) |vi| v_solo[vi] = d.costs.verifyMs(1, @intCast(vi + 1));
                k = @max(lo, @min(bestK(qs[0..top], v_solo[0..vn], r, lo).k, top));
            } else {
                k = @max(lo, @min(bestK(qs[0..top], d.costs.verify, r, lo).k, top));
            }
            if (k == 0 and top > 0) d.diag_zero_depth += 1;
            st.q1 = qs[0];
            if (k < top) {
                const next_tok: ?u32 = if (k < tokens.len) tokens[k] else if (k == 0) first else null;
                if (next_tok) |tok| {
                    st.first = .{ .pos = k, .token = tok, .p = conf[k], .m = if (is_sampled and k < margins.len) margins[k] else -1.0 };
                }
            }
        }
        st.useWithMargin(conf[0..k], if (is_sampled) margins else &.{});
        st.drafted = true;
        st.draft_width = if (d.last_round_width > 0) d.last_round_width else @intCast(@min(conf.len, 5));
        st.draft_wide = (d.set.narrow_width == 0 or st.draft_width > d.set.narrow_width);
        return k;
    }

    /// Whether adaptive whole-round pre-draft bypass is active for a round of `active_streams` streams.
    pub fn shouldBypass(d: *const Depth, active_streams: usize) bool {
        if (d.set.adapt_bypass_streams == 0 or active_streams < d.set.adapt_bypass_streams) return false;
        return d.bypass_on;
    }

    /// Modelled bare-target rate (tokens/ms) for `n` active streams running 1 row each without DSpark.
    fn bareRate(d: *const Depth, n: usize) f64 {
        const ms = d.roundMs(@intCast(n), @intCast(n), false);
        return @as(f64, @floatFromInt(n)) / @max(ms, 1e-6);
    }

    /// Modelled ms of a round: its window of `rows` total rows, each further window's overhead, the pass.
    pub fn roundMs(d: *const Depth, rows: u64, windows: u64, drafted: bool) f64 {
        return d.roundMsWidth(rows, windows, drafted, d.set.narrow_width == 0);
    }

    pub fn roundMsWidth(d: *const Depth, rows: u64, windows: u64, drafted: bool, is_wide: bool) f64 {
        return d.roundMsRegime(rows, windows, drafted, is_wide, false);
    }

    pub fn roundMsRegime(d: *const Depth, rows: u64, windows: u64, drafted: bool, is_wide: bool, is_sampled: bool) f64 {
        return d.roundMsWidthRegime(rows, windows, drafted, if (is_wide) 5 else @intCast(@max(d.set.narrow_width, 3)), is_sampled);
    }

    pub fn roundMsWidthRegime(d: *const Depth, rows: u64, windows: u64, drafted: bool, draft_width: u32, is_sampled: bool) f64 {
        const d_ms = if (!drafted) 0.0 else if (draft_width >= 1 and draft_width <= 5)
            d.costs.draftMsForWidth(windows, draft_width)
        else
            d.costs.draftMs(windows, d.set.narrow_width == 0);
        return d.costs.verifyMsFor(windows, @intCast(rows), is_sampled) + d_ms + (if (d.set.joint == 2) d.set.host_ms else 0.0);
    }

    /// Causal aggregate width economics across the eligible width portfolio for S active slots.
    /// S=1: {3, 5}; S=2: {2 (if w2), 3, 5}; S=3,4: {1 (if w1), 2 (if w2), 3}.
    pub fn chooseDraftWidth(d: *Depth, slot_ids: []const u32, is_sampled: []const bool, narrow: u32, wide: u32, max_wide_group: u32) u32 {
        if (slot_ids.len == 0) return wide;
        const S = slot_ids.len;
        if (d.set.force_w >= 1 and d.set.force_w <= wide and S * d.set.force_w <= 16) {
            const fw = d.set.force_w;
            d.last_round_width = fw;
            if (fw < d.diag_w_picks.len) d.diag_w_picks[fw] += 1;
            return fw;
        }
        if (narrow == 0 and !d.set.w2_on and !d.set.w1_on) {
            d.last_round_width = wide;
            return wide;
        }
        var cands_buf: [6]u32 = undefined;
        var nc: usize = 0;
        if (d.set.w1_on and S >= 3 and 1 <= wide and S * 1 <= 16) {
            cands_buf[nc] = 1;
            nc += 1;
        }
        if (d.set.w2_on and S >= 2 and 2 <= wide and S * 2 <= 16) {
            cands_buf[nc] = 2;
            nc += 1;
        }
        if (narrow >= 1 and narrow < wide and S * narrow <= 16) {
            if (std.mem.indexOfScalar(u32, cands_buf[0..nc], narrow) == null) {
                cands_buf[nc] = narrow;
                nc += 1;
            }
        }
        if (S <= max_wide_group and S * wide <= 16 and (S <= 2 or narrow == 0)) {
            if (std.mem.indexOfScalar(u32, cands_buf[0..nc], wide) == null) {
                cands_buf[nc] = wide;
                nc += 1;
            }
        }
        if (nc == 0) {
            const fb: u32 = if (narrow > 0 and S * narrow <= 16) narrow else wide;
            d.last_round_width = fb;
            return fb;
        }
        std.mem.sort(u32, cands_buf[0..nc], {}, std.sort.asc(u32));
        if (nc == 1) {
            const only_w = cands_buf[0];
            d.last_round_width = only_w;
            if (only_w < d.diag_w_picks.len) d.diag_w_picks[only_w] += 1;
            if (only_w == wide) d.diag_wide_picks += 1 else d.diag_narrow_picks += 1;
            return only_w;
        }
        var any_sampled = false;
        for (is_sampled) |sm| any_sampled = any_sampled or sm;
        var qmat: [16][5]f64 = undefined;
        const cap_w: usize = @min(@as(usize, wide), 5);
        const tail_cap: f64 = if (S == 1 and any_sampled) 0.97 else 0.92;
        const step_up_thresh: f64 = if (S == 1 and any_sampled) 1.002 else 1.005;
        for (slot_ids, 0..) |sl, si| {
            const sm = if (si < is_sampled.len) is_sampled[si] else any_sampled;
            const st_opt = if (sl < d.slots.items.len) d.slots.items[sl] else null;
            const cal = d.calForConst(sm);
            for (0..cap_w) |j| {
                if (st_opt) |st| {
                    if (st.q_seen[j]) {
                        qmat[si][j] = st.q_ema[j];
                    } else if (j > 0) {
                        const f_prev = @max(cal.factor(j - 1), 0.1);
                        const f_cur = cal.factor(j);
                        qmat[si][j] = @min(@max(qmat[si][j - 1] * @min(f_cur / f_prev, tail_cap), 0.05), calib.q_max);
                    } else {
                        qmat[si][j] = if (sm) 0.62 else 0.78;
                    }
                } else {
                    const base_q: f64 = if (sm) 0.62 else 0.78;
                    qmat[si][j] = base_q * std.math.pow(f64, 0.85, @as(f64, @floatFromInt(j)));
                }
            }
        }
        var best_w = cands_buf[0];
        var best_u = d.evalWidthUtility(S, qmat[0..S], best_w, any_sampled);
        for (cands_buf[1..nc]) |cand_w| {
            const u = d.evalWidthUtility(S, qmat[0..S], cand_w, any_sampled);
            if (u >= best_u * step_up_thresh) {
                best_w = cand_w;
                best_u = u;
            }
        }
        d.last_round_width = best_w;
        if (best_w < d.diag_w_picks.len) d.diag_w_picks[best_w] += 1;
        if (best_w == wide) d.diag_wide_picks += 1 else d.diag_narrow_picks += 1;
        return best_w;
    }

    fn evalWidthUtility(d: *const Depth, S: usize, qmat: []const [5]f64, width: u32, is_sampled: bool) f64 {
        const eff_j: usize = if (d.set.emit_j > 0 and d.set.emit_j < width)
            d.set.emit_j
        else if (d.set.ds_compact and is_sampled and width == 3 and S >= 3)
            2
        else
            width;
        const top = @min(eff_j, d.set.cap);
        const host = if (d.set.joint == 2) d.set.host_ms else 0.0;
        const d_ms = d.costs.draftMsForWidth(S, width);
        const allow_skip = d.set.skip and (S == 1 or d.set.joint == 2);
        var gains_buf: [80]f64 = undefined;
        var ng: usize = 0;
        var base_r: usize = S;
        var exp_tok: f64 = @floatFromInt(S); // 1 base token per slot
        for (0..S) |s| {
            var surv: f64 = 1.0;
            for (0..top) |j| {
                surv *= qmat[s][j];
                if (!allow_skip and j == 0) {
                    // Enforce per-slot least=1 when skip is off.
                    exp_tok += surv;
                    base_r += 1;
                } else if (ng < gains_buf.len) {
                    gains_buf[ng] = surv;
                    ng += 1;
                }
            }
        }
        std.mem.sort(f64, gains_buf[0..ng], {}, std.sort.desc(f64));
        const max_r: usize = @intCast(@min(d.set.max_rows, 16));
        var best_u: f64 = 0.0;
        for (0..ng + 1) |m| {
            if (m > 0) exp_tok += gains_buf[m - 1];
            const total_r = base_r + m;
            if (total_r > max_r) break;
            const v_ms = d.costs.verifyMsFor(S, @intCast(total_r), is_sampled);
            const u = exp_tok / @max(d_ms + v_ms + host, 1e-6);
            if (u > best_u) best_u = u;
        }
        return best_u;
    }

    /// The open round's commits -> one (tokens, modelled ms) of the aggregate rate by its windows.
    fn close(d: *Depth) void {
        if (d.acc.items.len == 0) return;
        var tokens: f64 = 0.0;
        var rows: u64 = 0;
        var drafted = false;
        var wide = false;
        var draft_width: u32 = 0;
        var sampled = false;
        for (d.acc.items) |a| {
            tokens += a.tokens;
            rows += a.rows;
            drafted = drafted or a.drafted;
            wide = wide or a.draft_wide;
            if (a.draft_width > draft_width) draft_width = a.draft_width;
            sampled = sampled or a.sampled;
        }
        const n = d.acc.items.len;
        const round_ms = if (draft_width > 0)
            d.roundMsWidthRegime(rows, n, drafted, draft_width, sampled)
        else
            d.roundMsRegime(rows, n, drafted, wide, sampled);
        if (drafted or d.set.adapt_bypass_streams == 0) {
            d.agg[@min(n, costs_rows)].push(.{ .tokens = tokens, .ms = round_ms });
        }
        if (d.set.diag) {
            d.diag_rounds += 1;
            d.diag_rows[@min(rows, 16)] += 1;
            if (d.diag_rounds % 250 == 0) d.logDiag();
        }
        if (d.set.adapt_bypass_streams > 0 and n >= d.set.adapt_bypass_streams) {
            const bare_r = d.bareRate(n);
            if (d.bypass_on) {
                d.bypass_rounds += 1;
                d.bypass_total_rounds += 1;
                if (d.bypass_rounds >= 24) {
                    d.bypass_on = false;
                    d.bypass_rounds = 0;
                    d.bypass_probe_left = 4;
                    d.bypass_probe_tokens = 0.0;
                    d.bypass_probe_ms = 0.0;
                    d.bypass_low_streak = 0;
                }
            } else if (drafted) {
                const ring = d.agg[@min(n, costs_rows)];
                if (d.bypass_probe_left > 0) {
                    d.bypass_probe_tokens += tokens;
                    d.bypass_probe_ms += round_ms;
                    d.bypass_probe_left -= 1;
                    if (d.bypass_probe_left == 0 and d.bypass_probe_ms > 0.0) {
                        if (d.bypass_probe_tokens / d.bypass_probe_ms < bare_r * 1.01) {
                            d.bypass_on = true;
                            d.bypass_rounds = 0;
                        }
                    }
                } else if (ring.len >= 6) {
                    const s = ring.sums();
                    if (s.tokens / s.ms < bare_r * 0.99) {
                        d.bypass_low_streak += 1;
                        if (d.bypass_low_streak >= 2) {
                            d.bypass_on = true;
                            d.bypass_rounds = 0;
                            d.bypass_low_streak = 0;
                        }
                    } else {
                        d.bypass_low_streak = 0;
                    }
                }
            }
        } else if (d.set.adapt_bypass_streams > 0 and n < d.set.adapt_bypass_streams) {
            d.bypass_on = false;
            d.bypass_low_streak = 0;
            d.bypass_probe_left = 0;
            d.bypass_probe_tokens = 0.0;
            d.bypass_probe_ms = 0.0;
        }
        d.acc.clearRetainingCapacity();
    }

    pub fn logDiag(d: *const Depth) void {
        const sc = d.calForConst(true);
        std.log.scoped(.dsv41).info(
            "dsv41 diag ({d} rnds, bypass={d}, wide={d}, narrow={d}, z0={d}): rows[1..12]=[{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}] 13+={d} | mfac=[{d:.2},{d:.2},{d:.2},{d:.2}]",
            .{
                d.diag_rounds, d.bypass_total_rounds, d.diag_wide_picks, d.diag_narrow_picks, d.diag_zero_depth,
                d.diag_rows[1], d.diag_rows[2], d.diag_rows[3], d.diag_rows[4],
                d.diag_rows[5], d.diag_rows[6], d.diag_rows[7], d.diag_rows[8],
                d.diag_rows[9], d.diag_rows[10], d.diag_rows[11], d.diag_rows[12],
                d.diag_rows[13] + d.diag_rows[14] + d.diag_rows[15] + d.diag_rows[16],
                sc.marginFactor(0, 0.1), sc.marginFactor(0, 0.8), sc.marginFactor(0, 1.8), sc.marginFactor(0, 3.0),
            },
        );
    }

    /// The aggregate rate of a round of `windows` windows, else two tokens a drafting window.
    pub fn jointRate(d: *const Depth, windows: usize) f64 {
        return d.jointRateFor(windows, false);
    }

    /// Regime-aware aggregate rate (passes `is_sampled` to cold fallback pricing).
    pub fn jointRateFor(d: *const Depth, windows: usize, is_sampled: bool) f64 {
        const r = d.agg[@min(windows, costs_rows)];
        if (r.len > 0) {
            const s = r.sums();
            return s.tokens / s.ms;
        }
        const n: u64 = @max(1, windows);
        return 2.0 * @as(f64, @floatFromInt(n)) / d.roundMsRegime(2 * n, n, true, d.set.narrow_width == 0 and n <= 3, is_sampled);
    }

    /// The slot's recent tokens a round, null before its first commit.
    pub fn tpr(d: *Depth, slot: u32) !?f64 {
        const st = try d.state(slot);
        if (st.rounds.len == 0) return null;
        return st.rounds.sums().tokens / @as(f64, @floatFromInt(st.rounds.len));
    }

    pub const Ask = struct { slot: u32, conf: []const f64, margin: []const f64 = &.{}, tokens: []const u32 = &.{}, most: usize, first: ?u32 = null, position: u64 = std.math.maxInt(u64), sampled: bool = false };

    fn eligible(d: *Depth, a: Ask) !bool {
        const st = try d.state(a.slot);
        return a.position <= 4096 and st.rounds.len >= 4 and (try d.tpr(a.slot)).? >= 3.0;
    }

    fn ctxBucket(pos: u64, bucket: u64) u64 {
        if (bucket == 2048) {
            if (pos < 512) return 0;
            if (pos < 1024) return 1;
            return 2 + pos / bucket;
        }
        return pos / bucket;
    }

    fn expandable(d: *Depth, a: Ask, k: usize) !bool {
        const top = @min(@min(@min(a.most, a.conf.len), d.set.cap), slot_rows - 1);
        // Keep context graph keys stable (including 512/1024 short-context sub-buckets for bucket=2048).
        return top > k and d.set.context_bucket > 0 and a.position + top < 16 * d.set.context_bucket and
            ctxBucket(a.position + k, d.set.context_bucket) == ctxBucket(a.position + top, d.set.context_bucket) and try d.eligible(a);
    }

    /// Keep every old depth as a floor. Prose/cold slots are frozen; any long-context ask preserves the whole round.
    fn expand(d: *Depth, asks: []const Ask, others: u64, other_windows: usize, ks: []usize) !void {
        if (!d.set.code_accept or d.set.mode != .cost or d.set.joint == 2 or others != 0 or asks.len < 2) return;
        for (asks) |a| if (a.position > 4096) return;
        var baseline_rows: u64 = 0;
        for (ks) |k| baseline_rows += 1 + k;
        const bucket: u64 = blk: {
            // Consolidated with rowtab.buckets (0063): never enlarge the existing graph or turn one forward into two.
            for (@import("../rowtab.zig").buckets) |rb| {
                const r: u64 = rb;
                if (r >= baseline_rows and r <= d.forward_rows) break :blk r;
            }
            return;
        };
        if (baseline_rows >= @min(d.set.max_rows, bucket)) return;
        var any = false;
        for (asks, ks) |a, k| any = any or try d.expandable(a, k);
        if (!any) return; // cold/prose/full windows allocate no policy scratch
        const slots = try d.gpa.alloc(joint.Slot, asks.len);
        defer d.gpa.free(slots);
        const qs = try d.gpa.alloc([slot_rows]f64, asks.len);
        defer d.gpa.free(qs);
        for (asks, ks, slots, qs) |a, k, *s, *q| {
            const top_available = @min(@min(@min(a.most, a.conf.len), d.set.cap), slot_rows - 1);
            const active = try d.expandable(a, k);
            const top = if (active) top_available else k;
            const cal = d.calForConst(a.sampled);
            for (a.conf[0..top], q[0..top], 0..) |p, *out, j| {
                const m: f64 = if (a.sampled and j < a.margin.len) a.margin[j] else -1.0;
                out.* = cal.qWithMargin(j, p, m);
            }
            s.* = .{ .qs = q[0..top], .least = k, .top = top };
        }
        const n = asks.len + other_windows;
        var any_sampled = false;
        for (asks) |a| any_sampled = any_sampled or a.sampled;
        const fixed = d.costs.draftMs(n, d.set.narrow_width == 0);
        const added = try joint.expandWindows(d.gpa, slots, others, n, any_sampled, d.costs, fixed, @min(d.set.max_rows, bucket), bucket, ks);
        if (added == 0) return;
        d.expanded_rounds += 1;
        d.expanded_rows += added;
        for (asks, ks) |a, k| (try d.state(a.slot)).useWithMargin(a.conf[0..k], if (a.sampled) a.margin else &.{});
    }

    /// Every DSpark slot's k of one round, together; `others`: rows of the round's other windows. Writes `ks`.
    pub fn chooseJoint(d: *Depth, asks: []const Ask, others: u64, other_windows: usize, alone_in: ?bool, ks: []usize) !void {
        d.close();
        const alone = (alone_in orelse (asks.len == 1 and other_windows == 0)) and asks.len == 1 and other_windows == 0;
        if (d.set.joint == 0 or d.set.mode == .static or alone or asks.len + other_windows <= 1) {
            for (asks, ks) |a, *k| k.* = try d.chooseForTokens(a.slot, a.conf, a.margin, a.tokens, a.most, alone, a.first, a.sampled);
            // Exact-row single windows have no paid padding to spend.
            return;
        }
        const two = d.set.joint == 2;
        const qbuf = try d.gpa.alloc([slot_rows]f64, asks.len);
        defer d.gpa.free(qbuf);
        const slots = try d.gpa.alloc(joint.Slot, asks.len);
        defer d.gpa.free(slots);
        const tops = try d.gpa.alloc(usize, asks.len);
        defer d.gpa.free(tops);
        var any_sampled = false;
        for (asks, qbuf, slots, tops) |a, *qb, *s, *t| {
            t.* = @min(@min(@min(a.most, a.conf.len), d.set.cap), slot_rows - 1);
            const st = try d.state(a.slot);
            st.first = null;
            st.q1 = null;
            st.ms = null;
            st.sampled = a.sampled;
            any_sampled = any_sampled or a.sampled;
            const cal = d.calForConst(a.sampled);
            for (a.conf[0..t.*], qb[0..t.*], 0..) |p, *q, j| {
                const m: f64 = if (a.sampled and j < a.margin.len) a.margin[j] else -1.0;
                q.* = cal.qWithMargin(j, p, m);
            }
            st.noteQs(qb[0..t.*]);
            st.q1 = if (t.* > 0) qb[0] else null;
            s.* = .{ .qs = qb[0..t.*], .least = if (t.* == 0 or (two and d.set.skip and a.first != null)) 0 else 1, .top = t.* };
        }
        const r = d.jointRateFor(asks.len + other_windows, any_sampled);
        if (two) {
            const tp = try d.gpa.alloc(?f64, asks.len);
            defer d.gpa.free(tp);
            const w = try d.gpa.alloc(f64, asks.len);
            defer d.gpa.free(w);
            for (asks, tp) |a, *x| x.* = try d.tpr(a.slot);
            joint.weights(tp, d.set.fair, w);
            for (slots, w) |*s, x| s.weight = x;
        }
        _ = try joint.allocateWindows(d.gpa, slots, others, asks.len + other_windows, any_sampled, d.costs, r, d.set.max_rows, ks);
        try d.expand(asks, others, other_windows, ks);
        var rows: u64 = others;
        var drafts: u64 = 0;
        var zero: u64 = 0;
        for (asks, ks, tops) |a, k, t| {
            const st = try d.state(a.slot);
            st.useWithMargin(a.conf[0..k], if (a.sampled) a.margin else &.{});
            st.drafted = t > 0;
            st.draft_width = if (d.last_round_width > 0) d.last_round_width else @intCast(@min(a.conf.len, 5));
            st.draft_wide = (d.set.narrow_width == 0 or st.draft_width > d.set.narrow_width);
            if (k < t) {
                const next_tok: ?u32 = if (k < a.tokens.len) a.tokens[k] else if (k == 0) a.first else null;
                if (next_tok) |tok| {
                    st.first = .{ .pos = k, .token = tok, .p = a.conf[k], .m = if (a.sampled and k < a.margin.len) a.margin[k] else -1.0 };
                }
            }
            if (k == 0 and t > 0) {
                zero += 1;
                d.diag_zero_depth += 1;
            }
            rows += 1 + k;
            drafts += k;
        }
        d.stats.joint[0] += 1;
        d.stats.joint[1] += rows;
        d.stats.joint[2] += drafts;
        d.stats.joint[3] += zero;
    }

    pub const TreeChoice = struct { k: usize, lens: [3]usize = @splat(0) };

    /// choose with first-position siblings (`sibs`: their calibrated chances); `dup`: tree.plan's duplicate pricing.
    pub fn chooseTree(d: *Depth, slot: u32, conf: []const f64, most: usize, sibs: []const f64, alone: bool, first: ?u32, dup: tree.Dup, sib_rows: usize) !TreeChoice {
        return d.chooseTreeFor(slot, conf, most, sibs, alone, first, dup, sib_rows, false);
    }

    /// `chooseTree` parameterized by whether the slot's sampling regime is stochastic (T>0).
    pub fn chooseTreeFor(d: *Depth, slot: u32, conf: []const f64, most: usize, sibs: []const f64, alone: bool, first: ?u32, dup: tree.Dup, sib_rows: usize, is_sampled: bool) !TreeChoice {
        const top = @min(@min(most, conf.len), d.set.cap);
        if (top == 0 or d.set.mode == .static or sibs.len == 0) return .{ .k = try d.chooseFor(slot, conf, most, alone, first, is_sampled) };
        const st = try d.state(slot);
        st.first = null;
        st.q1 = null;
        st.ms = null;
        st.sampled = is_sampled;
        const cal = d.calForConst(is_sampled);
        var qs: [slot_rows]f64 = undefined;
        for (conf[0..top], qs[0..top], 0..) |p, *q, j| q.* = cal.q(j, p);
        const lo = d.least(alone, first);
        const p = tree.plan(qs[0..top], sibs, qs[1..top], d.costs.verify, try d.rate(slot), lo, dup, @min(sib_rows, top), slot_rows);
        var out: TreeChoice = .{ .k = @max(lo, @min(p.k, top)), .lens = p.lens };
        st.q1 = qs[0];
        if (out.k == 0) {
            st.first = .{ .token = first.?, .p = conf[0] };
            out.lens = @splat(0);
        }
        if (out.lens[0] + out.lens[1] + out.lens[2] > 0) st.ms = p.ms + d.costs.draft;
        st.use(conf[0..out.k]);
        st.drafted = true;
        return out;
    }

    /// The slot's last window had `rows` rows (its main chain's) and committed `keep`; `tokens`: a tree round's.
    pub fn record(d: *Depth, slot: u32, rows: usize, keep: usize, tokens: ?usize) !void {
        for (d.acc.items) |a| if (a.slot == slot) {
            d.close();
            break;
        };
        const st = try d.state(slot);
        const got: f64 = @floatFromInt(tokens orelse keep);
        try d.acc.append(d.gpa, .{ .slot = slot, .tokens = got, .rows = rows, .drafted = st.drafted, .draft_wide = st.draft_wide, .draft_width = st.draft_width, .sampled = st.sampled });
        if (st.drafted) {
            const ul = @min(st.used_len, rows -| 1);
            const used = st.used[0..ul];
            const used_m = st.used_margin[0..ul];
            d.calFor(st.sampled).recordWithMargin(used, used_m, keep);
            d.stats.rounds += 1;
            if (st.first == null or st.first.?.pos > 0) d.stats.add(st.q1, used.len, keep, if (used.len > 0) keep > 1 else null);
        } else {
            st.first = null; // bypassed or undrafted round: no counterfactual observation
        }
        if (tokens != null) st.first = null; // tree rounds: keep counterfactual strictly on plain main chains
        const d_ms = if (!st.drafted) 0.0 else if (st.draft_width >= 1 and st.draft_width <= 5) d.costs.draftMsForWidth(1, st.draft_width) else d.costs.draftMs(1, st.draft_wide);
        var ms = d.costs.verifyMsFor(1, @intCast(rows), st.sampled) + d_ms;
        if (st.ms) |m| ms = m;
        st.rounds.push(.{ .tokens = got, .ms = ms });
        st.used_len = 0;
        st.drafted = false;
        st.draft_wide = false;
        st.draft_width = 0;
        st.ms = null;
        st.rows = rows;
        st.keep = keep;
    }

    /// After record: on an exact full-prefix accept (rows == keep == k + 1), the target bonus teaches omitted draft k.
    pub fn bonus(d: *Depth, slot: u32, token: u32) void {
        if (slot >= d.slots.items.len) return;
        const st = &(d.slots.items[slot] orelse return);
        const f = st.first orelse return;
        st.first = null;
        if (st.rows != f.pos + 1 or st.keep != f.pos + 1) return;
        const kept = token == f.token;
        d.calFor(st.sampled).recordAt(f.pos, f.p, f.m, kept);
        if (f.pos == 0) {
            d.stats.zero += 1;
            d.stats.add(st.q1, 0, 1, kept);
        }
    }
};

test "a lone window skips a weak first draft and keeps a strong chain" {
    const gpa = std.testing.allocator;
    var verify: [16]f64 = undefined;
    for (&verify, 0..) |*v, r| v.* = 21.4 + 4.6 * @as(f64, @floatFromInt(r));
    var d = try Depth.init(gpa, .{ .verify = &verify, .draft = 3.52, .slot = 0.65 }, 5, .{});
    defer d.deinit();
    try std.testing.expectEqual(@as(usize, 0), try d.choose(0, &.{ 0.05, 0.05, 0.05, 0.05, 0.05 }, 5, true, 7));
    try d.record(0, 1, 1, null);
    d.bonus(0, 7); // the skipped draft would have been kept
    try std.testing.expect(d.cal.kept[0] == 1.0 and d.stats.zero == 1);
    try std.testing.expectEqual(@as(usize, 1), try d.choose(0, &.{ 0.05, 0.05, 0.05, 0.05, 0.05 }, 5, false, 7));
    try std.testing.expectEqual(@as(usize, 5), try d.choose(1, &.{ 0.99, 0.99, 0.99, 0.99, 0.99 }, 5, true, 7));
}

test "high acceptance fills paid padding and preserves cold, prose, context and forward limits" {
    const gpa = std.testing.allocator;
    var verify: [64]f64 = undefined;
    for (&verify, 0..) |*v, i| v.* = 20 + 3 * @as(f64, @floatFromInt(i));
    const asks = [_]Depth.Ask{
        .{ .slot = 0, .conf = &.{ 0.95, 0.95, 0.95, 0.95, 0.95 }, .most = 5, .position = 100 },
        .{ .slot = 1, .conf = &.{ 0.95, 0.95, 0.95, 0.95, 0.95 }, .most = 5, .position = 100 },
        .{ .slot = 2, .conf = &.{ 0.95, 0.95, 0.95, 0.95, 0.95 }, .most = 5, .position = 100 },
        .{ .slot = 3, .conf = &.{ 0.95, 0.95, 0.95, 0.95, 0.95 }, .most = 5, .position = 100 },
    };
    for (0..7) |case| {
        var d = try Depth.init(gpa, .{ .verify = &verify, .draft = 4 }, 5, .{ .code_accept = true });
        defer d.deinit();
        d.forward_rows = if (case == 1) 16 else 64;
        if (case == 2) d.set.max_rows = 20;
        var input = asks;
        if (case == 3) input[0].position = 4097;
        if (case == 4) for (&input) |*a| {
            a.position = 2043;
        };
        for (0..4) |slot| {
            const st = try d.state(@intCast(slot));
            for (0..(if (case == 5) @as(usize, 3) else 4)) |_| st.rounds.push(.{ .tokens = if (case == 6) 2 else 4, .ms = 40 });
        }
        var ks = [_]usize{ 4, 3, 3, 3 }; // 17 real rows, already paying for a 24-row graph
        try d.expand(&input, 0, 0, &ks);
        var rows: usize = 4;
        for (ks) |k| rows += k;
        if (case == 0) {
            try std.testing.expectEqualSlices(usize, &.{ 5, 5, 5, 5 }, &ks);
            try std.testing.expectEqual(@as(u64, 7), d.expanded_rows);
        } else if (case == 2) {
            try std.testing.expectEqual(@as(usize, 20), rows);
        } else {
            try std.testing.expectEqualSlices(usize, &.{ 4, 3, 3, 3 }, &ks);
            try std.testing.expectEqual(@as(u64, 0), d.expanded_rounds);
        }
    }
}

test "sampled_cal isolates T=0 and T>0 calibration while preserving single-bucket default" {
    const gpa = std.testing.allocator;
    var verify: [16]f64 = undefined;
    for (&verify, 0..) |*v, r| v.* = 21.8 + 4.1 * @as(f64, @floatFromInt(r));
    var d = try Depth.init(gpa, .{ .verify = &verify, .draft = 3.2, .slot = 0.65 }, 5, .{ .sampled_cal = true });
    defer d.deinit();
    const conf = [_]f64{ 0.55, 0.55, 0.55, 0.55, 0.55 };
    for (0..30) |_| {
        const kg = try d.chooseFor(0, &conf, 5, true, 1, false);
        try d.record(0, 1 + kg, 1 + kg, null); // greedy keeps all drafts
        const ks = try d.chooseFor(1, &conf, 5, true, 1, true);
        try d.record(1, 1 + ks, 1, null); // sampled rejects drafts
        if (ks == 0) d.bonus(1, 99);
    }
    try std.testing.expect(d.calForConst(false).factor(0) > 1.3);
    try std.testing.expect(d.calForConst(true).factor(0) < 0.6);
    var single = try Depth.init(gpa, .{ .verify = &verify, .draft = 3.2, .slot = 0.65 }, 5, .{});
    defer single.deinit();
    try std.testing.expect(single.sampled_cal == null);
    try std.testing.expectEqual(single.calForConst(false), single.calForConst(true));
}

test "generalized bonus counterfactual teaches omitted pos k>=1 only on full-prefix accept" {
    const gpa = std.testing.allocator;
    var verify: [16]f64 = undefined;
    for (&verify, 0..) |*v, r| v.* = 24.5 + 5.0 * @as(f64, @floatFromInt(r));
    var d = try Depth.init(gpa, .{ .verify = &verify, .draft = 4.1, .slot = 1.0 }, 5, .{ .sampled_cal = true });
    defer d.deinit();
    const toks = [_]u32{ 10, 20, 30, 40, 50 };
    const conf = [_]f64{ 0.90, 0.10, 0.05, 0.05, 0.05 };
    const marg = [_]f64{ 3.0, 0.8, 0.2, 0.2, 0.2 };
    // Choose k=1: draft 0 verified, draft 1 omitted -> snapshot pos=1 token=20
    const k = try d.chooseForTokens(0, &conf, &marg, &toks, 5, true, toks[0], true);
    try std.testing.expectEqual(@as(usize, 1), k);
    // Full-prefix accept (rows=2, keep=2): bonus == 20 teaches pos=1 as hit!
    try d.record(0, 2, 2, null);
    d.bonus(0, 20);
    try std.testing.expect(d.calForConst(true).kept[1] == 1.0);
    try std.testing.expect(d.calForConst(true).prob[1] == 0.10);
    // Partial accept (rows=2, keep=1): bonus must NOT teach pos=1!
    _ = try d.chooseForTokens(0, &conf, &marg, &toks, 5, true, toks[0], true);
    try d.record(0, 2, 1, null);
    d.bonus(0, 999);
    try std.testing.expect(d.calForConst(true).kept[1] == 1.0);
    try std.testing.expect(d.calForConst(true).prob[1] == 0.10);
}
