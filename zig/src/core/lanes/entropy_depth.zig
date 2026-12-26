//! Strictly exact speculative draft-depth governor driven by target entropy and decision-fork concentration.
const std = @import("std");
const depth = @import("depth.zig");
const logprob = @import("logprob.zig");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const win = @import("windows.zig");

/// Instantaneous concentration regime classified by the governor on each verified target step.
pub const Regime = enum(u8) {
    neutral,
    calm,
    bimodal_fork,
    high_entropy,
    fail_closed,
};

/// Tunable thresholds and hysteresis bounds for deterministic proposal-depth governance.
pub const Policy = struct {
    stretch_entropy_bits: f32 = 0.45,
    throttle_entropy_bits: f32 = 1.35,
    stretch_margin: f32 = 0.70,
    fork_margin: f32 = 0.15,
    fork_second_min: f32 = 0.25,
    stretch_streak: u8 = 2,
    recover_streak: u8 = 3,
    neutral_cooldown: u8 = 3,
    ema_alpha: f32 = 0.50,

    pub fn isValid(p: Policy) bool {
        if (!std.math.isFinite(p.stretch_entropy_bits) or p.stretch_entropy_bits < 0.0) return false;
        if (!std.math.isFinite(p.throttle_entropy_bits) or p.throttle_entropy_bits <= p.stretch_entropy_bits) {
            return false;
        }
        if (!std.math.isFinite(p.stretch_margin) or p.stretch_margin < 0.0 or p.stretch_margin > 1.0) return false;
        if (!std.math.isFinite(p.fork_margin) or p.fork_margin < 0.0 or p.fork_margin > 1.0) return false;
        if (!std.math.isFinite(p.fork_second_min) or p.fork_second_min <= 0.0 or p.fork_second_min > 0.5) return false;
        if (!std.math.isFinite(p.ema_alpha) or p.ema_alpha <= 0.0 or p.ema_alpha > 1.0) return false;
        return true;
    }
};

/// Concentration summary extracted from already-computed target probabilities or logits without extra forwards.
pub const Signal = struct {
    top1: f32 = 0.0,
    top2: f32 = 0.0,
    margin: f32 = 0.0,
    entropy_bits: f32 = 0.0,
    valid: bool = false,

    pub fn invalid() Signal {
        return .{};
    }

    pub fn isBimodalFork(s: Signal, p: Policy) bool {
        return s.valid and s.top2 >= p.fork_second_min and s.margin <= p.fork_margin;
    }

    /// Build a concentration signal from top-k or full target probabilities; degenerate inputs fail closed.
    pub fn fromTopProbs(probs: []const f32) Signal {
        if (probs.len == 0) return invalid();
        var top: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 };
        var filled: usize = 0;
        var total: f64 = 0.0;
        for (probs) |raw| {
            if (!std.math.isFinite(raw) or raw < 0.0 or raw > 1.0001) return invalid();
            const p: f64 = @min(@as(f64, raw), 1.0);
            total += p;
            if (filled < 4 or p > top[3]) {
                var at = @min(filled, 3);
                while (at > 0 and p > top[at - 1]) : (at -= 1) {
                    top[at] = top[at - 1];
                }
                top[at] = p;
                if (filled < 4) filled += 1;
            }
        }
        if (!std.math.isFinite(total) or total <= 1e-6 or total > 1.001) return invalid();

        var sum_top: f64 = 0.0;
        var entropy: f64 = 0.0;
        for (0..filled) |i| {
            const p = top[i];
            sum_top += p;
            if (p > 0.0) entropy -= p * std.math.log2(p);
        }
        const tail = @max(0.0, 1.0 - sum_top);
        const last = top[filled - 1];
        if (tail > 1e-9) {
            const bound = if (last > 0.0) @min(tail, last) else tail;
            if (bound > 0.0) entropy -= tail * std.math.log2(bound);
        }
        if (!std.math.isFinite(entropy) or entropy < 0.0) return invalid();

        const top1 = top[0];
        const top2 = if (probs.len >= 2) top[1] else @min(top1, tail);
        const margin = @max(0.0, top1 - top2);
        return .{
            .top1 = @floatCast(top1),
            .top2 = @floatCast(top2),
            .margin = @floatCast(margin),
            .entropy_bits = @floatCast(entropy),
            .valid = true,
        };
    }

    /// Extract a signal from a verified target logprob row; forced or non-finite rows fail closed.
    pub fn fromLogRow(row: logprob.Row) Signal {
        if (row.forced) return invalid();
        if (!std.math.isFinite(row.logprob) or row.logprob > 1e-4) return invalid();
        if (row.count >= 2) {
            const n = @min(@as(usize, row.count), 4);
            var probs: [4]f32 = undefined;
            for (0..n) |i| {
                const lp = row.logprobs[i];
                if (!std.math.isFinite(lp) or lp > 1e-4) return invalid();
                const clamped: f64 = @min(@as(f64, lp), 0.0);
                probs[i] = @floatCast(@exp(clamped));
            }
            return fromTopProbs(probs[0..n]);
        }
        const lp = if (row.count == 1) row.logprobs[0] else row.logprob;
        if (!std.math.isFinite(lp) or lp > 1e-4) return invalid();
        const p1: f32 = @floatCast(@exp(@min(@as(f64, lp), 0.0)));
        return fromTopProbs(&.{p1});
    }

    /// Extract a signal directly from target f32 logits (masked -inf entries allowed; NaN or +inf fails closed).
    pub fn fromLogits(logits: []const f32) Signal {
        if (logits.len == 0) return invalid();
        var top: [4]f64 = .{ -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64) };
        var filled: usize = 0;
        for (logits) |raw| {
            if (std.math.isNan(raw) or std.math.isPositiveInf(raw)) return invalid();
            if (std.math.isNegativeInf(raw)) continue;
            const x: f64 = raw;
            if (filled < 4 or x > top[3]) {
                var at = @min(filled, 3);
                while (at > 0 and x > top[at - 1]) : (at -= 1) {
                    top[at] = top[at - 1];
                }
                top[at] = x;
                if (filled < 4) filled += 1;
            }
        }
        if (filled == 0 or !std.math.isFinite(top[0])) return invalid();
        const max_logit = top[0];
        var sum_exp: f64 = 0.0;
        for (logits) |raw| {
            if (std.math.isNegativeInf(raw)) continue;
            sum_exp += @exp(@as(f64, raw) - max_logit);
        }
        if (!std.math.isFinite(sum_exp) or sum_exp <= 0.0) return invalid();
        var probs: [4]f32 = undefined;
        for (0..filled) |i| {
            probs[i] = @floatCast(@exp(top[i] - max_logit) / sum_exp);
        }
        return fromTopProbs(probs[0..filled]);
    }

    /// Extract a signal directly from target bf16 logits with identical finite and tie-breaking semantics.
    pub fn fromBf16Logits(logits: []const u16) Signal {
        if (logits.len == 0) return invalid();
        var top: [4]f64 = .{ -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64) };
        var filled: usize = 0;
        for (logits) |word| {
            const raw = bf16ToF32(word);
            if (std.math.isNan(raw) or std.math.isPositiveInf(raw)) return invalid();
            if (std.math.isNegativeInf(raw)) continue;
            const x: f64 = raw;
            if (filled < 4 or x > top[3]) {
                var at = @min(filled, 3);
                while (at > 0 and x > top[at - 1]) : (at -= 1) {
                    top[at] = top[at - 1];
                }
                top[at] = x;
                if (filled < 4) filled += 1;
            }
        }
        if (filled == 0 or !std.math.isFinite(top[0])) return invalid();
        const max_logit = top[0];
        var sum_exp: f64 = 0.0;
        for (logits) |word| {
            const raw = bf16ToF32(word);
            if (std.math.isNegativeInf(raw)) continue;
            sum_exp += @exp(@as(f64, raw) - max_logit);
        }
        if (!std.math.isFinite(sum_exp) or sum_exp <= 0.0) return invalid();
        var probs: [4]f32 = undefined;
        for (0..filled) |i| {
            probs[i] = @floatCast(@exp(top[i] - max_logit) / sum_exp);
        }
        return fromTopProbs(probs[0..filled]);
    }
};

fn bf16ToF32(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

/// Per-stream deterministic proposal-depth state machine; modulates draft depth K only (0-ULP exact target).
pub const Governor = struct {
    policy: Policy = .{},
    min_k: u32 = 1,
    max_k: u32 = 8,
    baseline_k: u32 = 2,
    current_k: u32 = 2,
    ema_entropy: f32 = 0.0,
    ema_initialized: bool = false,
    calm_streak: u8 = 0,
    neutral_streak: u8 = 0,
    in_recovery: bool = false,
    has_observed: bool = false,
    last_regime: Regime = .neutral,
    observations: u64 = 0,
    stretches: u64 = 0,
    fork_throttles: u64 = 0,
    entropy_throttles: u64 = 0,
    fail_closed_events: u64 = 0,

    pub fn init(min_k: u32, max_k: u32, baseline_k: u32, policy: Policy) Governor {
        const lo = @min(min_k, max_k);
        const hi = @max(min_k, max_k);
        const base = std.math.clamp(baseline_k, lo, hi);
        return .{
            .policy = policy,
            .min_k = lo,
            .max_k = hi,
            .baseline_k = base,
            .current_k = base,
        };
    }

    pub fn reset(g: *Governor) void {
        g.current_k = g.baseline_k;
        g.ema_entropy = 0.0;
        g.ema_initialized = false;
        g.calm_streak = 0;
        g.neutral_streak = 0;
        g.in_recovery = false;
        g.has_observed = false;
        g.last_regime = .neutral;
    }

    pub fn isThrottled(g: *const Governor) bool {
        return g.has_observed and (g.in_recovery or g.last_regime == .bimodal_fork or
            g.last_regime == .high_entropy or g.last_regime == .fail_closed);
    }

    fn failClosed(g: *Governor) u32 {
        g.current_k = g.min_k;
        g.calm_streak = 0;
        g.neutral_streak = 0;
        g.in_recovery = true;
        g.ema_initialized = false;
        g.ema_entropy = 0.0;
        g.last_regime = .fail_closed;
        g.fail_closed_events += 1;
        return g.current_k;
    }

    /// Update proposal depth K from one verified target signal with deterministic tie-breaking and hysteresis.
    pub fn observe(g: *Governor, sig: Signal) u32 {
        g.observations += 1;
        g.has_observed = true;
        const bad_sig = !sig.valid or !std.math.isFinite(sig.entropy_bits) or
            !std.math.isFinite(sig.margin) or !std.math.isFinite(sig.top1) or !std.math.isFinite(sig.top2);
        const bad_state = !g.policy.isValid() or (g.ema_initialized and !std.math.isFinite(g.ema_entropy));
        if (bad_sig or bad_state) return g.failClosed();

        const alpha = g.policy.ema_alpha;
        const next_ema = if (g.ema_initialized)
            alpha * sig.entropy_bits + (1.0 - alpha) * g.ema_entropy
        else
            sig.entropy_bits;
        if (!std.math.isFinite(next_ema) or next_ema < 0.0) return g.failClosed();
        g.ema_entropy = next_ema;
        g.ema_initialized = true;

        if (sig.isBimodalFork(g.policy)) {
            g.current_k = g.min_k;
            g.calm_streak = 0;
            g.neutral_streak = 0;
            g.in_recovery = true;
            g.last_regime = .bimodal_fork;
            g.fork_throttles += 1;
            return g.current_k;
        }

        if (sig.entropy_bits >= g.policy.throttle_entropy_bits) {
            g.current_k = g.min_k;
            g.calm_streak = 0;
            g.neutral_streak = 0;
            g.in_recovery = true;
            g.last_regime = .high_entropy;
            g.entropy_throttles += 1;
            return g.current_k;
        }

        if (sig.entropy_bits <= g.policy.stretch_entropy_bits and sig.margin >= g.policy.stretch_margin) {
            g.neutral_streak = 0;
            g.last_regime = .calm;
            g.calm_streak = g.calm_streak +| 1;
            const need: u8 = if (g.in_recovery)
                @max(@as(u8, 1), g.policy.recover_streak)
            else
                @max(@as(u8, 1), g.policy.stretch_streak);
            if (g.calm_streak >= need and g.ema_entropy <= g.policy.stretch_entropy_bits) {
                g.calm_streak = 0;
                g.in_recovery = false;
                if (g.current_k < g.max_k) {
                    g.current_k += 1;
                    g.stretches += 1;
                }
            }
            return g.current_k;
        }

        g.calm_streak = 0;
        g.last_regime = .neutral;
        const mid_entropy = 0.5 * (g.policy.stretch_entropy_bits + g.policy.throttle_entropy_bits);
        if (g.current_k > g.baseline_k and g.ema_entropy >= mid_entropy) {
            g.neutral_streak = g.neutral_streak +| 1;
            if (g.neutral_streak >= @max(@as(u8, 1), g.policy.neutral_cooldown)) {
                g.neutral_streak = 0;
                g.current_k -= 1;
            }
        } else {
            g.neutral_streak = 0;
        }
        return g.current_k;
    }

    pub fn governDepth(g: *const Governor, max_allowed: u32) u32 {
        const chosen = if (g.has_observed) g.current_k else g.baseline_k;
        return @min(chosen, max_allowed);
    }
};

fn isFixedLane(e: *const Engine) bool {
    return e.cfg.k.lane_depth > 0 or e.rule.k.lane_depth > 0;
}

fn streamCap(e: *const Engine, s: *Stream, ceiling: u32) u32 {
    const room = s.draftRoom();
    if (room <= 1) return 0;
    var cap = @min(ceiling, @min(e.rule.most_drafts, e.cfg.most_drafts));
    if (e.backend.vtable.draft_capacity) |f| cap = @min(cap, f(e.backend.ptr, s));
    return @intCast(@min(@as(i64, cap), room - 1));
}

const CopyTrack = struct {
    inner: depth.Probe,
    hit: bool = false,

    fn copy(ptr: *anyopaque, who: *const depth.Who) bool {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        self.hit = self.inner.copy(self.inner.ptr, who);
        return self.hit;
    }

    fn probe(self: *@This()) depth.Probe {
        return .{ .ptr = self, .copy = copy };
    }
};

/// Tracks ready-copy probe hits across a shared round without calling copyProposal twice.
pub const CopySet = struct {
    inner: depth.Probe,
    heads: []const usize,
    plans: []const win.Plan,
    hits: []bool,

    fn copy(ptr: *anyopaque, who: *const depth.Who) bool {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        const hit = self.inner.copy(self.inner.ptr, who);
        if (hit) if (who.stream) |sp| {
            for (self.heads, self.hits) |idx, *flag| {
                if (@as(*anyopaque, self.plans[idx].stream) == sp) {
                    flag.* = true;
                    break;
                }
            }
        };
        return hit;
    }

    pub fn probe(self: *@This()) depth.Probe {
        return .{ .ptr = self, .copy = copy };
    }
};

/// Returns true when entropy governance is active globally or on any head stream in the round.
pub fn anyActive(e: *const Engine, plans: []const win.Plan, heads: []const usize) bool {
    if (isFixedLane(e) or heads.len == 0) return false;
    if (e.cfg.k.entropy_depth) return true;
    for (heads) |i| if (plans[i].stream.entropy_gov != null) return true;
    return false;
}

fn ensureGovernor(e: *const Engine, s: *Stream, seed_k: u32) *Governor {
    if (s.entropy_gov == null) {
        const max_k = @max(@as(u32, 1), e.rule.most_drafts);
        const min_k = @min(@as(u32, 1), max_k);
        const base = std.math.clamp(seed_k, min_k, max_k);
        s.entropy_gov = Governor.init(min_k, max_k, base, .{});
    }
    return &s.entropy_gov.?;
}

/// Feed verified target logprob rows in token order into the stream's governor when enabled.
pub fn observeRows(e: *const Engine, s: *Stream, rows: []const logprob.Row) void {
    if (isFixedLane(e)) return;
    if ((!e.cfg.k.entropy_depth and s.entropy_gov == null) or rows.len == 0) return;
    const held_k: u32 = if (s.next) |h| h.count else 0;
    const seed_k: u32 = if (held_k > 0) held_k else if (s.depth) |st|
        if (st.last) |last| @intCast(@max(1, last)) else 2
    else
        2;
    const gov = ensureGovernor(e, s, seed_k);
    for (rows) |row| _ = gov.observe(Signal.fromLogRow(row));
}

/// Govern one stream's next head-draft depth within ceiling, backend capacity, most_drafts, and draftRoom - 1.
pub fn governCapped(e: *const Engine, s: *Stream, proposed: u32, ceiling: u32) u32 {
    if (!e.cfg.k.entropy_depth and s.entropy_gov == null) return proposed;
    if (isFixedLane(e)) return proposed;
    if (proposed == 0 or s.finished or s.force.items.len > 0) return proposed;
    const max_allowed = streamCap(e, s, ceiling);
    if (max_allowed == 0) return 0;
    const gov = ensureGovernor(e, s, proposed);
    if (!gov.has_observed) return @min(proposed, max_allowed);
    return gov.governDepth(max_allowed);
}

/// Govern one stream's next head-draft depth within backend capacity, most_drafts, and draftRoom - 1.
pub fn govern(e: *const Engine, s: *Stream, proposed: u32) u32 {
    return governCapped(e, s, proposed, e.rule.most_drafts);
}

/// Resolve headDepth and apply entropy governance without overriding a ready-copy cap or explicit budget.
pub fn governHead(e: *Engine, s: *Stream, who: *const depth.Who, budget: ?i64) !u32 {
    var track: CopyTrack = .{ .inner = win.probe(e) };
    const base: u32 = @intCast(try e.rule.headDepth(who, budget, track.probe()));
    if (budget != null) return base;
    const ceiling: u32 = if (track.hit) @as(u32, @intFromBool(!e.rule.k.copy_first)) else e.rule.most_drafts;
    return governCapped(e, s, base, ceiling);
}

/// Resolve opening draft depth and enforce shared_mtp_cap, copy_first, draft_capacity, and opening room.
pub fn governFirst(e: *Engine, s: *Stream, who: *const depth.Who, use_head: bool) !u32 {
    var track: CopyTrack = .{ .inner = win.probe(e) };
    const d = if (use_head) try e.rule.headDepth(who, null, track.probe()) else try e.rule.depth(who.*);
    const capped = e.cfg.shared_mtp_cap > 0 and e.cfg.k.lane_depth == 0 and e.live.items.len > 0;
    const base: u32 = @intCast(if (capped) @min(d, e.cfg.shared_mtp_cap) else d);
    var ceiling: u32 = @intCast(@min(@as(i64, std.math.maxInt(u32)), @max(@as(i64, 0), who.draft_room - 1)));
    if (capped) ceiling = @min(ceiling, e.cfg.shared_mtp_cap);
    if (track.hit) ceiling = @min(ceiling, @as(u32, @intFromBool(!e.rule.k.copy_first)));
    return governCapped(e, s, base, ceiling);
}

/// Apply entropy governance across a shared round's drafting streams without exceeding batch_rows or caps.
pub fn applyShared(e: *const Engine, plans: []const win.Plan, heads: []const usize, budgets: []i64) void {
    applySharedWithCopies(e, plans, heads, budgets, &.{});
}

/// Shared-round governance with optional per-head copy-ahead flags from budgetsForAt.
pub fn applySharedWithCopies(
    e: *const Engine,
    plans: []const win.Plan,
    heads: []const usize,
    budgets: []i64,
    copy_ahead: []const bool,
) void {
    if (!anyActive(e, plans, heads)) return;

    const batch_rows: u32 = @min(e.cfg.batch_rows, e.rule.batch_rows);
    var used_rows: u64 = 0;
    for (plans) |p| {
        const s = p.stream;
        if (s.finished or s.paused) continue;
        used_rows += 1;
        if (s.force.items.len > 0 and s.drafts) {
            used_rows += @min(@as(usize, e.cfg.base_width -| 1), s.force.items.len);
        }
    }
    var drafting: usize = 0;
    for (budgets) |d| {
        if (d > 0) drafting += 1;
        used_rows += @intCast(@max(0, d));
    }

    var shared_max = @min(e.rule.most_drafts, e.cfg.most_drafts);
    if (e.rule.shared_cap > 0) shared_max = @min(shared_max, e.rule.shared_cap);
    if (e.cfg.shared_mtp_cap > 0) shared_max = @min(shared_max, e.cfg.shared_mtp_cap);
    if (e.cfg.shared_drafts > 0) shared_max = @min(shared_max, e.cfg.shared_drafts);
    if (e.cfg.pair_drafts > 0 and drafting == 2) shared_max = @min(shared_max, e.cfg.pair_drafts);

    for (heads, budgets, 0..) |i, *d, h| {
        if (d.* <= 0) continue;
        const s = plans[i].stream;
        if (s.finished or s.paused or s.force.items.len > 0) continue;
        var ceiling = shared_max;
        if (h < copy_ahead.len and copy_ahead[h]) ceiling = @min(ceiling, @as(u32, @intFromBool(!e.rule.k.copy_first)));
        const cap = streamCap(e, s, ceiling);
        const cur: u32 = @intCast(d.*);
        const gov: *const Governor = if (e.cfg.k.entropy_depth) ensureGovernor(e, s, cur) else if (s.entropy_gov) |*g| g else continue;
        const want = if (gov.has_observed) gov.governDepth(cap) else @min(cur, cap);
        if (want < cur) {
            used_rows -= cur - want;
            d.* = @intCast(want);
            if (want == 0) drafting -= 1;
        }
    }

    var grow_max = shared_max;
    if (e.cfg.pair_drafts > 0 and drafting == 2) grow_max = @min(grow_max, e.cfg.pair_drafts);
    const granted = e.cfg.granted_depth or e.rule.granted_depth;
    if (granted and drafting > 0) {
        const pass_cap: u32 = @intCast(@max(@as(u64, 1), @as(u64, batch_rows) / @as(u64, drafting)));
        grow_max = @min(grow_max, pass_cap);
    }

    for (heads, budgets, 0..) |i, *d, h| {
        if (d.* <= 0 or used_rows >= batch_rows) continue;
        const s = plans[i].stream;
        if (s.finished or s.paused or s.force.items.len > 0) continue;
        var ceiling = grow_max;
        if (h < copy_ahead.len and copy_ahead[h]) ceiling = @min(ceiling, @as(u32, @intFromBool(!e.rule.k.copy_first)));
        const cap = streamCap(e, s, ceiling);
        const gov = s.entropy_gov orelse continue;
        if (!gov.has_observed) continue;
        const want = gov.governDepth(cap);
        const cur: u32 = @intCast(d.*);
        if (want > cur) {
            const free_rows: u32 = @intCast(batch_rows - used_rows);
            const grow = @min(want - cur, free_rows);
            d.* = @intCast(cur + grow);
            used_rows += grow;
        }
    }

    @import("shared_drafts.zig").pairCap(e.cfg.pair_drafts, budgets);
    if (granted) depth.Rule.capPass(budgets, batch_rows);
}
