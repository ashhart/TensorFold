//! Pure-integer adaptive speculative strategy arbiter with zero output drift and strict session isolation.

const std = @import("std");

/// Advisory speculative decoding strategy for a decode round.
pub const Strategy = enum(u8) {
    off = 0,
    suffix_copy = 1,
    mtp = 2,
    dflash2 = 3,
    hybrid_copy_then_draft = 4,

    pub fn index(self: Strategy) usize {
        return @backingInt(self);
    }

    pub fn isSpeculative(self: Strategy) bool {
        return self != .off;
    }
};

pub const strategy_count: usize = 5;

const spec_order = [_]Strategy{ .hybrid_copy_then_draft, .dflash2, .mtp, .suffix_copy };

/// Drafter hardware and model capabilities available to the serving engine.
pub const Capabilities = struct {
    suffix_copy: bool = true,
    mtp: bool = false,
    dflash2: bool = false,
    hybrid_copy_then_draft: bool = false,
    suffix_copy_greedy_only: bool = false,
    mtp_greedy_only: bool = false,
    dflash2_greedy_only: bool = false,
    hybrid_greedy_only: bool = false,
    max_depth_suffix: u16 = 16,
    max_depth_mtp: u16 = 8,
    max_depth_dflash2: u16 = 16,
    max_depth_hybrid: u16 = 16,

    /// Returns whether `strat` is legal under the current turn constraints.
    pub fn allows(self: Capabilities, strat: Strategy, c: TurnConstraints, min_suffix: u16) bool {
        if (strat == .off) return true;
        if (c.force_off or c.remaining_budget < 2 or c.max_draft_depth == 0) return false;
        return switch (strat) {
            .off => true,
            .suffix_copy => self.suffix_copy and self.max_depth_suffix > 0 and
                c.suffix_match_len >= min_suffix and (c.is_greedy or !self.suffix_copy_greedy_only),
            .mtp => self.mtp and self.max_depth_mtp > 0 and (c.is_greedy or !self.mtp_greedy_only),
            .dflash2 => self.dflash2 and self.max_depth_dflash2 > 0 and (c.is_greedy or !self.dflash2_greedy_only),
            .hybrid_copy_then_draft => self.hybrid_copy_then_draft and self.suffix_copy and
                (self.mtp or self.dflash2) and self.max_depth_hybrid > 0 and
                c.suffix_match_len >= min_suffix and (c.is_greedy or !self.hybrid_greedy_only),
        };
    }

    /// Returns the advisory draft depth for `strat`, clamped to turn limits.
    pub fn advisedDepth(self: Capabilities, strat: Strategy, c: TurnConstraints, min_suffix: u16) u16 {
        if (strat == .off or !self.allows(strat, c, min_suffix)) return 0;
        const cap: u16 = switch (strat) {
            .off => 0,
            .suffix_copy => @min(self.max_depth_suffix, c.suffix_match_len),
            .mtp => self.max_depth_mtp,
            .dflash2 => self.max_depth_dflash2,
            .hybrid_copy_then_draft => self.max_depth_hybrid,
        };
        const budget_room: u32 = c.remaining_budget - 1;
        const room_u16: u16 = @intCast(@min(budget_room, std.math.maxInt(u16)));
        return @min(@min(cap, c.max_draft_depth), room_u16);
    }
};

/// Per-turn and per-round runtime constraints supplied by the scheduler.
pub const TurnConstraints = struct {
    is_greedy: bool = true,
    force_off: bool = false,
    remaining_budget: u32 = std.math.maxInt(u32),
    max_draft_depth: u16 = 16,
    suffix_match_len: u16 = 0,
    concurrent_streams: u16 = 1,
};

/// Integer policy configuration for hysteresis, backoff, and probe intervals.
pub const Config = struct {
    ewma_alpha_bps: u16 = 3500,
    hysteresis_bps: u16 = 800,
    breakeven_margin_bps: u16 = 10300,
    min_samples_for_switch: u16 = 2,
    backoff_strikes: u16 = 3,
    cooldown_rounds: u16 = 4,
    probe_interval_rounds: u16 = 8,
    min_suffix_match: u16 = 2,
    suffix_burst_len: u16 = 4,
    max_sessions: usize = 256,
    default_baseline_us_per_tok: u64 = 10_000,
    explore_unmeasured: bool = false,

    pub fn validate(self: Config) error{InvalidConfig}!void {
        if (self.ewma_alpha_bps == 0 or self.ewma_alpha_bps > 10_000) return error.InvalidConfig;
        if (self.breakeven_margin_bps < 10_000) return error.InvalidConfig;
        if (self.min_samples_for_switch == 0 or self.backoff_strikes == 0) return error.InvalidConfig;
        if (self.probe_interval_rounds == 0 or self.min_suffix_match == 0) return error.InvalidConfig;
        if (self.max_sessions == 0 or self.default_baseline_us_per_tok == 0) return error.InvalidConfig;
    }
};

/// Exact integer receipt from one completed decode verification round.
pub const RoundReceipt = struct {
    strategy: Strategy,
    accepted_tokens: u32,
    proposed_tokens: u32,
    elapsed_us: u64,
};

/// Explains why the arbiter selected a particular strategy on this round.
pub const Reason = enum(u8) {
    initial_select,
    keep_active,
    cooldown_hold,
    hysteresis_hold,
    switched_faster,
    backoff_below_breakeven,
    probe_recovery,
    constraint_forced_off,
    suffix_burst_fastpath,
    fallback_allowed,
};

/// Purely advisory round decision returned to the decode loop.
pub const Decision = struct {
    strategy: Strategy,
    advised_depth: u16,
    reason: Reason,
    is_probe: bool,
    active_rate_mtps: u64,
    baseline_rate_mtps: u64,
};

/// Per-strategy accumulated integer telemetry inside a single session.
pub const StrategyStats = struct {
    rounds: u64 = 0,
    valid_rounds: u64 = 0,
    total_accepted: u64 = 0,
    total_draft_accepted: u64 = 0,
    total_proposed: u64 = 0,
    total_elapsed_us: u64 = 0,
    ewma_rate_mtps: u64 = 0,
    consecutive_underperform: u16 = 0,
    backoff_until_round: u64 = 0,

    pub fn avgRateMtps(self: StrategyStats) u64 {
        return tokensPerSecMilli(self.total_accepted, self.total_elapsed_us);
    }

    pub fn meanAcceptanceBps(self: StrategyStats) u16 {
        if (self.total_proposed == 0) return 0;
        const capped: u64 = @min(self.total_draft_accepted, self.total_proposed);
        const bps: u128 = (@as(u128, capped) * 10_000) / @as(u128, self.total_proposed);
        return @intCast(@min(bps, 10_000));
    }
};

/// Computes exact milli-tokens/second (`tokens * 1_000_000_000 / elapsed_us`).
pub fn tokensPerSecMilli(tokens: u64, elapsed_us: u64) u64 {
    if (tokens == 0 or elapsed_us == 0) return 0;
    const q: u128 = (@as(u128, tokens) * 1_000_000_000) / @as(u128, elapsed_us);
    return if (q > std.math.maxInt(u64)) std.math.maxInt(u64) else @intCast(q);
}

/// Integer EWMA update with `alpha_bps` weight in `[0, 10000]`.
pub fn ewmaUpdate(prev: u64, sample: u64, alpha_bps: u16) u64 {
    const a: u128 = @min(alpha_bps, 10_000);
    const q: u128 = (a * @as(u128, sample) + (10_000 - a) * @as(u128, prev)) / 10_000;
    return if (q > std.math.maxInt(u64)) std.math.maxInt(u64) else @intCast(q);
}

/// Returns true iff `challenger * 10000 >= incumbent * margin_bps` (for nonzero `challenger`).
pub fn exceedsMarginBps(challenger: u64, incumbent: u64, margin_bps: u32) bool {
    if (challenger == 0) return false;
    return @as(u128, challenger) * 10_000 >= @as(u128, incumbent) * @as(u128, margin_bps);
}

/// Returns true iff `challenger` strictly exceeds `incumbent` by more than `hysteresis_bps`.
pub fn strictlyBeatsByBps(challenger: u64, incumbent: u64, hysteresis_bps: u16) bool {
    if (challenger == 0) return false;
    return @as(u128, challenger) * 10_000 > @as(u128, incumbent) * (10_000 + @as(u128, hysteresis_bps));
}

/// Returns draft acceptance rate in basis points (`0..10000`), subtracting the guaranteed target token.
pub fn acceptanceBps(accepted_tokens: u64, proposed_tokens: u64) u16 {
    if (proposed_tokens == 0) return 0;
    const capped: u64 = @min(accepted_tokens -| 1, proposed_tokens);
    const bps: u128 = (@as(u128, capped) * 10_000) / @as(u128, proposed_tokens);
    return @intCast(@min(bps, 10_000));
}

/// Isolated speculative arbitration state for a single tenant session.
pub const Session = struct {
    active: Strategy = .off,
    initialized: bool = false,
    total_rounds: u64 = 0,
    rounds_in_active: u64 = 0,
    last_touch_seq: u64 = 0,
    pending_probe: ?Strategy = null,
    backoff_events: u64 = 0,
    probe_attempts: u64 = 0,
    probe_successes: u64 = 0,
    probe_failures: u64 = 0,
    ignored_zero_latency: u64 = 0,
    stats: [strategy_count]StrategyStats = @splat(.{}),

    /// Resets per-turn strategy selection and backoff timers, optionally keeping `.off` baseline EWMA.
    pub fn resetTurn(self: *Session, preserve_baseline: bool) void {
        const saved_off = self.stats[Strategy.off.index()];
        self.active = .off;
        self.initialized = false;
        self.rounds_in_active = 0;
        self.pending_probe = null;
        for (&self.stats) |*st| st.* = .{};
        if (preserve_baseline) self.stats[Strategy.off.index()] = saved_off;
    }

    pub fn effectiveBaseline(self: *const Session, cfg: Config) u64 {
        const off_st = self.stats[Strategy.off.index()];
        if (off_st.valid_rounds > 0 and off_st.ewma_rate_mtps > 0) return off_st.ewma_rate_mtps;
        return tokensPerSecMilli(1, cfg.default_baseline_us_per_tok);
    }

    pub fn isBackedOff(self: *const Session, strat: Strategy) bool {
        if (strat == .off) return false;
        const until = self.stats[strat.index()].backoff_until_round;
        return until > 0 and self.total_rounds < until;
    }

    pub fn isProbeDue(self: *const Session, strat: Strategy) bool {
        if (strat == .off) return false;
        const until = self.stats[strat.index()].backoff_until_round;
        return until > 0 and self.total_rounds >= until;
    }

    /// Selects the advisory strategy for the next decode round of this session.
    pub fn select(self: *Session, cfg: Config, caps: Capabilities, c: TurnConstraints) Decision {
        const baseline = self.effectiveBaseline(cfg);

        var any_allowed = false;
        for (spec_order) |s| {
            if (caps.allows(s, c, cfg.min_suffix_match)) {
                any_allowed = true;
                break;
            }
        }
        if (!any_allowed) {
            self.transitionTo(.off);
            self.pending_probe = null;
            return self.makeDecision(.off, caps, c, cfg, .constraint_forced_off, false, baseline);
        }

        // First check if a strong suffix burst qualifies for a fast-path switch.
        if (self.pickSuffixFastpath(cfg, caps, c)) |fast_strat| {
            self.initialized = true;
            self.transitionTo(fast_strat);
            self.pending_probe = null;
            return self.makeDecision(fast_strat, caps, c, cfg, .suffix_burst_fastpath, false, baseline);
        }

        // Leave the active strategy immediately if it becomes disallowed or backed off.
        if (self.active != .off and (!caps.allows(self.active, c, cfg.min_suffix_match) or self.isBackedOff(self.active))) {
            const was_backed_off = self.isBackedOff(self.active);
            if (self.pickBestReady(cfg, caps, c, null)) |alt| {
                self.transitionTo(alt);
                self.pending_probe = null;
                return self.makeDecision(alt, caps, c, cfg, .fallback_allowed, false, baseline);
            }
            self.transitionTo(.off);
            self.pending_probe = null;
            const why: Reason = if (was_backed_off) .backoff_below_breakeven else .fallback_allowed;
            return self.makeDecision(.off, caps, c, cfg, why, false, baseline);
        }

        // Initial selection on a fresh turn.
        if (!self.initialized) {
            self.initialized = true;
            const pick = self.pickInitial(cfg, caps, c);
            self.transitionTo(pick);
            return self.makeDecision(pick, caps, c, cfg, .initial_select, false, baseline);
        }

        // Currently in plain decode (`.off`): check for due probe-back or ready strategies.
        if (self.active == .off) {
            if (self.pickDueProbe(cfg, caps, c)) |probe_strat| {
                self.pending_probe = probe_strat;
                self.probe_attempts +|= 1;
                return self.makeDecision(probe_strat, caps, c, cfg, .probe_recovery, true, baseline);
            }
            if (self.pickBestReady(cfg, caps, c, baseline)) |ready_strat| {
                self.transitionTo(ready_strat);
                self.pending_probe = null;
                return self.makeDecision(ready_strat, caps, c, cfg, .switched_faster, false, baseline);
            }
            return self.makeDecision(.off, caps, c, cfg, .backoff_below_breakeven, false, baseline);
        }

        // Active speculative strategy: enforce cooldown before switching to another challenger.
        if (self.rounds_in_active < cfg.cooldown_rounds) {
            return self.makeDecision(self.active, caps, c, cfg, .cooldown_hold, false, baseline);
        }

        const cur = self.active;
        const cur_st = self.stats[cur.index()];
        if (cur_st.valid_rounds < cfg.min_samples_for_switch) {
            return self.makeDecision(cur, caps, c, cfg, .keep_active, false, baseline);
        }

        var best_challenger: ?Strategy = null;
        var best_rate: u64 = 0;
        var saw_close = false;
        for (spec_order) |cand| {
            if (cand == cur or !caps.allows(cand, c, cfg.min_suffix_match) or
                self.isBackedOff(cand) or self.isProbeDue(cand)) continue;
            const cst = self.stats[cand.index()];
            if (cst.valid_rounds < cfg.min_samples_for_switch) {
                if (cfg.explore_unmeasured and best_challenger == null) {
                    best_challenger = cand;
                    best_rate = std.math.maxInt(u64);
                }
                continue;
            }
            if (strictlyBeatsByBps(cst.ewma_rate_mtps, cur_st.ewma_rate_mtps, cfg.hysteresis_bps)) {
                if (best_challenger == null or cst.ewma_rate_mtps > best_rate) {
                    best_challenger = cand;
                    best_rate = cst.ewma_rate_mtps;
                }
            } else if (cst.ewma_rate_mtps > cur_st.ewma_rate_mtps) {
                saw_close = true;
            }
        }

        if (best_challenger) |winner| {
            self.transitionTo(winner);
            self.pending_probe = null;
            return self.makeDecision(winner, caps, c, cfg, .switched_faster, false, baseline);
        }
        return self.makeDecision(cur, caps, c, cfg, if (saw_close) .hysteresis_hold else .keep_active, false, baseline);
    }

    /// Records an observed verification round receipt and updates EWMA / backoff state.
    pub fn record(self: *Session, cfg: Config, receipt: RoundReceipt) void {
        self.total_rounds +|= 1;
        if (receipt.strategy == self.active) self.rounds_in_active +|= 1;
        const st = &self.stats[receipt.strategy.index()];
        st.rounds +|= 1;

        const was_probe = if (self.pending_probe) |p| p == receipt.strategy else false;
        if (was_probe) self.pending_probe = null;

        if (receipt.elapsed_us == 0) {
            self.ignored_zero_latency +|= 1;
            return;
        }

        st.valid_rounds +|= 1;
        st.total_accepted +|= receipt.accepted_tokens;
        st.total_draft_accepted +|= @min(receipt.accepted_tokens -| 1, receipt.proposed_tokens);
        st.total_proposed +|= receipt.proposed_tokens;
        st.total_elapsed_us +|= receipt.elapsed_us;

        const sample_rate = tokensPerSecMilli(receipt.accepted_tokens, receipt.elapsed_us);
        st.ewma_rate_mtps = if (st.valid_rounds == 1) sample_rate else ewmaUpdate(st.ewma_rate_mtps, sample_rate, cfg.ewma_alpha_bps);
        if (receipt.strategy == .off) return;

        const baseline = self.effectiveBaseline(cfg);
        const meets_breakeven = exceedsMarginBps(sample_rate, baseline, cfg.breakeven_margin_bps);

        if (was_probe) {
            if (meets_breakeven) {
                st.consecutive_underperform = 0;
                st.backoff_until_round = 0;
                self.probe_successes +|= 1;
                self.transitionTo(receipt.strategy);
            } else {
                st.consecutive_underperform = cfg.backoff_strikes;
                st.backoff_until_round = self.total_rounds +| cfg.probe_interval_rounds;
                self.probe_failures +|= 1;
                self.transitionTo(.off);
            }
            return;
        }

        if (meets_breakeven) {
            st.consecutive_underperform = 0;
            if (self.isProbeDue(receipt.strategy)) st.backoff_until_round = 0;
            return;
        }

        st.consecutive_underperform +|= 1;
        const ewma_below = !exceedsMarginBps(st.ewma_rate_mtps, baseline, cfg.breakeven_margin_bps);
        if (st.valid_rounds >= cfg.min_samples_for_switch and
            st.consecutive_underperform >= cfg.backoff_strikes and ewma_below)
        {
            if (!self.isBackedOff(receipt.strategy)) self.backoff_events +|= 1;
            st.backoff_until_round = self.total_rounds +| cfg.probe_interval_rounds;
            if (self.active == receipt.strategy) self.transitionTo(.off);
        }
    }

    fn transitionTo(self: *Session, next: Strategy) void {
        if (self.active != next) {
            self.active = next;
            self.rounds_in_active = 0;
        }
    }

    fn pickInitial(self: *const Session, cfg: Config, caps: Capabilities, c: TurnConstraints) Strategy {
        for (spec_order) |s| {
            if (caps.allows(s, c, cfg.min_suffix_match) and !self.isBackedOff(s) and !self.isProbeDue(s)) return s;
        }
        return .off;
    }

    fn pickSuffixFastpath(self: *const Session, cfg: Config, caps: Capabilities, c: TurnConstraints) ?Strategy {
        if (c.suffix_match_len < cfg.suffix_burst_len) return null;
        if (self.active == .suffix_copy or self.active == .hybrid_copy_then_draft) return null;

        const want_hybrid = caps.allows(.hybrid_copy_then_draft, c, cfg.min_suffix_match) and
            !self.isBackedOff(.hybrid_copy_then_draft) and !self.isProbeDue(.hybrid_copy_then_draft);
        const want_copy = caps.allows(.suffix_copy, c, cfg.min_suffix_match) and
            !self.isBackedOff(.suffix_copy) and !self.isProbeDue(.suffix_copy);
        const target: Strategy = if (want_hybrid and want_copy) blk: {
            const hs = self.stats[Strategy.hybrid_copy_then_draft.index()];
            const cs = self.stats[Strategy.suffix_copy.index()];
            if (hs.valid_rounds > 0 and cs.valid_rounds > 0 and
                strictlyBeatsByBps(cs.ewma_rate_mtps, hs.ewma_rate_mtps, cfg.hysteresis_bps))
            {
                break :blk .suffix_copy;
            }
            break :blk .hybrid_copy_then_draft;
        } else if (want_hybrid) .hybrid_copy_then_draft else if (want_copy) .suffix_copy else return null;

        if (self.active == .off) return target;
        const t_st = self.stats[target.index()];
        const a_st = self.stats[self.active.index()];
        if (t_st.valid_rounds == 0) return target;
        if (self.rounds_in_active >= cfg.cooldown_rounds and
            strictlyBeatsByBps(t_st.ewma_rate_mtps, a_st.ewma_rate_mtps, cfg.hysteresis_bps))
        {
            return target;
        }
        return null;
    }

    fn pickDueProbe(self: *const Session, cfg: Config, caps: Capabilities, c: TurnConstraints) ?Strategy {
        var best: ?Strategy = null;
        var oldest_until: u64 = std.math.maxInt(u64);
        for (spec_order) |s| {
            if (!caps.allows(s, c, cfg.min_suffix_match) or !self.isProbeDue(s)) continue;
            const until = self.stats[s.index()].backoff_until_round;
            if (best == null or until < oldest_until) {
                best = s;
                oldest_until = until;
            }
        }
        return best;
    }

    fn pickBestReady(self: *const Session, cfg: Config, caps: Capabilities, c: TurnConstraints, min_baseline: ?u64) ?Strategy {
        var best: ?Strategy = null;
        var best_rate: u64 = 0;
        var first_unmeasured: ?Strategy = null;
        for (spec_order) |s| {
            if (!caps.allows(s, c, cfg.min_suffix_match) or self.isBackedOff(s) or self.isProbeDue(s)) continue;
            const st = self.stats[s.index()];
            if (st.valid_rounds == 0) {
                if (first_unmeasured == null) first_unmeasured = s;
                continue;
            }
            if (min_baseline) |b| if (!exceedsMarginBps(st.ewma_rate_mtps, b, cfg.breakeven_margin_bps)) continue;
            if (best == null or st.ewma_rate_mtps > best_rate) {
                best = s;
                best_rate = st.ewma_rate_mtps;
            }
        }
        return best orelse first_unmeasured;
    }

    fn makeDecision(self: *const Session, strat: Strategy, caps: Capabilities, c: TurnConstraints, cfg: Config, reason: Reason, is_probe: bool, baseline: u64) Decision {
        return .{
            .strategy = strat,
            .advised_depth = caps.advisedDepth(strat, c, cfg.min_suffix_match),
            .reason = reason,
            .is_probe = is_probe,
            .active_rate_mtps = self.stats[strat.index()].ewma_rate_mtps,
            .baseline_rate_mtps = baseline,
        };
    }
};

/// Multi-tenant speculative strategy arbiter managing isolated per-session state.
pub const Arbiter = struct {
    gpa: std.mem.Allocator,
    cfg: Config,
    touch_seq: u64 = 0,
    evictions: u64 = 0,
    sessions: std.AutoHashMapUnmanaged(u64, Session) = .empty,

    pub fn init(gpa: std.mem.Allocator, cfg: Config) error{InvalidConfig}!Arbiter {
        try cfg.validate();
        return .{ .gpa = gpa, .cfg = cfg };
    }

    pub fn deinit(self: *Arbiter) void {
        self.sessions.deinit(self.gpa);
    }

    pub fn sessionCount(self: *const Arbiter) usize {
        return self.sessions.count();
    }

    pub fn getSession(self: *const Arbiter, session_id: u64) ?*const Session {
        return self.sessions.getPtr(session_id);
    }

    /// Removes a tenant session and frees its tracked state entry.
    pub fn removeSession(self: *Arbiter, session_id: u64) bool {
        return self.sessions.remove(session_id);
    }

    /// Resets turn-local strategy state for `session_id` without affecting other sessions.
    pub fn beginTurn(self: *Arbiter, session_id: u64, preserve_baseline: bool) !void {
        const s = try self.ensureSession(session_id);
        s.resetTurn(preserve_baseline);
    }

    /// Returns the advisory strategy decision for `session_id` on the upcoming round.
    pub fn select(self: *Arbiter, session_id: u64, caps: Capabilities, c: TurnConstraints) !Decision {
        const s = try self.ensureSession(session_id);
        return s.select(self.cfg, caps, c);
    }

    /// Records the exact integer outcome of a completed decode round for `session_id`.
    pub fn record(self: *Arbiter, session_id: u64, receipt: RoundReceipt) !void {
        const s = try self.ensureSession(session_id);
        s.record(self.cfg, receipt);
    }

    fn ensureSession(self: *Arbiter, session_id: u64) !*Session {
        if (self.sessions.getPtr(session_id)) |existing| {
            self.touch_seq +|= 1;
            existing.last_touch_seq = self.touch_seq;
            return existing;
        }
        try self.sessions.ensureUnusedCapacity(self.gpa, 1);
        if (self.sessions.count() >= self.cfg.max_sessions) self.evictOldest();
        self.touch_seq +|= 1;
        const gop = self.sessions.getOrPutAssumeCapacity(session_id);
        gop.value_ptr.* = .{ .last_touch_seq = self.touch_seq };
        return gop.value_ptr;
    }

    fn evictOldest(self: *Arbiter) void {
        var victim_id: ?u64 = null;
        var oldest_seq: u64 = std.math.maxInt(u64);
        var it = self.sessions.iterator();
        while (it.next()) |entry| {
            const id = entry.key_ptr.*;
            const seq = entry.value_ptr.last_touch_seq;
            if (victim_id == null or seq < oldest_seq or (seq == oldest_seq and id < victim_id.?)) {
                victim_id = id;
                oldest_seq = seq;
            }
        }
        if (victim_id) |id| {
            _ = self.sessions.remove(id);
            self.evictions +|= 1;
        }
    }
};
