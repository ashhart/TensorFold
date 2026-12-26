//! Pure-integer adaptive copy/neural speculative arbiter and bit-exact target transcript verifier.
const std = @import("std");
const idx = @import("suffix_index.zig");
const transcript = @import("transcript.zig");

pub const CandidateDist = transcript.CandidateDist;
pub const TranscriptProof = transcript.TranscriptProof;
pub const mixPositionSeed = transcript.mixPositionSeed;
pub const samplePosition = transcript.samplePosition;
pub const verifyTranscript = transcript.verifyTranscript;

pub const Token = idx.Token;
pub const MatchProposal = idx.MatchProposal;
pub const SuffixIndex = idx.SuffixIndex;
pub const scale_bps: u32 = idx.scale_bps;
pub const max_supported_k: u16 = 64;

pub const Strategy = enum(u8) {
    copy_only = 0,
    copy_prefix_then_neural = 1,
    neural_only = 2,
};

pub const SamplingMode = enum(u8) {
    greedy = 0,
    seeded_stochastic = 1,
};

pub const ArbiterError = error{
    InvalidConfig,
    InvalidOutcome,
    InvalidVerification,
    InvalidDistribution,
    OutputTooSmall,
    Overflow,
    InvariantViolation,
};

pub const ArbiterConfig = struct {
    max_draft_k: u16 = 8,
    neural_available: bool = true,
    ewma_alpha_bps: u16 = 2_500,
    init_copy_ewma_bps: u16 = 7_500,
    init_neural_ewma_bps: u16 = 6_500,
    copy_only_min_confidence_bps: u16 = 7_200,
    copy_only_min_ewma_bps: u16 = 5_500,
    copy_min_confidence_bps: u16 = 4_500,
    copy_min_ewma_bps: u16 = 2_000,
    copy_override_confidence_bps: u16 = 9_000,
    copy_advantage_bonus_bps: u16 = 500,
    copy_rejection_cooldown_threshold: u8 = 3,
    max_cooldown_rounds: u8 = 4,

    pub fn validate(self: ArbiterConfig) error{InvalidConfig}!void {
        if (self.max_draft_k == 0 or self.max_draft_k > max_supported_k) return error.InvalidConfig;
        if (self.ewma_alpha_bps == 0 or self.ewma_alpha_bps > scale_bps) return error.InvalidConfig;
        if (self.init_copy_ewma_bps > scale_bps or self.init_neural_ewma_bps > scale_bps) return error.InvalidConfig;
        if (self.copy_min_confidence_bps > self.copy_only_min_confidence_bps) return error.InvalidConfig;
        if (self.copy_only_min_confidence_bps > self.copy_override_confidence_bps) return error.InvalidConfig;
        if (self.copy_override_confidence_bps > scale_bps) return error.InvalidConfig;
        if (self.copy_min_ewma_bps > self.copy_only_min_ewma_bps) return error.InvalidConfig;
        if (self.copy_only_min_ewma_bps > scale_bps) return error.InvalidConfig;
        if (self.copy_advantage_bonus_bps > scale_bps) return error.InvalidConfig;
        if (self.copy_rejection_cooldown_threshold == 0) return error.InvalidConfig;
        if (self.max_cooldown_rounds > 16) return error.InvalidConfig;
    }
};

pub const RoundPlan = struct {
    strategy: Strategy,
    copy_tokens: u16,
    neural_tokens: u16,
    total_budget: u16,
    copy_confidence_bps: u16,
    copy_ewma_bps: u16,
    neural_ewma_bps: u16,
    effective_copy_bps: u16,
    cooldown_bypassed: bool = false,
};

pub const RoundOutcome = struct {
    plan: RoundPlan,
    copy_proposed: u16,
    neural_proposed: u16,
    accepted_total: u16,
    bonus_emitted: bool = true,
};

pub const VerifyReceipt = struct {
    accepted_total: u16,
    copy_accepted: u16,
    neural_accepted: u16,
    rejected_total: u16,
    emitted_total: u16,
    bonus_token: Token,
    first_mismatch_idx: ?u16,
};

pub const ArbiterCounters = struct {
    rounds_planned: u64 = 0,
    rounds_copy_only: u64 = 0,
    rounds_hybrid: u64 = 0,
    rounds_neural_only: u64 = 0,
    rounds_recorded: u64 = 0,
    copy_tokens_proposed: u64 = 0,
    copy_tokens_accepted: u64 = 0,
    neural_tokens_proposed: u64 = 0,
    neural_tokens_accepted: u64 = 0,
    bonus_tokens_emitted: u64 = 0,
    total_tokens_committed: u64 = 0,
    rollback_events: u64 = 0,
    rolled_back_tokens: u64 = 0,
    cooldown_entries: u64 = 0,
    cooldown_bypasses: u64 = 0,
};

/// Scaled integer EWMA update in [0, 10_000] basis points with half-up rounding and zero floats.
pub fn updateEwmaBps(current_bps: u16, sample_bps: u16, alpha_bps: u16) u16 {
    const a: u64 = alpha_bps;
    const inv_a: u64 = scale_bps - a;
    const num = a * @as(u64, sample_bps) + inv_a * @as(u64, current_bps) + (scale_bps / 2);
    return @intCast(@min(@as(u64, scale_bps), num / scale_bps));
}

/// Pure-integer adaptive controller arbitrating between suffix-copy and neural speculative drafts.
pub const Arbiter = struct {
    config: ArbiterConfig,
    copy_ewma_bps: u16,
    neural_ewma_bps: u16,
    copy_zero_streak: u8 = 0,
    copy_cooldown: u8 = 0,
    counters: ArbiterCounters = .{},

    pub fn init(config: ArbiterConfig) error{InvalidConfig}!Arbiter {
        try config.validate();
        return .{
            .config = config,
            .copy_ewma_bps = config.init_copy_ewma_bps,
            .neural_ewma_bps = config.init_neural_ewma_bps,
        };
    }

    pub fn reset(self: *Arbiter) void {
        self.* = .{
            .config = self.config,
            .copy_ewma_bps = self.config.init_copy_ewma_bps,
            .neural_ewma_bps = self.config.init_neural_ewma_bps,
        };
    }

    /// Compute the deterministic round strategy without mutating arbiter counters or state.
    pub fn peekRound(self: *const Arbiter, proposal: MatchProposal) RoundPlan {
        const k = self.config.max_draft_k;
        const neural_cap: u16 = if (self.config.neural_available) k else 0;
        const copy_avail: u16 = @intCast(@min(proposal.tokens.len, @as(usize, k)));
        const eff_copy: u16 = @intCast((@as(u64, proposal.confidence_bps) * @as(u64, self.copy_ewma_bps)) / scale_bps);
        if (copy_avail == 0 or proposal.confidence_bps < self.config.copy_min_confidence_bps) {
            return self.makePlan(.neural_only, 0, neural_cap, proposal.confidence_bps, eff_copy, false);
        }
        const strong_override = proposal.confidence_bps >= self.config.copy_override_confidence_bps;
        const in_cooldown = self.copy_cooldown > 0;
        const suppressed_ewma = self.copy_ewma_bps < self.config.copy_min_ewma_bps;
        if ((in_cooldown or suppressed_ewma) and !strong_override) {
            return self.makePlan(.neural_only, 0, neural_cap, proposal.confidence_bps, eff_copy, false);
        }
        const bypassed = in_cooldown and strong_override;
        if (!self.config.neural_available) {
            return self.makePlan(.copy_only, copy_avail, 0, proposal.confidence_bps, eff_copy, bypassed);
        }
        const ewma_ok = self.copy_ewma_bps >= self.config.copy_only_min_ewma_bps;
        const conf_ok = proposal.confidence_bps >= self.config.copy_only_min_confidence_bps;
        const beats_neural = @as(u32, eff_copy) + @as(u32, self.config.copy_advantage_bonus_bps) >=
            @as(u32, self.neural_ewma_bps);
        if (copy_avail == k and ((conf_ok and ewma_ok and beats_neural) or (strong_override and ewma_ok))) {
            return self.makePlan(.copy_only, k, 0, proposal.confidence_bps, eff_copy, bypassed);
        }
        if (k == 1) {
            return self.makePlan(.copy_only, 1, 0, proposal.confidence_bps, eff_copy, bypassed);
        }
        const copy_take = self.computeHybridCopyPrefix(copy_avail, k, proposal.confidence_bps, eff_copy, strong_override);
        const neural_take = k - copy_take;
        return self.makePlan(.copy_prefix_then_neural, copy_take, neural_take, proposal.confidence_bps, eff_copy, bypassed);
    }

    fn computeHybridCopyPrefix(
        self: *const Arbiter,
        copy_avail: u16,
        k: u16,
        confidence_bps: u16,
        eff_copy: u16,
        strong_override: bool,
    ) u16 {
        if (copy_avail < k and (confidence_bps >= self.config.copy_only_min_confidence_bps or strong_override)) {
            return copy_avail;
        }
        const copy_weight: u64 = @max(@as(u64, 1), @as(u64, eff_copy) + @as(u64, self.config.copy_advantage_bonus_bps));
        const neural_weight: u64 = @max(@as(u64, 1), @as(u64, self.neural_ewma_bps));
        const scaled = (@as(u64, k) * copy_weight) / (copy_weight + neural_weight);
        const capped = @min(@as(u64, copy_avail), @as(u64, k - 1));
        return @intCast(@max(@as(u64, 1), @min(scaled, capped)));
    }

    fn makePlan(
        self: *const Arbiter,
        strategy: Strategy,
        copy_tokens: u16,
        neural_tokens: u16,
        confidence_bps: u16,
        eff_copy: u16,
        bypassed: bool,
    ) RoundPlan {
        return .{
            .strategy = strategy,
            .copy_tokens = copy_tokens,
            .neural_tokens = neural_tokens,
            .total_budget = copy_tokens + neural_tokens,
            .copy_confidence_bps = confidence_bps,
            .copy_ewma_bps = self.copy_ewma_bps,
            .neural_ewma_bps = self.neural_ewma_bps,
            .effective_copy_bps = eff_copy,
            .cooldown_bypassed = bypassed,
        };
    }

    /// Select the per-round strategy and commit telemetry counters with atomic u64 overflow preflight.
    pub fn planRound(self: *Arbiter, proposal: MatchProposal) error{Overflow}!RoundPlan {
        const plan = self.peekRound(proposal);
        const new_planned = std.math.add(u64, self.counters.rounds_planned, 1) catch return error.Overflow;
        const new_copy_only = std.math.add(
            u64,
            self.counters.rounds_copy_only,
            @intFromBool(plan.strategy == .copy_only),
        ) catch return error.Overflow;
        const new_hybrid = std.math.add(
            u64,
            self.counters.rounds_hybrid,
            @intFromBool(plan.strategy == .copy_prefix_then_neural),
        ) catch return error.Overflow;
        const new_neural = std.math.add(
            u64,
            self.counters.rounds_neural_only,
            @intFromBool(plan.strategy == .neural_only),
        ) catch return error.Overflow;
        const new_bypasses = std.math.add(
            u64,
            self.counters.cooldown_bypasses,
            @intFromBool(plan.cooldown_bypassed),
        ) catch return error.Overflow;
        self.counters.rounds_planned = new_planned;
        self.counters.rounds_copy_only = new_copy_only;
        self.counters.rounds_hybrid = new_hybrid;
        self.counters.rounds_neural_only = new_neural;
        self.counters.cooldown_bypasses = new_bypasses;
        return plan;
    }

    /// Update copy/neural EWMAs, cooldown state, and counters atomically after target verification.
    pub fn recordOutcome(self: *Arbiter, outcome: RoundOutcome) error{ InvalidOutcome, Overflow }!void {
        const proposed_total: u32 = @as(u32, outcome.copy_proposed) + @as(u32, outcome.neural_proposed);
        if (proposed_total > self.config.max_draft_k) return error.InvalidOutcome;
        if (outcome.accepted_total > proposed_total) return error.InvalidOutcome;
        const copy_acc: u16 = @min(outcome.accepted_total, outcome.copy_proposed);
        const neural_acc: u16 = outcome.accepted_total - copy_acc;
        const rejected: u16 = @intCast(proposed_total - outcome.accepted_total);
        const bonus: u64 = @intFromBool(outcome.bonus_emitted);
        const committed: u64 = @as(u64, outcome.accepted_total) + bonus;
        var next_streak = self.copy_zero_streak;
        var next_cooldown = self.copy_cooldown;
        var entered_cooldown: u64 = 0;
        if (outcome.copy_proposed > 0) {
            if (copy_acc == 0) {
                next_streak = self.copy_zero_streak +| 1;
                if (next_streak >= self.config.copy_rejection_cooldown_threshold and self.config.max_cooldown_rounds > 0) {
                    const shift: u3 = @intCast(@min(@as(u8, 3), next_streak - self.config.copy_rejection_cooldown_threshold));
                    next_cooldown = @min(self.config.max_cooldown_rounds, @as(u8, 1) << shift);
                    if (self.copy_cooldown == 0) entered_cooldown = 1;
                }
            } else {
                next_streak = 0;
                next_cooldown = 0;
            }
        } else if (next_cooldown > 0) {
            next_cooldown -= 1;
        }
        const c = self.counters;
        const n_rec = std.math.add(u64, c.rounds_recorded, 1) catch return error.Overflow;
        const n_cprop = std.math.add(u64, c.copy_tokens_proposed, outcome.copy_proposed) catch return error.Overflow;
        const n_cacc = std.math.add(u64, c.copy_tokens_accepted, copy_acc) catch return error.Overflow;
        const n_nprop = std.math.add(u64, c.neural_tokens_proposed, outcome.neural_proposed) catch return error.Overflow;
        const n_nacc = std.math.add(u64, c.neural_tokens_accepted, neural_acc) catch return error.Overflow;
        const n_bonus = std.math.add(u64, c.bonus_tokens_emitted, bonus) catch return error.Overflow;
        const n_comm = std.math.add(u64, c.total_tokens_committed, committed) catch return error.Overflow;
        const n_rbev = std.math.add(u64, c.rollback_events, @intFromBool(rejected > 0)) catch return error.Overflow;
        const n_rbtok = std.math.add(u64, c.rolled_back_tokens, rejected) catch return error.Overflow;
        const n_cdent = std.math.add(u64, c.cooldown_entries, entered_cooldown) catch return error.Overflow;
        if (outcome.copy_proposed > 0) {
            const copy_rate: u16 = @intCast((@as(u64, copy_acc) * scale_bps) / outcome.copy_proposed);
            self.copy_ewma_bps = updateEwmaBps(self.copy_ewma_bps, copy_rate, self.config.ewma_alpha_bps);
        }
        if (outcome.neural_proposed > 0 and copy_acc == outcome.copy_proposed) {
            const neural_rate: u16 = @intCast((@as(u64, neural_acc) * scale_bps) / outcome.neural_proposed);
            self.neural_ewma_bps = updateEwmaBps(self.neural_ewma_bps, neural_rate, self.config.ewma_alpha_bps);
        }
        self.copy_zero_streak = next_streak;
        self.copy_cooldown = next_cooldown;
        self.counters.rounds_recorded = n_rec;
        self.counters.copy_tokens_proposed = n_cprop;
        self.counters.copy_tokens_accepted = n_cacc;
        self.counters.neural_tokens_proposed = n_nprop;
        self.counters.neural_tokens_accepted = n_nacc;
        self.counters.bonus_tokens_emitted = n_bonus;
        self.counters.total_tokens_committed = n_comm;
        self.counters.rollback_events = n_rbev;
        self.counters.rolled_back_tokens = n_rbtok;
        self.counters.cooldown_entries = n_cdent;
    }

    /// Verify a drafted token prefix against exact target tokens and emit accepted prefix plus bonus token.
    pub fn verifyRound(
        draft: []const Token,
        copy_len: u16,
        target_tokens: []const Token,
        out_committed: []Token,
    ) error{ InvalidVerification, OutputTooSmall }!VerifyReceipt {
        if (draft.len > max_supported_k) return error.InvalidVerification;
        if (copy_len > draft.len) return error.InvalidVerification;
        if (target_tokens.len != draft.len + 1) return error.InvalidVerification;
        var accepted: usize = 0;
        while (accepted < draft.len and draft[accepted] == target_tokens[accepted]) : (accepted += 1) {}
        const emitted = accepted + 1;
        if (out_committed.len < emitted) return error.OutputTooSmall;
        if (accepted > 0) @memcpy(out_committed[0..accepted], target_tokens[0..accepted]);
        const bonus = target_tokens[accepted];
        out_committed[accepted] = bonus;
        const copy_acc: u16 = @intCast(@min(accepted, @as(usize, copy_len)));
        const neural_acc: u16 = @intCast(accepted - copy_acc);
        return .{
            .accepted_total = @intCast(accepted),
            .copy_accepted = copy_acc,
            .neural_accepted = neural_acc,
            .rejected_total = @intCast(draft.len - accepted),
            .emitted_total = @intCast(emitted),
            .bonus_token = bonus,
            .first_mismatch_idx = if (accepted < draft.len) @intCast(accepted) else null,
        };
    }
};
