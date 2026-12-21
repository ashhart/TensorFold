//! Sub-microsecond L1 discounted online-bandit verify-width controller and shared-budget allocator.
const std = @import("std");

pub const BanditError = error{
    InvalidBanditConfig,
    InvalidArm,
    InsufficientRowBudget,
    OutputBufferTooSmall,
    TooManyBatchStreams,
};

/// Maximum speculative draft depth K supported by the L1-resident verify-width bandit (`0..16`).
pub const max_supported_k: u8 = 16;

/// Total bandit arms (`K = 0` plain native decode through `K = 16`).
pub const max_arms: usize = @as(usize, max_supported_k) + 1;

/// Number of live decode step features scored on every speculative round.
pub const feature_count: usize = 8;

/// Maximum concurrent streams handled with zero heap allocation in `allocateBatchVerifyWidths`.
pub const max_batch_streams: usize = 256;

/// Fixed-point unit (`Q12 = 4096`) used for pure-integer L1 contextual scoring.
pub const q12_one: i32 = 4096;

/// Eight live decode step features driving `<1 us` contextual verify-width selection.
pub const StepFeatures = struct {
    context_len: u32 = 0,
    prev_k: u8 = 0,
    accept_rate_bps: u16 = 5_000,
    logit_margin_milli: i32 = 1_000,
    entropy_milli: u32 = 1_000,
    active_streams: u16 = 1,
    latency_drift_bps: i32 = 0,
    repetition_loop_veto: bool = false,
};

/// Reason code explaining the chosen speculative verify width `K`.
pub const WidthReason = enum(u8) {
    bandit_select = 0,
    repetition_loop_veto = 1,
    forced_native = 2,
    startup_verify_promoted = 3,
    startup_rolled_back_native = 4,
    low_accept_backoff = 5,
    low_accept_retry_probe = 6,
};

/// Advisory decision returned by `VerifyWidthBandit.select` in under one microsecond.
pub const WidthDecision = struct {
    k: u8,
    reason: WidthReason,
    score_q12: i64,
    is_probe: bool,
};

/// Lifecycle state of the startup native-floor promotion and auto-rollback gate.
pub const FloorGateState = enum(u8) {
    cold = 0,
    verifying_promoted = 1,
    active_bandit = 2,
    rolled_back_native = 3,
};

/// Result of feeding one startup verification round against the recorded native floor.
pub const StartupGateOutcome = enum(u8) {
    pending = 0,
    promoted = 1,
    demoted_remeasure = 2,
    rolled_back = 3,
};

/// Tunable pure-integer parameters for the discounted L1 online bandit and rollback gate.
pub const BanditConfig = struct {
    max_k: u8 = 8,
    discount_gamma_bps: u16 = 9_850,
    step_size_q12: i32 = 512,
    l1_lambda_q12: i32 = 8,
    explore_c_q12: i32 = 1_024,
    context_scale_tokens: u32 = 32_768,
    max_streams_scale: u16 = 32,
    low_accept_threshold_bps: u16 = 1_500,
    low_accept_strikes: u16 = 3,
    retry_interval_steps: u16 = 6,
    startup_verify_rounds: u16 = 4,
    rollback_regress_bps: u16 = 1_000,
    ewma_alpha_bps: u16 = 3_000,

    pub fn validate(self: BanditConfig) BanditError!void {
        if (self.max_k > max_supported_k) return error.InvalidBanditConfig;
        if (self.discount_gamma_bps == 0 or self.discount_gamma_bps > 10_000) {
            return error.InvalidBanditConfig;
        }
        if (self.step_size_q12 <= 0 or self.step_size_q12 > q12_one) return error.InvalidBanditConfig;
        if (self.l1_lambda_q12 < 0 or self.explore_c_q12 < 0) return error.InvalidBanditConfig;
        if (self.context_scale_tokens == 0 or self.max_streams_scale == 0) {
            return error.InvalidBanditConfig;
        }
        if (self.low_accept_strikes == 0 or self.retry_interval_steps == 0) {
            return error.InvalidBanditConfig;
        }
        if (self.startup_verify_rounds == 0 or self.rollback_regress_bps >= 10_000) {
            return error.InvalidBanditConfig;
        }
        if (self.ewma_alpha_bps == 0 or self.ewma_alpha_bps > 10_000) return error.InvalidBanditConfig;
    }
};

/// Compact L1-resident statistics and L1-shrunk linear weights for one arm `K`.
pub const ArmState = struct {
    weights: [feature_count]i32 = @splat(0),
    bias_q12: i32 = 0,
    eff_pulls_q12: u64 = 0,
    eff_reward_q12: i64 = 0,
    total_pulls: u64 = 0,
    ewma_accept_bps: u16 = 5_000,
};

/// Normalized 8-element feature vector in Q12 (`[-4096, 4096]`) from live decode telemetry.
pub fn encodeFeatures(f: StepFeatures, cfg: BanditConfig) [feature_count]i32 {
    const ctx_num: u64 = @min(@as(u64, f.context_len), @as(u64, cfg.context_scale_tokens));
    const x0: i32 = @intCast((ctx_num * @as(u64, @intCast(q12_one))) / @as(u64, cfg.context_scale_tokens));
    const max_k_u32: u32 = @max(@as(u32, cfg.max_k), 1);
    const prev_clamped: u32 = @min(@as(u32, f.prev_k), max_k_u32);
    const x1: i32 = @intCast((prev_clamped * @as(u32, @intCast(q12_one))) / max_k_u32);
    const acc: u32 = @min(@as(u32, f.accept_rate_bps), 10_000);
    const x2: i32 = @intCast((acc * @as(u32, @intCast(q12_one))) / 10_000);
    const margin_clamped: i32 = @min(@max(f.logit_margin_milli, 0), 8_000);
    const x3: i32 = @intCast(@divTrunc(@as(i64, margin_clamped) * q12_one, 8_000));
    const ent_clamped: u32 = @min(f.entropy_milli, 8_000);
    const x4: i32 = @intCast((ent_clamped * @as(u32, @intCast(q12_one))) / 8_000);
    const st_clamped: u32 = @min(@as(u32, f.active_streams), @as(u32, cfg.max_streams_scale));
    const x5: i32 = @intCast((st_clamped * @as(u32, @intCast(q12_one))) / @as(u32, cfg.max_streams_scale));
    const drift_clamped: i32 = @min(@max(f.latency_drift_bps, -5_000), 5_000);
    const x6: i32 = @intCast(@divTrunc(@as(i64, drift_clamped) * q12_one, 5_000));
    const x7: i32 = if (f.repetition_loop_veto) q12_one else 0;
    return .{ x0, x1, x2, x3, x4, x5, x6, x7 };
}

/// L1 proximal soft-thresholding operator keeping arm weights sparse and bounded.
pub fn softShrink(val: i32, lambda: i32) i32 {
    if (val > lambda) return @min(val - lambda, 32_768);
    if (val < -lambda) return @max(val + lambda, -32_768);
    return 0;
}

/// L1-resident discounted online-bandit verify-width controller (`<1 us` select, zero alloc).
pub const VerifyWidthBandit = struct {
    cfg: BanditConfig,
    arms: [max_arms]ArmState = @splat(.{}),
    native_floor_mtps: u64 = 0,
    promoted_k: u8 = 0,
    floor_state: FloorGateState = .cold,
    verify_samples: u16 = 0,
    verify_sum_mtps: u128 = 0,
    step_count: u64 = 0,
    low_accept_streak: u16 = 0,
    backoff_until_step: u64 = 0,
    veto_count: u64 = 0,
    rollback_count: u64 = 0,

    pub fn init(cfg: BanditConfig) BanditError!VerifyWidthBandit {
        try cfg.validate();
        return .{ .cfg = cfg };
    }

    /// Resets all learned arm parameters cleanly while keeping configuration intact.
    pub fn resetArms(self: *VerifyWidthBandit) void {
        self.arms = @splat(.{});
        self.promoted_k = 0;
        self.low_accept_streak = 0;
        self.backoff_until_step = 0;
        self.verify_samples = 0;
        self.verify_sum_mtps = 0;
    }

    /// Arms startup verification of a persisted winning arm against the measured native floor.
    pub fn beginStartupVerify(self: *VerifyWidthBandit, native_floor_mtps: u64, candidate_k: u8) void {
        self.native_floor_mtps = native_floor_mtps;
        self.promoted_k = @min(candidate_k, self.cfg.max_k);
        self.verify_samples = 0;
        self.verify_sum_mtps = 0;
        self.floor_state = if (self.promoted_k == 0 or native_floor_mtps == 0)
            .active_bandit
        else
            .verifying_promoted;
    }

    /// Evaluates startup re-verification rounds; auto-rolls back on >10% regression or drift.
    pub fn recordStartupVerifyRound(
        self: *VerifyWidthBandit,
        observed_mtps: u64,
        tokens_matched: bool,
    ) StartupGateOutcome {
        if (self.floor_state != .verifying_promoted) return .promoted;
        if (!tokens_matched) {
            self.triggerRollback();
            return .rolled_back;
        }
        self.verify_samples +|= 1;
        self.verify_sum_mtps += observed_mtps;
        if (self.verify_samples < self.cfg.startup_verify_rounds) return .pending;

        const avg_mtps: u64 = @intCast(self.verify_sum_mtps / @as(u128, self.verify_samples));
        const keep_floor: u128 = @as(u128, self.native_floor_mtps) *
            @as(u128, 10_000 - self.cfg.rollback_regress_bps);
        if (@as(u128, avg_mtps) * 10_000 < keep_floor) {
            self.triggerRollback();
            return .rolled_back;
        }
        if (avg_mtps >= self.native_floor_mtps) {
            self.floor_state = .active_bandit;
            return .promoted;
        }
        self.promoted_k = 0;
        self.floor_state = .active_bandit;
        return .demoted_remeasure;
    }

    /// Picks advisory verify width `K in [0..eff_max_k]` in `<1 us` with hard repetition veto.
    pub fn select(
        self: *VerifyWidthBandit,
        f: StepFeatures,
        max_k_override: ?u8,
        force_native: bool,
    ) WidthDecision {
        self.step_count +|= 1;
        if (f.repetition_loop_veto) {
            self.veto_count +|= 1;
            return .{ .k = 0, .reason = .repetition_loop_veto, .score_q12 = 0, .is_probe = false };
        }
        const eff_max = @min(self.cfg.max_k, max_k_override orelse self.cfg.max_k);
        if (force_native or eff_max == 0) {
            return .{ .k = 0, .reason = .forced_native, .score_q12 = 0, .is_probe = false };
        }
        if (self.floor_state == .rolled_back_native) {
            return .{ .k = 0, .reason = .startup_rolled_back_native, .score_q12 = 0, .is_probe = false };
        }
        if (self.floor_state == .verifying_promoted) {
            const pk = @min(self.promoted_k, eff_max);
            return .{ .k = pk, .reason = .startup_verify_promoted, .score_q12 = 0, .is_probe = true };
        }
        if (self.backoff_until_step > 0) {
            if (self.step_count < self.backoff_until_step) {
                return .{ .k = 0, .reason = .low_accept_backoff, .score_q12 = 0, .is_probe = false };
            }
            self.backoff_until_step = 0;
            self.low_accept_streak = 0;
            const probe_k: u8 = @min(@as(u8, 1), eff_max);
            return .{ .k = probe_k, .reason = .low_accept_retry_probe, .score_q12 = 0, .is_probe = true };
        }

        const x = encodeFeatures(f, self.cfg);
        var best_k: u8 = 0;
        var best_score: i64 = std.math.minInt(i64);
        var k: u8 = 0;
        while (k <= eff_max) : (k += 1) {
            const sc = self.scoreArm(&self.arms[k], x);
            if (sc > best_score) {
                best_score = sc;
                best_k = k;
            }
        }
        return .{
            .k = best_k,
            .reason = .bandit_select,
            .score_q12 = best_score,
            .is_probe = self.arms[best_k].total_pulls == 0,
        };
    }

    /// Updates the discounted L1 contextual arm model from one completed verification round.
    pub fn update(
        self: *VerifyWidthBandit,
        f: StepFeatures,
        chosen_k: u8,
        observed_mtps: u64,
        accepted_drafts: u32,
        proposed_drafts: u32,
    ) BanditError!void {
        if (chosen_k > self.cfg.max_k) return error.InvalidArm;
        if (chosen_k == 0 and observed_mtps > 0) {
            self.native_floor_mtps = if (self.native_floor_mtps == 0)
                observed_mtps
            else
                ewmaU64(self.native_floor_mtps, observed_mtps, self.cfg.ewma_alpha_bps);
        }

        const arm = &self.arms[chosen_k];
        if (proposed_drafts > 0) {
            const acc_bps: u16 = @intCast(@min(
                (@as(u64, @min(accepted_drafts, proposed_drafts)) * 10_000) / @as(u64, proposed_drafts),
                10_000,
            ));
            arm.ewma_accept_bps = updateSurvivalEwmaBps(
                arm.ewma_accept_bps,
                accepted_drafts,
                proposed_drafts,
                self.cfg.ewma_alpha_bps,
            );
            if (chosen_k > 0 and acc_bps < self.cfg.low_accept_threshold_bps) {
                self.low_accept_streak +|= 1;
                if (self.low_accept_streak >= self.cfg.low_accept_strikes) {
                    self.backoff_until_step = self.step_count +| self.cfg.retry_interval_steps;
                }
            } else {
                self.low_accept_streak = 0;
            }
        }

        const reward_q12 = self.computeRewardQ12(observed_mtps);
        const gamma: u64 = self.cfg.discount_gamma_bps;
        arm.eff_pulls_q12 = (arm.eff_pulls_q12 * gamma) / 10_000 + @as(u64, @intCast(q12_one));
        const disc_rew: i128 = @divTrunc(@as(i128, arm.eff_reward_q12) * @as(i128, gamma), 10_000);
        arm.eff_reward_q12 = @intCast(disc_rew + @as(i128, reward_q12));
        arm.total_pulls +|= 1;

        const x = encodeFeatures(f, self.cfg);
        const pred_q12 = predictArmQ12(arm, x);
        const err_q12: i64 = @min(@max(@as(i64, reward_q12) - pred_q12, -32_768), 32_768);
        const bias_delta: i32 = @intCast(@divTrunc(err_q12 * self.cfg.step_size_q12, q12_one));
        const bias_lambda: i32 = @divTrunc(self.cfg.l1_lambda_q12, 2);
        arm.bias_q12 = softShrink(arm.bias_q12 +| bias_delta, bias_lambda);

        for (0..feature_count) |i| {
            const grad: i64 = @divTrunc(err_q12 * @as(i64, x[i]), q12_one);
            const delta: i32 = @intCast(@divTrunc(grad * self.cfg.step_size_q12, q12_one));
            arm.weights[i] = softShrink(arm.weights[i] +| delta, self.cfg.l1_lambda_q12);
        }

        // Track best empirical winning arm for persistence and startup promotion.
        self.promoted_k = self.bestEmpiricalArm();
    }

    /// Returns the empirically strongest arm across measured arms (`0` when native wins).
    pub fn bestEmpiricalArm(self: *const VerifyWidthBandit) u8 {
        var best_k: u8 = 0;
        var best_mean: i64 = armMeanQ12(&self.arms[0]);
        var k: u8 = 1;
        while (k <= self.cfg.max_k) : (k += 1) {
            if (self.arms[k].total_pulls == 0) continue;
            const m = armMeanQ12(&self.arms[k]);
            if (m > best_mean) {
                best_mean = m;
                best_k = k;
            }
        }
        return best_k;
    }

    /// Allocates per-request verify widths under shared row budget `P`, respecting rollback state.
    pub fn allocateForBatch(
        self: *const VerifyWidthBandit,
        streams: []const BatchStreamInput,
        target_row_budget: u32,
        min_marginal_gain_bps: u16,
        out_widths: []u16,
    ) BanditError!BatchAllocSummary {
        const cap_w: u16 = if (self.floor_state == .rolled_back_native)
            1
        else
            @as(u16, self.cfg.max_k) + 1;
        return allocateBatchVerifyWidthsCapped(
            streams,
            target_row_budget,
            min_marginal_gain_bps,
            cap_w,
            out_widths,
        );
    }

    fn triggerRollback(self: *VerifyWidthBandit) void {
        self.resetArms();
        self.floor_state = .rolled_back_native;
        self.rollback_count +|= 1;
    }

    fn computeRewardQ12(self: *const VerifyWidthBandit, observed_mtps: u64) i32 {
        if (observed_mtps == 0) return -q12_one;
        if (self.native_floor_mtps == 0) {
            const raw: i64 = @intCast(@min(observed_mtps / 100, 16_384));
            return @intCast(raw);
        }
        const diff: i128 = @as(i128, observed_mtps) - @as(i128, self.native_floor_mtps);
        const scaled: i128 = @divTrunc(diff * q12_one, @as(i128, self.native_floor_mtps));
        return @intCast(@min(@max(scaled, -16_384), 32_768));
    }

    fn scoreArm(self: *const VerifyWidthBandit, arm: *const ArmState, x: [feature_count]i32) i64 {
        const pred = predictArmQ12(arm, x);
        const denom: u64 = @max(std.math.sqrt(arm.eff_pulls_q12 + @as(u64, @intCast(q12_one))), 1);
        const bonus: i64 = @intCast((@as(u64, @intCast(self.cfg.explore_c_q12)) * 64) / denom);
        return pred + bonus;
    }
};

fn predictArmQ12(arm: *const ArmState, x: [feature_count]i32) i64 {
    var acc: i64 = @as(i64, arm.bias_q12) * q12_one;
    for (0..feature_count) |i| {
        acc += @as(i64, arm.weights[i]) * @as(i64, x[i]);
    }
    return @divTrunc(acc, q12_one);
}

fn armMeanQ12(arm: *const ArmState) i64 {
    if (arm.eff_pulls_q12 == 0) return 0;
    return @intCast(@divTrunc(@as(i128, arm.eff_reward_q12) * q12_one, @as(i128, arm.eff_pulls_q12)));
}

fn ewmaU64(prev: u64, sample: u64, alpha_bps: u16) u64 {
    const a: u128 = @min(alpha_bps, 10_000);
    const num: u128 = a * @as(u128, sample) + (10_000 - a) * @as(u128, prev);
    return @intCast(num / 10_000);
}

/// Updates one stream's EWMA per-draft-token survival rate in basis points (`0..10000`).
pub fn updateSurvivalEwmaBps(prev_bps: u16, accepted_drafts: u32, proposed_drafts: u32, alpha_bps: u16) u16 {
    if (proposed_drafts == 0) return @min(prev_bps, 10_000);
    const capped: u64 = @min(accepted_drafts, proposed_drafts);
    const sample_bps: u64 = (capped * 10_000) / @as(u64, proposed_drafts);
    const a: u64 = @min(alpha_bps, 10_000);
    const next: u64 = (a * sample_bps + (10_000 - a) * @as(u64, @min(prev_bps, 10_000))) / 10_000;
    return @intCast(@min(next, 10_000));
}

/// Per-request input for shared-budget speculative verification width allocation.
pub const BatchStreamInput = struct {
    stream_id: u64,
    survival_bps: u16,
    max_width: u16 = 9,
    repetition_loop_veto: bool = false,
    force_native: bool = false,
};

/// Summary returned by `allocateBatchVerifyWidths`.
pub const BatchAllocSummary = struct {
    streams_allocated: usize,
    total_rows_used: u32,
    expected_tokens_bps: u64,
};

/// Globally optimal greedy water-filling of verify widths `W_i` under shared target row budget `P`.
pub fn allocateBatchVerifyWidths(
    streams: []const BatchStreamInput,
    target_row_budget: u32,
    min_marginal_gain_bps: u16,
    out_widths: []u16,
) BanditError!BatchAllocSummary {
    return allocateBatchVerifyWidthsCapped(
        streams,
        target_row_budget,
        min_marginal_gain_bps,
        @as(u16, max_supported_k) + 1,
        out_widths,
    );
}

fn allocateBatchVerifyWidthsCapped(
    streams: []const BatchStreamInput,
    target_row_budget: u32,
    min_marginal_gain_bps: u16,
    global_max_width: u16,
    out_widths: []u16,
) BanditError!BatchAllocSummary {
    if (streams.len > max_batch_streams) return error.TooManyBatchStreams;
    if (out_widths.len < streams.len) return error.OutputBufferTooSmall;
    if (streams.len == 0) return .{ .streams_allocated = 0, .total_rows_used = 0, .expected_tokens_bps = 0 };
    if (target_row_budget < streams.len) return error.InsufficientRowBudget;

    var marginal: [max_batch_streams]u16 = @splat(0);
    var caps: [max_batch_streams]u16 = @splat(1);
    var expected_bps: u64 = 0;

    for (streams, 0..) |s, i| {
        out_widths[i] = 1;
        expected_bps += 10_000;
        const cap_i = @min(@max(s.max_width, 1), @max(global_max_width, 1));
        caps[i] = if (s.repetition_loop_veto or s.force_native) 1 else cap_i;
        marginal[i] = if (caps[i] > 1) @min(s.survival_bps, 10_000) else 0;
    }

    var used_rows: u32 = @intCast(streams.len);
    var remaining: u32 = target_row_budget - used_rows;
    while (remaining > 0) {
        var best_idx: ?usize = null;
        var best_gain: u16 = 0;
        for (streams, 0..) |s, i| {
            if (out_widths[i] >= caps[i]) continue;
            const g = marginal[i];
            if (g < min_marginal_gain_bps or g == 0) continue;
            if (best_idx) |cur| {
                const better_gain = g > best_gain;
                const tie_w = g == best_gain and out_widths[i] < out_widths[cur];
                const tie_id = g == best_gain and out_widths[i] == out_widths[cur] and
                    s.stream_id < streams[cur].stream_id;
                if (better_gain or tie_w or tie_id) {
                    best_idx = i;
                    best_gain = g;
                }
            } else {
                best_idx = i;
                best_gain = g;
            }
        }
        const chosen = best_idx orelse break;
        out_widths[chosen] += 1;
        used_rows += 1;
        remaining -= 1;
        expected_bps +|= best_gain;
        const p: u64 = @min(streams[chosen].survival_bps, 10_000);
        marginal[chosen] = @intCast((@as(u64, best_gain) * p) / 10_000);
    }

    return .{
        .streams_allocated = streams.len,
        .total_rows_used = used_rows,
        .expected_tokens_bps = expected_bps,
    };
}
