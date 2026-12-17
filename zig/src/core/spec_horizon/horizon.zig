//! Concurrency-aware adaptive speculative verify-depth EMA controller (100% lossless draft horizon selection).

const std = @import("std");

pub const min_concurrency: u16 = 1;
pub const max_concurrency: u16 = 256;
pub const max_supported_depth: u16 = 64;

pub const Error = error{
    InvalidAlpha,
    InvalidMaxDepth,
    InvalidConcurrency,
    InvalidRoofline,
    InvalidHysteresis,
    InvalidObservation,
    InvalidPrior,
};

/// Per-request content hint supplying the initial EMA acceptance prior before observations arrive.
pub const ContentType = enum {
    code,
    json,
    prose,
    unknown,

    /// Deterministic initial acceptance prior for each content category.
    pub fn initialPrior(self: ContentType) f64 {
        return switch (self) {
            .json => 0.90,
            .code => 0.85,
            .prose => 0.62,
            .unknown => 0.50,
        };
    }
};

/// Concurrency roofline model relating batch size C and draft depth k to normalized verify and draft costs.
pub const Roofline = struct {
    ridge_rows: f64 = 32.0,
    draft_base_cost: f64 = 0.04,
    draft_step_cost: f64 = 0.03,
    min_speedup_margin: f64 = 0.02,

    /// Reject non-finite or out-of-range roofline parameters.
    pub fn validate(self: Roofline) Error!void {
        if (!std.math.isFinite(self.ridge_rows) or self.ridge_rows <= 0.0) return error.InvalidRoofline;
        if (!std.math.isFinite(self.draft_base_cost) or self.draft_base_cost < 0.0) return error.InvalidRoofline;
        if (!std.math.isFinite(self.draft_step_cost) or self.draft_step_cost < 0.0) return error.InvalidRoofline;
        if (!std.math.isFinite(self.min_speedup_margin) or self.min_speedup_margin < 0.0) return error.InvalidRoofline;
    }

    /// Target verify cost ratio for verifying `depth + 1` rows vs 1 decode row at active batch concurrency `C`.
    pub fn verifyCostRatio(self: Roofline, concurrency: u16, depth: u16) Error!f64 {
        try self.validate();
        try validateConcurrency(concurrency);
        if (depth == 0) return 1.0;
        const c: f64 = @floatFromInt(concurrency);
        const k: f64 = @floatFromInt(depth);
        const marginal_slope = c / (self.ridge_rows + c);
        return 1.0 + k * marginal_slope;
    }

    /// Total normalized round cost (target verify plus drafter overhead) relative to plain `k = 0` decode.
    pub fn roundCostRatio(self: Roofline, concurrency: u16, depth: u16) Error!f64 {
        const verify_ratio = try self.verifyCostRatio(concurrency, depth);
        if (depth == 0) return 1.0;
        const k: f64 = @floatFromInt(depth);
        return verify_ratio + self.draft_base_cost + k * self.draft_step_cost;
    }

    /// Expected emitted tokens per round under geometric acceptance `p` over `depth` drafts plus target token.
    pub fn expectedTokens(acceptance_rate: f64, depth: u16) Error!f64 {
        if (!std.math.isFinite(acceptance_rate) or acceptance_rate < 0.0 or acceptance_rate > 1.0) {
            return error.InvalidPrior;
        }
        var total: f64 = 1.0;
        var term: f64 = 1.0;
        var i: u16 = 0;
        while (i < depth) : (i += 1) {
            term *= acceptance_rate;
            total += term;
        }
        return total;
    }

    /// Expected throughput speedup (`expected_tokens / round_cost_ratio`) vs plain `k = 0` decode.
    pub fn expectedSpeedup(self: Roofline, acceptance_rate: f64, concurrency: u16, depth: u16) Error!f64 {
        const tokens = try expectedTokens(acceptance_rate, depth);
        const cost = try self.roundCostRatio(concurrency, depth);
        return tokens / cost;
    }
};

/// Tuning parameters for the EMA acceptance tracker, concurrency roofline, and anti-oscillation guards.
pub const Config = struct {
    alpha: f64 = 0.35,
    max_depth: u16 = 8,
    dwell_rounds: u16 = 2,
    hysteresis_margin: f64 = 0.03,
    zero_probe_interval: u16 = 0,
    roofline: Roofline = .{},

    /// Validate all controller bounds before initialization or raw optimization.
    pub fn validate(self: Config) Error!void {
        if (!std.math.isFinite(self.alpha) or self.alpha <= 0.0 or self.alpha > 1.0) return error.InvalidAlpha;
        if (self.max_depth > max_supported_depth) return error.InvalidMaxDepth;
        if (!std.math.isFinite(self.hysteresis_margin) or self.hysteresis_margin < 0.0) {
            return error.InvalidHysteresis;
        }
        try self.roofline.validate();
    }
};

/// Reason explaining why a draft depth was kept, shifted, safety-downshifted, or probed.
pub const TransitionReason = enum {
    initial,
    hold_optimal,
    hold_dwell,
    hold_hysteresis,
    shift_optimal,
    safety_downshift,
    probe,
    capped_zero,
};

/// Immutable per-round horizon recommendation; never mutates verification math or greedy sampling.
pub const Decision = struct {
    draft_depth: u16,
    raw_optimal_depth: u16,
    concurrency: u16,
    ema_acceptance: f64,
    expected_tokens: f64,
    verify_cost_ratio: f64,
    round_cost_ratio: f64,
    expected_speedup: f64,
    reason: TransitionReason,
};

/// Cumulative deterministic telemetry recorded by one controller instance.
pub const Telemetry = struct {
    rounds_observed: u64 = 0,
    draft_tokens_proposed: u64 = 0,
    draft_tokens_accepted: u64 = 0,
    depth_changes: u64 = 0,
    safety_downshifts: u64 = 0,
    zero_depth_rounds: u64 = 0,
    probe_rounds: u64 = 0,
};

/// Stateful per-request EMA controller selecting optimal draft depth in `[0, max_depth]`.
pub const Controller = struct {
    config: Config,
    content_type: ContentType,
    ema_acceptance: f64,
    current_depth: u16,
    rounds_at_depth: u16,
    zero_streak: u16,
    telemetry: Telemetry,

    /// Create a controller seeded from `content_type.initialPrior()` and sized for `initial_concurrency`.
    pub fn init(config: Config, content_type: ContentType, initial_concurrency: u16) Error!Controller {
        return initWithPrior(config, content_type, content_type.initialPrior(), initial_concurrency);
    }

    /// Create a controller with an explicit validated initial acceptance prior in `[0.0, 1.0]`.
    pub fn initWithPrior(
        config: Config,
        content_type: ContentType,
        initial_prior: f64,
        initial_concurrency: u16,
    ) Error!Controller {
        try config.validate();
        try validateConcurrency(initial_concurrency);
        if (!std.math.isFinite(initial_prior) or initial_prior < 0.0 or initial_prior > 1.0) {
            return error.InvalidPrior;
        }
        const initial_depth = try rawOptimalDepth(config, initial_prior, initial_concurrency);
        return .{
            .config = config,
            .content_type = content_type,
            .ema_acceptance = initial_prior,
            .current_depth = initial_depth,
            .rounds_at_depth = 0,
            .zero_streak = 0,
            .telemetry = .{},
        };
    }

    /// Reset EMA, dwell state, and depth for a new request without re-allocating.
    pub fn reset(self: *Controller, content_type: ContentType, initial_concurrency: u16) Error!void {
        const fresh = try init(self.config, content_type, initial_concurrency);
        self.* = fresh;
    }

    /// Return the exact unconstrained roofline-optimal draft depth `k*` in `[0, config.max_depth]`.
    pub fn rawOptimalDepth(config: Config, acceptance_rate: f64, concurrency: u16) Error!u16 {
        try config.validate();
        try validateConcurrency(concurrency);
        if (!std.math.isFinite(acceptance_rate) or acceptance_rate < 0.0 or acceptance_rate > 1.0) {
            return error.InvalidPrior;
        }
        if (config.max_depth == 0) return 0;
        const min_draft_speedup = 1.0 + config.roofline.min_speedup_margin;
        var best_k: u16 = 0;
        var best_speedup: f64 = 1.0;
        var k: u16 = 1;
        while (k <= config.max_depth) : (k += 1) {
            const speedup = try config.roofline.expectedSpeedup(acceptance_rate, concurrency, k);
            if (best_k == 0) {
                if (speedup >= min_draft_speedup and speedup > best_speedup) {
                    best_k = k;
                    best_speedup = speedup;
                }
            } else if (speedup > best_speedup) {
                best_k = k;
                best_speedup = speedup;
            }
        }
        return best_k;
    }

    /// Select the next round's draft depth using roofline optimality, safety downshift, dwell, and hysteresis.
    pub fn selectDepth(self: *Controller, concurrency: u16) Error!Decision {
        try validateConcurrency(concurrency);
        if (self.config.max_depth == 0) {
            self.current_depth = 0;
            return self.makeDecision(0, 0, concurrency, .capped_zero);
        }
        const raw_k = try rawOptimalDepth(self.config, self.ema_acceptance, concurrency);
        const cur_speedup = try self.config.roofline.expectedSpeedup(
            self.ema_acceptance,
            concurrency,
            self.current_depth,
        );
        const raw_speedup = try self.config.roofline.expectedSpeedup(self.ema_acceptance, concurrency, raw_k);

        if (self.current_depth > self.config.max_depth or (self.current_depth > 0 and cur_speedup < 1.0)) {
            if (raw_k != self.current_depth) {
                self.current_depth = raw_k;
                self.rounds_at_depth = 0;
                self.telemetry.depth_changes += 1;
                self.telemetry.safety_downshifts += 1;
            }
            return self.makeDecision(self.current_depth, raw_k, concurrency, .safety_downshift);
        }

        if (raw_k == self.current_depth) {
            if (self.current_depth == 0 and self.config.zero_probe_interval > 0 and
                self.zero_streak >= self.config.zero_probe_interval)
            {
                self.zero_streak = 0;
                self.telemetry.probe_rounds += 1;
                return self.makeDecision(1, raw_k, concurrency, .probe);
            }
            return self.makeDecision(self.current_depth, raw_k, concurrency, .hold_optimal);
        }

        if (self.rounds_at_depth < self.config.dwell_rounds) {
            return self.makeDecision(self.current_depth, raw_k, concurrency, .hold_dwell);
        }

        const required = cur_speedup * (1.0 + self.config.hysteresis_margin);
        const should_shift = if (self.config.hysteresis_margin == 0.0)
            raw_speedup >= cur_speedup
        else
            raw_speedup >= required;
        if (should_shift) {
            self.current_depth = raw_k;
            self.rounds_at_depth = 0;
            self.telemetry.depth_changes += 1;
            return self.makeDecision(self.current_depth, raw_k, concurrency, .shift_optimal);
        }
        return self.makeDecision(self.current_depth, raw_k, concurrency, .hold_hysteresis);
    }

    /// Update the bounded acceptance EMA after verifying one speculative or plain (`proposed == 0`) round.
    pub fn observeRound(self: *Controller, proposed: u16, accepted: u16) Error!void {
        if (accepted > proposed) return error.InvalidObservation;
        self.telemetry.rounds_observed += 1;
        self.rounds_at_depth = self.rounds_at_depth +| 1;
        if (proposed == 0) {
            self.telemetry.zero_depth_rounds += 1;
            self.zero_streak = self.zero_streak +| 1;
            return;
        }
        self.zero_streak = 0;
        self.telemetry.draft_tokens_proposed += proposed;
        self.telemetry.draft_tokens_accepted += accepted;
        const observed = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(proposed));
        const updated = (1.0 - self.config.alpha) * self.ema_acceptance + self.config.alpha * observed;
        self.ema_acceptance = std.math.clamp(updated, 0.0, 1.0);
    }

    /// Observe the finished round and immediately compute the next round's draft depth at `next_concurrency`.
    pub fn step(self: *Controller, proposed: u16, accepted: u16, next_concurrency: u16) Error!Decision {
        try self.observeRound(proposed, accepted);
        return self.selectDepth(next_concurrency);
    }

    /// Snapshot the initial decision corresponding to the controller's current state without mutating counters.
    pub fn peek(self: Controller, concurrency: u16) Error!Decision {
        const raw_k = try rawOptimalDepth(self.config, self.ema_acceptance, concurrency);
        const reason: TransitionReason = if (self.config.max_depth == 0) .capped_zero else .initial;
        return self.makeDecision(self.current_depth, raw_k, concurrency, reason);
    }

    fn makeDecision(
        self: Controller,
        chosen_depth: u16,
        raw_k: u16,
        concurrency: u16,
        reason: TransitionReason,
    ) Error!Decision {
        const exp_tokens = try Roofline.expectedTokens(self.ema_acceptance, chosen_depth);
        const verify_ratio = try self.config.roofline.verifyCostRatio(concurrency, chosen_depth);
        const cost_ratio = try self.config.roofline.roundCostRatio(concurrency, chosen_depth);
        return .{
            .draft_depth = chosen_depth,
            .raw_optimal_depth = raw_k,
            .concurrency = concurrency,
            .ema_acceptance = self.ema_acceptance,
            .expected_tokens = exp_tokens,
            .verify_cost_ratio = verify_ratio,
            .round_cost_ratio = cost_ratio,
            .expected_speedup = exp_tokens / cost_ratio,
            .reason = reason,
        };
    }
};

/// Validate active batch concurrency `C` within `[1, 256]`.
pub fn validateConcurrency(concurrency: u16) Error!void {
    if (concurrency < min_concurrency or concurrency > max_concurrency) {
        return error.InvalidConcurrency;
    }
}
