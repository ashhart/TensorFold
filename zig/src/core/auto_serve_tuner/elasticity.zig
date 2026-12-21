//! Little's-Law pool-turnover clock and throughput-elasticity adaptive concurrency controller.
const std = @import("std");

pub const ElasticityError = error{
    InvalidElasticityConfig,
};

/// Scale factor for one full pool turnover (`1_000_000` micro-turnovers = 1.0 turnover).
pub const turnover_unit: u64 = 1_000_000;

/// Pure-integer configuration for Little's-Law queuing and throughput-elasticity adaptation.
pub const ElasticityConfig = struct {
    min_cap: u32 = 1,
    max_cap: u32 = 256,
    initial_cap: u32 = 4,
    climb_taper_queued_bps: u16 = 1_000,
    max_climb_per_turnover_bps: u32 = 30_000,
    trim_queued_bps: u16 = 1_500,
    shed_queued_bps: u16 = 5_000,
    probe_min_ratio_bps: u16 = 11_500,
    probe_max_ratio_bps: u16 = 15_000,
    min_elasticity_bps: i32 = 3_000,
    throughput_drop_bps: u16 = 2_500,
    consecutive_drops_for_shed: u8 = 2,
    trim_step_bps: u16 = 1_500,
    shed_step_bps: u16 = 3_500,
    probe_window_turnovers: u64 = turnover_unit,
    cooldown_turnovers: u64 = turnover_unit,

    pub fn validate(self: ElasticityConfig) ElasticityError!void {
        if (self.min_cap == 0 or self.max_cap < self.min_cap) return error.InvalidElasticityConfig;
        if (self.initial_cap < self.min_cap or self.initial_cap > self.max_cap) {
            return error.InvalidElasticityConfig;
        }
        if (self.climb_taper_queued_bps == 0 or self.climb_taper_queued_bps >= self.trim_queued_bps) {
            return error.InvalidElasticityConfig;
        }
        if (self.trim_queued_bps >= self.shed_queued_bps) return error.InvalidElasticityConfig;
        if (self.max_climb_per_turnover_bps <= 10_000) return error.InvalidElasticityConfig;
        if (self.probe_min_ratio_bps <= 10_000 or self.probe_max_ratio_bps < self.probe_min_ratio_bps) {
            return error.InvalidElasticityConfig;
        }
        if (self.min_elasticity_bps <= 0 or self.min_elasticity_bps > 10_000) {
            return error.InvalidElasticityConfig;
        }
        if (self.throughput_drop_bps == 0 or self.throughput_drop_bps >= 10_000) {
            return error.InvalidElasticityConfig;
        }
        if (self.consecutive_drops_for_shed == 0) return error.InvalidElasticityConfig;
        if (self.trim_step_bps == 0 or self.trim_step_bps >= 10_000) return error.InvalidElasticityConfig;
        if (self.shed_step_bps == 0 or self.shed_step_bps >= 10_000) return error.InvalidElasticityConfig;
        if (self.probe_window_turnovers == 0) return error.InvalidElasticityConfig;
    }
};

/// Live serving concurrency and throughput observation fed into `ElasticityController`.
pub const ElasticitySample = struct {
    inflight: u32,
    waiting: u32,
    tok_per_s: u64,
    completions_since_last: u32 = 0,
};

/// Action chosen by one elasticity controller update; never cancels active running streams.
pub const ElasticityAction = enum(u8) {
    hold = 0,
    probe_started = 1,
    probe_pending = 2,
    probe_kept = 3,
    probe_reverted = 4,
    trim_cap = 5,
    shed_backoff = 6,
};

/// Structured output emitted on every `observe` step for telemetry and admission caps.
pub const ElasticityDecision = struct {
    action: ElasticityAction,
    concurrency_cap: u32,
    queued_share_bps: u32,
    elasticity_bps: ?i32 = null,
    turnover_micro: u64,
    consecutive_drop_count: u8,
};

/// Computes Little's-Law `queued_share = waiting / max(inflight, 1)` in basis points (`10000 = 100%`).
pub fn queuedShareBps(waiting: u32, inflight: u32) u32 {
    const denom: u64 = @max(inflight, 1);
    const scaled: u64 = (@as(u64, waiting) * 10_000) / denom;
    return @intCast(@min(scaled, std.math.maxInt(u32)));
}

/// Computes `round(1_000_000 * ln(num / den))` in pure integer arithmetic with <1e-5 error.
pub fn lnMicro(num: u64, den: u64) i64 {
    if (num == 0 or den == 0 or num == den) return 0;
    if (num < den) return -lnMicro(den, num);
    const n: u128 = num;
    const d: u128 = den;
    const bn: u8 = 128 - @as(u8, @intCast(@clz(n)));
    const bd: u8 = 128 - @as(u8, @intCast(@clz(d)));
    var k: u7 = @intCast(bn - bd);
    if ((d << k) > n) k -= 1;
    const d_scaled: u128 = d << k;
    const s: u128 = 1_000_000_000;
    const x: u128 = ((n - d_scaled) * s) / (n + d_scaled);
    const x2: u128 = (x * x) / s;
    const x3: u128 = (x2 * x) / s;
    const x5: u128 = (x3 * x2) / s;
    const x7: u128 = (x5 * x2) / s;
    const x9: u128 = (x7 * x2) / s;
    const ln_r_nano: u128 = 2 * (x + x3 / 3 + x5 / 5 + x7 / 7 + x9 / 9);
    const total_nano: u128 = @as(u128, k) * 693_147_181 + ln_r_nano;
    return @intCast((total_nano + 500) / 1000);
}

/// Computes throughput elasticity `d ln(tok/s) / d ln(inflight)` scaled by 10_000 (`3000 = 0.30`).
pub fn throughputElasticityBps(
    old_tok_s: u64,
    new_tok_s: u64,
    old_inflight: u32,
    new_inflight: u32,
) ?i32 {
    if (old_tok_s == 0 or new_tok_s == 0 or old_inflight == 0 or new_inflight == 0) return null;
    if (new_inflight == old_inflight) return null;
    const d_ln_t: i128 = lnMicro(new_tok_s, old_tok_s);
    const d_ln_c: i128 = lnMicro(new_inflight, old_inflight);
    if (d_ln_c == 0) return null;
    const scaled = @divTrunc(d_ln_t * 10_000, d_ln_c);
    const lo: i128 = std.math.minInt(i32);
    const hi: i128 = std.math.maxInt(i32);
    return @intCast(@min(@max(scaled, lo), hi));
}

/// Tapered climb multiplier in bps: `max_climb` at 0% queued share tapering linearly to 10_000 at taper.
pub fn taperedClimbRatioBps(cfg: ElasticityConfig, queued_share_bps: u32) u32 {
    if (queued_share_bps >= cfg.climb_taper_queued_bps) return 10_000;
    const remain: u64 = @as(u64, cfg.climb_taper_queued_bps) - @as(u64, queued_share_bps);
    const span: u64 = cfg.max_climb_per_turnover_bps - 10_000;
    const added: u64 = (span * remain) / @as(u64, cfg.climb_taper_queued_bps);
    return @intCast(10_000 + added);
}

const ProbeState = struct {
    baseline_cap: u32,
    baseline_inflight: u32,
    baseline_tok_s: u64,
    probe_cap: u32,
    started_turnover_micro: u64,
};

/// Adaptive concurrency controller driven by Little's-Law queue share and throughput elasticity.
pub const ElasticityController = struct {
    cfg: ElasticityConfig,
    cap: u32,
    turnover_micro: u64 = 0,
    cooldown_until_turnover: u64 = 0,
    prev_tok_s: u64 = 0,
    consecutive_drops: u8 = 0,
    probe: ?ProbeState = null,
    probes_started: u64 = 0,
    probes_kept: u64 = 0,
    probes_reverted: u64 = 0,
    trims: u64 = 0,
    sheds: u64 = 0,

    pub fn init(cfg: ElasticityConfig) ElasticityError!ElasticityController {
        try cfg.validate();
        return .{ .cfg = cfg, .cap = cfg.initial_cap };
    }

    /// Advances the pool-turnover clock by `+1 / max(inflight, 1)` per completed request.
    pub fn recordCompletion(self: *ElasticityController, inflight: u32) void {
        const step: u64 = turnover_unit / @as(u64, @max(inflight, 1));
        self.turnover_micro +|= @max(step, 1);
    }

    /// Evaluates one telemetry sample under shed -> trim -> elasticity-probe -> tapered-climb order.
    pub fn observe(self: *ElasticityController, s: ElasticitySample) ElasticityDecision {
        if (s.completions_since_last > 0) {
            const per = @max(turnover_unit / @as(u64, @max(s.inflight, 1)), 1);
            self.turnover_micro +|= @as(u64, s.completions_since_last) * per;
        }
        const q_bps = queuedShareBps(s.waiting, s.inflight);
        const dropped = self.updateThroughputDropStreak(s.tok_per_s);

        // Highest priority: shed/backoff above 50% queued share or 2 consecutive -25% drops.
        if (q_bps > self.cfg.shed_queued_bps or dropped) {
            self.probe = null;
            self.cap = self.reducedCap(self.cfg.shed_step_bps);
            self.cooldown_until_turnover = self.turnover_micro +| self.cfg.cooldown_turnovers;
            self.sheds +|= 1;
            return self.makeDecision(.shed_backoff, q_bps, null);
        }

        // Second priority: gentle cap trim above 15% queued share without cancelling active streams.
        if (q_bps > self.cfg.trim_queued_bps) {
            self.probe = null;
            self.cap = self.reducedCap(self.cfg.trim_step_bps);
            self.trims +|= 1;
            return self.makeDecision(.trim_cap, q_bps, null);
        }

        // Evaluate an active upward probe once a full turnover window has elapsed.
        if (self.probe) |p| {
            if (self.turnover_micro < p.started_turnover_micro +| self.cfg.probe_window_turnovers) {
                return self.makeDecision(.probe_pending, q_bps, null);
            }
            const eff_inflight = @max(s.inflight, p.probe_cap);
            const elast = throughputElasticityBps(
                p.baseline_tok_s,
                s.tok_per_s,
                @max(p.baseline_inflight, 1),
                eff_inflight,
            );
            self.probe = null;
            if (elast) |e_bps| {
                if (e_bps >= self.cfg.min_elasticity_bps) {
                    self.probes_kept +|= 1;
                    return self.makeDecision(.probe_kept, q_bps, e_bps);
                }
            }
            self.cap = p.baseline_cap;
            self.cooldown_until_turnover = self.turnover_micro +| self.cfg.cooldown_turnovers;
            self.probes_reverted +|= 1;
            return self.makeDecision(.probe_reverted, q_bps, elast);
        }

        // Neutral band [10%, 15%], cooldown, saturation, or zero throughput: hold steady.
        if (q_bps >= self.cfg.climb_taper_queued_bps or
            self.turnover_micro < self.cooldown_until_turnover or
            self.cap >= self.cfg.max_cap or
            s.tok_per_s == 0)
        {
            return self.makeDecision(.hold, q_bps, null);
        }

        // Healthy low-queue regime: launch a tapered elasticity probe clamped into [1.15x, 1.50x].
        const next_cap = self.computeProbeCap(q_bps);
        if (next_cap <= self.cap) return self.makeDecision(.hold, q_bps, null);

        self.probe = .{
            .baseline_cap = self.cap,
            .baseline_inflight = @max(s.inflight, self.cap),
            .baseline_tok_s = s.tok_per_s,
            .probe_cap = next_cap,
            .started_turnover_micro = self.turnover_micro,
        };
        self.cap = next_cap;
        self.probes_started +|= 1;
        return self.makeDecision(.probe_started, q_bps, null);
    }

    fn updateThroughputDropStreak(self: *ElasticityController, tok_per_s: u64) bool {
        defer if (tok_per_s > 0) {
            self.prev_tok_s = tok_per_s;
        };
        if (self.prev_tok_s == 0 or tok_per_s == 0) {
            self.consecutive_drops = 0;
            return false;
        }
        const floor_num: u128 = @as(u128, self.prev_tok_s) * @as(u128, 10_000 - self.cfg.throughput_drop_bps);
        if (@as(u128, tok_per_s) * 10_000 <= floor_num) {
            self.consecutive_drops +|= 1;
        } else {
            self.consecutive_drops = 0;
        }
        return self.consecutive_drops >= self.cfg.consecutive_drops_for_shed;
    }

    fn reducedCap(self: *const ElasticityController, drop_bps: u16) u32 {
        if (self.cap <= self.cfg.min_cap) return self.cfg.min_cap;
        const kept: u64 = (@as(u64, self.cap) * @as(u64, 10_000 - drop_bps)) / 10_000;
        const lowered: u32 = @min(@as(u32, @intCast(kept)), self.cap - 1);
        return @max(lowered, self.cfg.min_cap);
    }

    fn computeProbeCap(self: *const ElasticityController, queued_share_bps: u32) u32 {
        const taper_ratio = taperedClimbRatioBps(self.cfg, queued_share_bps);
        const clamped_ratio = @min(
            @max(taper_ratio, @as(u32, self.cfg.probe_min_ratio_bps)),
            @as(u32, self.cfg.probe_max_ratio_bps),
        );
        const scaled: u64 = (@as(u64, self.cap) * @as(u64, clamped_ratio) + 9_999) / 10_000;
        const raised: u32 = @max(@as(u32, @intCast(@min(scaled, self.cfg.max_cap))), self.cap + 1);
        return @min(raised, self.cfg.max_cap);
    }

    fn makeDecision(
        self: *const ElasticityController,
        action: ElasticityAction,
        queued_share_bps: u32,
        elasticity_bps: ?i32,
    ) ElasticityDecision {
        return .{
            .action = action,
            .concurrency_cap = self.cap,
            .queued_share_bps = queued_share_bps,
            .elasticity_bps = elasticity_bps,
            .turnover_micro = self.turnover_micro,
            .consecutive_drop_count = self.consecutive_drops,
        };
    }
};
