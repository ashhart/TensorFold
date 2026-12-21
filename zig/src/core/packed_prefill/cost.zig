//! Empirical per-shape latency tracker and MoE bandwidth-amortization break-even selector for packed prefill.
const std = @import("std");
const cohort = @import("cohort.zig");

pub const PackedShape = cohort.PackedShape;

pub const max_tracked_shapes: usize = 32;
pub const solo_bucket_count: usize = 8;

/// Analytical hardware and MoE weight-read model used as the cold-start prior before empirical samples arrive.
pub const CostModel = struct {
    dense_weight_us: f64 = 180.0,
    moe_weight_us: f64 = 920.0,
    num_experts: u32 = 64,
    top_k: u32 = 8,
    token_compute_us: f64 = 0.75,
    kv_read_us_per_tok: f64 = 0.04,
    dispatch_overhead_us: f64 = 25.0,
    packed_extra_overhead_us: f64 = 18.0,
    padded_compute: bool = true,
    min_gain_bps: u16 = 500,

    /// Bandwidth-bound MoE model preset (weight reads dominate small-token prefill up to ~512-1024 tokens).
    pub fn moeBandwidthBound() CostModel {
        return .{};
    }

    /// Bandwidth-bound dense model preset where all weights activate even for a single token.
    pub fn denseBandwidthBound() CostModel {
        return .{
            .dense_weight_us = 850.0,
            .moe_weight_us = 0.0,
            .num_experts = 1,
            .top_k = 1,
            .token_compute_us = 0.90,
            .kv_read_us_per_tok = 0.04,
            .dispatch_overhead_us = 20.0,
            .packed_extra_overhead_us = 15.0,
            .padded_compute = true,
            .min_gain_bps = 500,
        };
    }

    /// Compute-bound preset where solo prefill saturates compute early and packing rarely amortizes overhead.
    pub fn computeBound() CostModel {
        return .{
            .dense_weight_us = 40.0,
            .moe_weight_us = 20.0,
            .num_experts = 8,
            .top_k = 2,
            .token_compute_us = 4.5,
            .kv_read_us_per_tok = 0.05,
            .dispatch_overhead_us = 10.0,
            .packed_extra_overhead_us = 35.0,
            .padded_compute = true,
            .min_gain_bps = 500,
        };
    }

    /// Expected fraction of routed MoE experts touched by `tokens` via coupon-collector occupancy 1 - (1 - k/E)^T.
    pub fn activeExpertFraction(self: CostModel, tokens: u32) f64 {
        if (tokens == 0 or self.num_experts == 0 or self.top_k == 0) return 0.0;
        if (self.top_k >= self.num_experts) return 1.0;
        const p_miss = 1.0 - (@as(f64, @floatFromInt(self.top_k)) / @as(f64, @floatFromInt(self.num_experts)));
        const exponent: f64 = @floatFromInt(@min(tokens, 4096));
        const miss_all = std.math.pow(f64, p_miss, exponent);
        return std.math.clamp(1.0 - miss_all, 0.0, 1.0);
    }

    /// Prior latency estimate in microseconds for a single solo B=1 prefill pass.
    pub fn estimateSoloUs(self: CostModel, uncached_tokens: u32, cached_tokens: u32) f64 {
        const t_f: f64 = @floatFromInt(uncached_tokens);
        const c_f: f64 = @floatFromInt(cached_tokens);
        const weight_us = self.dense_weight_us + self.moe_weight_us * self.activeExpertFraction(uncached_tokens);
        const compute_us = self.token_compute_us * t_f;
        const kv_us = self.kv_read_us_per_tok * (c_f + 0.5 * t_f);
        return @max(1.0, self.dispatch_overhead_us + weight_us + compute_us + kv_us);
    }

    /// Prior latency estimate in microseconds for one packed prefill pass under `shape`.
    pub fn estimatePackedUs(
        self: CostModel,
        shape: PackedShape,
        active_tokens: u32,
        total_cached: u32,
        lane_count: u16,
    ) f64 {
        const eff_tokens: u32 = if (self.padded_compute) @max(active_tokens, shape.packed_tokens) else active_tokens;
        const eff_f: f64 = @floatFromInt(eff_tokens);
        const active_f: f64 = @floatFromInt(active_tokens);
        const cached_f: f64 = @floatFromInt(total_cached);
        const lanes_f: f64 = @floatFromInt(lane_count);
        const weight_us = self.dense_weight_us + self.moe_weight_us * self.activeExpertFraction(active_tokens);
        const compute_us = self.token_compute_us * eff_f;
        const kv_us = self.kv_read_us_per_tok * (cached_f + 0.5 * active_f);
        const overhead_us = self.dispatch_overhead_us + self.packed_extra_overhead_us + 0.5 * lanes_f;
        return @max(1.0, overhead_us + weight_us + compute_us + kv_us);
    }
};

pub const Source = enum { analytical, blended, empirical };

pub const Decision = struct {
    should_pack: bool,
    packed_us: f64,
    serial_us: f64,
    speedup_ratio: f64,
    source: Source,
};

pub const EmaEntry = struct {
    ema_us: f64 = 0.0,
    samples: u32 = 0,
    min_us: f64 = 0.0,
    max_us: f64 = 0.0,

    pub fn observe(self: *EmaEntry, sample_us: f64, alpha: f64) void {
        if (!std.math.isFinite(sample_us) or sample_us <= 0.0) return;
        const a = std.math.clamp(alpha, 0.05, 0.95);
        if (self.samples == 0) {
            self.ema_us = sample_us;
            self.min_us = sample_us;
            self.max_us = sample_us;
            self.samples = 1;
            return;
        }
        self.ema_us = a * sample_us + (1.0 - a) * self.ema_us;
        self.min_us = @min(self.min_us, sample_us);
        self.max_us = @max(self.max_us, sample_us);
        self.samples +|= 1;
    }
};

/// Empirical per-shape and per-bucket solo EMA tracker coupled with the MoE bandwidth-amortization prior.
pub const CostTracker = struct {
    model: CostModel = .{},
    alpha: f64 = 0.25,
    warmup_samples: u32 = 4,
    shape_ema: [max_tracked_shapes]EmaEntry = @splat(.{}),
    solo_ema: [solo_bucket_count]EmaEntry = @splat(.{}),

    pub fn init(model: CostModel) CostTracker {
        return .{ .model = model };
    }

    pub fn reset(self: *CostTracker) void {
        self.shape_ema = @splat(.{});
        self.solo_ema = @splat(.{});
    }

    /// Maps an uncached token count to one of 8 power-of-two solo latency buckets.
    pub fn soloBucket(tokens: u32) usize {
        if (tokens <= 16) return 0;
        if (tokens <= 32) return 1;
        if (tokens <= 64) return 2;
        if (tokens <= 128) return 3;
        if (tokens <= 256) return 4;
        if (tokens <= 512) return 5;
        if (tokens <= 1024) return 6;
        return 7;
    }

    /// Records a measured solo B=1 prefill duration in nanoseconds.
    pub fn observeSolo(self: *CostTracker, uncached_tokens: u32, elapsed_ns: u64) void {
        if (uncached_tokens == 0 or elapsed_ns == 0) return;
        const us = @as(f64, @floatFromInt(elapsed_ns)) / 1000.0;
        self.solo_ema[soloBucket(uncached_tokens)].observe(us, self.alpha);
    }

    /// Records a measured packed prefill duration in nanoseconds for `shape_id`.
    pub fn observePacked(self: *CostTracker, shape_id: u16, active_tokens: u32, lane_count: u16, elapsed_ns: u64) void {
        if (active_tokens == 0 or lane_count < 2 or elapsed_ns == 0) return;
        if (shape_id >= max_tracked_shapes) return;
        const us = @as(f64, @floatFromInt(elapsed_ns)) / 1000.0;
        self.shape_ema[shape_id].observe(us, self.alpha);
    }

    /// Blends prior solo prediction with empirical solo bucket EMA as samples accumulate.
    pub fn predictSoloUs(self: *const CostTracker, uncached_tokens: u32, cached_tokens: u32) f64 {
        const prior = self.model.estimateSoloUs(uncached_tokens, cached_tokens);
        const entry = self.solo_ema[soloBucket(uncached_tokens)];
        return blend(prior, entry, self.warmup_samples);
    }

    /// Blends prior packed prediction with empirical per-shape EMA as samples accumulate.
    pub fn predictPackedUs(
        self: *const CostTracker,
        shape: PackedShape,
        active_tokens: u32,
        total_cached: u32,
        lane_count: u16,
    ) f64 {
        const prior = self.model.estimatePackedUs(shape, active_tokens, total_cached, lane_count);
        if (shape.id >= max_tracked_shapes) return prior;
        return blend(prior, self.shape_ema[shape.id], self.warmup_samples);
    }

    /// Decides whether running `lane_lens` in packed `shape` strictly beats serial sum(B=1) by `min_gain_bps`.
    pub fn evaluate(
        self: *const CostTracker,
        shape: PackedShape,
        lane_lens: []const u32,
        lane_cached: []const u32,
    ) Decision {
        if (lane_lens.len < 2 or lane_lens.len != lane_cached.len or !shape.isValid()) {
            return .{ .should_pack = false, .packed_us = 0.0, .serial_us = 0.0, .speedup_ratio = 0.0, .source = .analytical };
        }
        var active_tokens: u32 = 0;
        var total_cached: u32 = 0;
        var serial_us: f64 = 0.0;
        var solo_emp_all = true;
        var any_samples = false;
        for (lane_lens, lane_cached) |len, cached| {
            if (len == 0 or len > shape.max_req_tokens) {
                return .{ .should_pack = false, .packed_us = 0.0, .serial_us = 0.0, .speedup_ratio = 0.0, .source = .analytical };
            }
            active_tokens = std.math.add(u32, active_tokens, len) catch {
                return .{ .should_pack = false, .packed_us = 0.0, .serial_us = 0.0, .speedup_ratio = 0.0, .source = .analytical };
            };
            total_cached +|= cached;
            serial_us += self.predictSoloUs(len, cached);
            const bucket = self.solo_ema[soloBucket(len)];
            if (bucket.samples > 0) any_samples = true;
            if (bucket.samples < self.warmup_samples) solo_emp_all = false;
        }
        if (active_tokens > shape.packed_tokens) {
            return .{ .should_pack = false, .packed_us = 0.0, .serial_us = serial_us, .speedup_ratio = 0.0, .source = .analytical };
        }
        const lane_count: u16 = @intCast(lane_lens.len);
        const packed_us = self.predictPackedUs(shape, active_tokens, total_cached, lane_count);
        const shape_samples: u32 = if (shape.id < max_tracked_shapes) self.shape_ema[shape.id].samples else 0;
        if (shape_samples > 0) any_samples = true;
        const source: Source = if (solo_emp_all and shape_samples >= self.warmup_samples)
            .empirical
        else if (any_samples)
            .blended
        else
            .analytical;
        const margin = 1.0 + (@as(f64, @floatFromInt(self.model.min_gain_bps)) / 10000.0);
        const speedup = if (packed_us > 0.0) serial_us / packed_us else 0.0;
        const should_pack = std.math.isFinite(packed_us) and std.math.isFinite(serial_us) and
            packed_us > 0.0 and (packed_us * margin <= serial_us);
        return .{
            .should_pack = should_pack,
            .packed_us = packed_us,
            .serial_us = serial_us,
            .speedup_ratio = speedup,
            .source = source,
        };
    }

    /// Returns the empirical entry for a tracked shape id, or null if out of range.
    pub fn shapeEntry(self: *const CostTracker, shape_id: u16) ?EmaEntry {
        if (shape_id >= max_tracked_shapes) return null;
        return self.shape_ema[shape_id];
    }
};

fn blend(prior: f64, entry: EmaEntry, warmup: u32) f64 {
    if (entry.samples == 0) return prior;
    if (warmup == 0 or entry.samples >= warmup) return entry.ema_us;
    const w = @as(f64, @floatFromInt(entry.samples)) / @as(f64, @floatFromInt(warmup));
    return w * entry.ema_us + (1.0 - w) * prior;
}
