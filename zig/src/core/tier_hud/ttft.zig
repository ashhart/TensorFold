//! Split TTFT breakdown (queue wait, cache restore, prefill compute, first decode) with overflow-safe math.
const std = @import("std");

pub const ns_per_ms: f64 = 1_000_000.0;
pub const ns_per_sec: f64 = 1_000_000_000.0;

/// Phase that contributed the largest duration to time-to-first-token (ties break in enum declaration order).
pub const DominantPhase = enum {
    queue,
    cache_restore,
    prefill_compute,
    first_decode,

    pub fn label(self: DominantPhase) []const u8 {
        return switch (self) {
            .queue => "queue",
            .cache_restore => "cache_restore",
            .prefill_compute => "prefill_compute",
            .first_decode => "first_decode",
        };
    }
};

/// Raw nanosecond phase timings and prompt token counts for a single request's TTFT.
pub const TtftSample = struct {
    queue_wait_ns: u64 = 0,
    cache_restore_ns: u64 = 0,
    prefill_compute_ns: u64 = 0,
    first_decode_ns: u64 = 0,
    cached_tokens: u64 = 0,
    computed_tokens: u64 = 0,

    pub fn breakdown(self: TtftSample) TtftBreakdown {
        return computeBreakdown(self);
    }
};

/// Derived split-TTFT telemetry snapshot with exact overflow-safe totals and NaN/Inf-free rates.
pub const TtftBreakdown = struct {
    queue_wait_ns: u64 = 0,
    cache_restore_ns: u64 = 0,
    prefill_compute_ns: u64 = 0,
    first_decode_ns: u64 = 0,
    total_ttft_ns: u128 = 0,
    total_ttft_saturated: bool = false,
    cached_tokens: u64 = 0,
    computed_tokens: u64 = 0,
    total_tokens: u64 = 0,
    total_tokens_saturated: bool = false,
    cache_hit_pct: f64 = 0.0,
    effective_prefill_tok_s: f64 = 0.0,
    compute_prefill_tok_s: f64 = 0.0,
    dominant_phase: DominantPhase = .queue,

    pub fn queueWaitMs(self: TtftBreakdown) f64 {
        return nsToMs(self.queue_wait_ns);
    }

    pub fn cacheRestoreMs(self: TtftBreakdown) f64 {
        return nsToMs(self.cache_restore_ns);
    }

    pub fn prefillComputeMs(self: TtftBreakdown) f64 {
        return nsToMs(self.prefill_compute_ns);
    }

    pub fn firstDecodeMs(self: TtftBreakdown) f64 {
        return nsToMs(self.first_decode_ns);
    }

    pub fn totalTtftMs(self: TtftBreakdown) f64 {
        return nsToMs(self.total_ttft_ns);
    }
};

/// Zero-allocation running summary across TTFT samples.
pub const TtftAccumulator = struct {
    sample_count: u64 = 0,
    latest: TtftBreakdown = .{},
    cum_queue_wait_ns: u128 = 0,
    cum_cache_restore_ns: u128 = 0,
    cum_prefill_compute_ns: u128 = 0,
    cum_first_decode_ns: u128 = 0,
    cum_cached_tokens: u128 = 0,
    cum_computed_tokens: u128 = 0,
    // A full u64 sample count times four u64 phases fits exactly in u192.
    cum_total_ttft_ns: u192 = 0,
    min_total_ttft_ns: u128 = 0,
    max_total_ttft_ns: u128 = 0,
    dominant_counts: [4]u64 = .{ 0, 0, 0, 0 },

    pub fn record(self: *TtftAccumulator, sample: TtftSample) TtftBreakdown {
        const b = computeBreakdown(sample);
        self.latest = b;
        // Freeze the summary at a full sample counter so its sum and denominator always agree.
        if (self.sample_count == std.math.maxInt(u64)) return b;
        self.cum_total_ttft_ns += b.total_ttft_ns;
        self.cum_queue_wait_ns +|= sample.queue_wait_ns;
        self.cum_cache_restore_ns +|= sample.cache_restore_ns;
        self.cum_prefill_compute_ns +|= sample.prefill_compute_ns;
        self.cum_first_decode_ns +|= sample.first_decode_ns;
        self.cum_cached_tokens +|= sample.cached_tokens;
        self.cum_computed_tokens +|= sample.computed_tokens;
        if (self.sample_count == 0) {
            self.min_total_ttft_ns = b.total_ttft_ns;
            self.max_total_ttft_ns = b.total_ttft_ns;
        } else {
            self.min_total_ttft_ns = @min(self.min_total_ttft_ns, b.total_ttft_ns);
            self.max_total_ttft_ns = @max(self.max_total_ttft_ns, b.total_ttft_ns);
        }
        self.sample_count +|= 1;
        const idx = @backingInt(b.dominant_phase);
        self.dominant_counts[idx] +|= 1;
        return b;
    }

    pub fn dominantCount(self: *const TtftAccumulator, phase: DominantPhase) u64 {
        return self.dominant_counts[@backingInt(phase)];
    }

    /// Returns the mean in whole nanoseconds, rounded down.
    pub fn meanTotalTtftNs(self: *const TtftAccumulator) u128 {
        if (self.sample_count == 0) return 0;
        return @intCast(self.cum_total_ttft_ns / self.sample_count);
    }

    pub fn meanTotalTtftMs(self: *const TtftAccumulator) f64 {
        if (self.sample_count == 0) return 0.0;
        // Split the u192 sum into quotient and remainder so no conversion widens past u128.
        const q: u128 = @intCast(self.cum_total_ttft_ns / self.sample_count);
        const r: u64 = @intCast(self.cum_total_ttft_ns % self.sample_count);
        const mean_ns = @as(f64, @floatFromInt(q)) +
            @as(f64, @floatFromInt(r)) / @as(f64, @floatFromInt(self.sample_count));
        const mean_ms = sanitizeFiniteNonNeg(mean_ns / ns_per_ms);
        return std.math.clamp(mean_ms, nsToMs(self.min_total_ttft_ns), nsToMs(self.max_total_ttft_ns));
    }

    pub fn cumulativeCacheHitPct(self: *const TtftAccumulator) f64 {
        return ratioPctU128(self.cum_cached_tokens, self.cum_cached_tokens +| self.cum_computed_tokens);
    }
};

/// Canonicalizes non-finite, negative, or -0.0 values to +0.0.
pub fn sanitizeFiniteNonNeg(value: f64) f64 {
    if (!std.math.isFinite(value) or value <= 0.0) return 0.0;
    return value;
}

/// Converts a wide nanosecond duration to finite non-negative milliseconds.
pub fn nsToMs(ns: u128) f64 {
    return sanitizeFiniteNonNeg(@as(f64, @floatFromInt(ns)) / ns_per_ms);
}

/// Computes a clamped [0.0, 100.0] percentage from u128 counts without NaN/Inf on zero total.
pub fn ratioPctU128(part: u128, total: u128) f64 {
    if (total == 0 or part == 0) return 0.0;
    if (part >= total) return 100.0;
    const raw = (@as(f64, @floatFromInt(part)) * 100.0) / @as(f64, @floatFromInt(total));
    const clean = sanitizeFiniteNonNeg(raw);
    return @min(100.0, clean);
}

/// Computes tokens per second from exact u128 token and nanosecond totals, returning 0.0 on zero duration.
pub fn tokensPerSecU128(tokens: u128, duration_ns: u128) f64 {
    if (tokens == 0 or duration_ns == 0) return 0.0;
    const raw = (@as(f64, @floatFromInt(tokens)) * ns_per_sec) / @as(f64, @floatFromInt(duration_ns));
    return sanitizeFiniteNonNeg(raw);
}

/// Selects the phase with the strictly largest nanosecond duration (ties break by enum declaration order).
pub fn selectDominantPhase(queue_ns: u64, restore_ns: u64, prefill_ns: u64, decode_ns: u64) DominantPhase {
    var best_phase: DominantPhase = .queue;
    var best_ns: u64 = queue_ns;
    if (restore_ns > best_ns) {
        best_ns = restore_ns;
        best_phase = .cache_restore;
    }
    if (prefill_ns > best_ns) {
        best_ns = prefill_ns;
        best_phase = .prefill_compute;
    }
    if (decode_ns > best_ns) {
        best_phase = .first_decode;
    }
    return best_phase;
}

/// Computes a complete overflow-safe split TTFT breakdown from raw phase timings and token counts.
pub fn computeBreakdown(sample: TtftSample) TtftBreakdown {
    const exact_total_ns: u128 = @as(u128, sample.queue_wait_ns) +
        @as(u128, sample.cache_restore_ns) +
        @as(u128, sample.prefill_compute_ns) +
        @as(u128, sample.first_decode_ns);
    const max_u64: u128 = std.math.maxInt(u64);

    const exact_total_tokens: u128 = @as(u128, sample.cached_tokens) + @as(u128, sample.computed_tokens);
    const tokens_saturated = exact_total_tokens > max_u64;
    const total_tokens: u64 = if (tokens_saturated) std.math.maxInt(u64) else @intCast(exact_total_tokens);

    return .{
        .queue_wait_ns = sample.queue_wait_ns,
        .cache_restore_ns = sample.cache_restore_ns,
        .prefill_compute_ns = sample.prefill_compute_ns,
        .first_decode_ns = sample.first_decode_ns,
        .total_ttft_ns = exact_total_ns,
        .cached_tokens = sample.cached_tokens,
        .computed_tokens = sample.computed_tokens,
        .total_tokens = total_tokens,
        .total_tokens_saturated = tokens_saturated,
        .cache_hit_pct = ratioPctU128(sample.cached_tokens, exact_total_tokens),
        .effective_prefill_tok_s = tokensPerSecU128(exact_total_tokens, exact_total_ns),
        .compute_prefill_tok_s = tokensPerSecU128(sample.computed_tokens, sample.prefill_compute_ns),
        .dominant_phase = selectDominantPhase(
            sample.queue_wait_ns,
            sample.cache_restore_ns,
            sample.prefill_compute_ns,
            sample.first_decode_ns,
        ),
    };
}
