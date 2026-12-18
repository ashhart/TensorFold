//! Configuration policy and canonical integer data types for deterministic MoE expert prefetching.
const std = @import("std");

pub const max_layers: u16 = 128;
pub const max_experts: u16 = 512;
pub const max_prefetch_per_step_limit: u16 = 32;
pub const default_aging_interval_ticks: u64 = 64;

pub const PolicyError = error{
    InvalidNumLayers,
    InvalidNumExperts,
    InvalidResidentSlots,
    InvalidMaxPrefetchPerStep,
    InvalidStepByteBudget,
    InvalidExpertBytes,
    InvalidAgingInterval,
};

pub const PrefetchPolicy = struct {
    num_layers: u16,
    num_experts: u16,
    resident_vram_slots_per_layer: u16,
    max_prefetch_per_step: u16,
    step_byte_budget: u64,
    expert_bytes: u64,
    hysteresis_pin_ticks: u64,
    aging_interval_ticks: u64 = default_aging_interval_ticks,

    /// Validates all policy bounds with fail-closed integer checks.
    pub fn validate(self: PrefetchPolicy) PolicyError!void {
        if (self.num_layers == 0 or self.num_layers > max_layers) {
            return error.InvalidNumLayers;
        }
        if (self.num_experts == 0 or self.num_experts > max_experts) {
            return error.InvalidNumExperts;
        }
        if (self.resident_vram_slots_per_layer == 0 or self.resident_vram_slots_per_layer > self.num_experts) {
            return error.InvalidResidentSlots;
        }
        if (self.max_prefetch_per_step == 0 or self.max_prefetch_per_step > max_prefetch_per_step_limit) {
            return error.InvalidMaxPrefetchPerStep;
        }
        if (self.step_byte_budget == 0) {
            return error.InvalidStepByteBudget;
        }
        if (self.expert_bytes == 0) {
            return error.InvalidExpertBytes;
        }
        if (self.aging_interval_ticks == 0) {
            return error.InvalidAgingInterval;
        }
    }

    /// Returns total expert state slots across all layers.
    pub fn totalExpertSlots(self: PrefetchPolicy) usize {
        return @as(usize, self.num_layers) * @as(usize, self.num_experts);
    }

    /// Returns the maximum prefetches allowed per step under count and byte budgets.
    pub fn maxPrefetchesWithinBudget(self: PrefetchPolicy) u16 {
        if (self.expert_bytes == 0) return 0;
        const by_bytes = self.step_byte_budget / self.expert_bytes;
        const capped = @min(@as(u64, self.max_prefetch_per_step), by_bytes);
        return @intCast(capped);
    }
};

pub const Residency = enum(u8) {
    host_or_nvme = 0,
    staging_inflight = 1,
    resident_vram = 2,
};

pub const ExpertState = struct {
    residency: Residency,
    score: u64,
    last_hit_tick: u64,
    pinned: bool,
};

pub const LayerSummary = struct {
    resident_count: u16,
    inflight_count: u16,
    pinned_count: u16,
    free_slots: u16,
    last_aging_tick: u64,
};

pub const PrefetchAction = struct {
    layer_idx: u16,
    expert_id: u16,
    evict_expert_id: ?u16,
    score: u64,
    bytes: u64,
};

pub const PrefetchPlan = struct {
    current_layer: u16,
    lookahead_layer: u16,
    scheduled_count: u16,
    evicted_count: u16,
    scheduled_bytes: u64,
    already_resident_count: u16,
    already_inflight_count: u16,
    skipped_budget_or_cap_count: u16,
    skipped_no_victim_count: u16,
};

pub const PrefetchStats = struct {
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_prefetches: u64 = 0,
    total_evictions: u64 = 0,
};

pub const RankedCandidate = struct {
    expert_id: u16,
    score: u64,
};

pub const RankedVictim = struct {
    expert_id: u16,
    score: u64,
    last_hit_tick: u64,
};

/// Canonical total order for prefetch candidates: score descending, then expert_id ascending.
pub fn candidateLessThan(_: void, lhs: RankedCandidate, rhs: RankedCandidate) bool {
    if (lhs.score != rhs.score) return lhs.score > rhs.score;
    return lhs.expert_id < rhs.expert_id;
}

/// Canonical total order for eviction victims: score ascending, last_hit_tick ascending, expert_id ascending.
pub fn victimLessThan(_: void, lhs: RankedVictim, rhs: RankedVictim) bool {
    if (lhs.score != rhs.score) return lhs.score < rhs.score;
    if (lhs.last_hit_tick != rhs.last_hit_tick) return lhs.last_hit_tick < rhs.last_hit_tick;
    return lhs.expert_id < rhs.expert_id;
}

/// Computes deterministic right-shift decayed score at tick without mutating state.
pub fn decayedScore(raw_score: u64, last_aging_tick: u64, tick: u64, aging_interval_ticks: u64) u64 {
    if (aging_interval_ticks == 0 or tick <= last_aging_tick) return raw_score;
    const epochs = (tick - last_aging_tick) / aging_interval_ticks;
    if (epochs == 0) return raw_score;
    if (epochs >= 64) return 0;
    return raw_score >> @intCast(epochs);
}
