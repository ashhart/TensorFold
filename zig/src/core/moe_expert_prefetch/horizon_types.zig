//! Integer types, bounds validation, and latency helpers for multi-layer MoE horizon prefetching.
const std = @import("std");
const config = @import("config.zig");
const prefetcher = @import("prefetcher.zig");

pub const max_horizon_layers: u16 = 8;
pub const max_queue_entries: u16 = 128;

pub const HorizonError = prefetcher.Error || error{
    InvalidHorizonLayers,
    InvalidQueueDepth,
    InvalidBandwidth,
    InvalidComputeBudget,
    PolicyMismatch,
    NotInQueue,
};

pub const HorizonConfig = struct {
    horizon_layers: u16,
    max_queue_depth: u16,
    max_step_prefetches: u16,
    step_byte_budget: u64,
    bandwidth_bytes_per_ms: u64,
    transfer_overhead_us: u64 = 0,
    layer_compute_budget_us: u64,
    hysteresis_score_margin: u64 = 0,

    /// Validates all horizon queue bounds with fail-closed integer checks.
    pub fn validate(self: HorizonConfig) HorizonError!void {
        if (self.horizon_layers == 0 or self.horizon_layers > max_horizon_layers) {
            return error.InvalidHorizonLayers;
        }
        if (self.max_queue_depth == 0 or self.max_queue_depth > max_queue_entries) {
            return error.InvalidQueueDepth;
        }
        if (self.max_step_prefetches == 0 or
            self.max_step_prefetches > config.max_prefetch_per_step_limit)
        {
            return error.InvalidMaxPrefetchPerStep;
        }
        if (self.step_byte_budget == 0) {
            return error.InvalidStepByteBudget;
        }
        if (self.bandwidth_bytes_per_ms == 0) {
            return error.InvalidBandwidth;
        }
        if (self.layer_compute_budget_us == 0) {
            return error.InvalidComputeBudget;
        }
    }
};

pub const LayerCandidates = struct {
    layer_idx: u16,
    expert_ids: []const u16,
};

pub const QueuedPrefetch = struct {
    layer_idx: u16,
    expert_id: u16,
    distance: u16,
    evict_expert_id: ?u16,
    score: u64,
    bytes: u64,
    est_transfer_us: u64,
    hide_window_us: u64,
    exposed_stall_us: u64,
    enqueued_tick: u64,
};

pub const ReceiptKind = enum(u8) {
    evicted = 0,
    cancelled = 1,
    stale_layer_cancelled = 2,
    pressure_evicted = 3,
};

pub const ResidencyReceipt = struct {
    kind: ReceiptKind,
    layer_idx: u16,
    expert_id: u16,
    replaced_by_expert_id: ?u16,
    freed_bytes: u64,
    tick: u64,
};

pub const HorizonPlan = struct {
    current_layer: u16,
    horizon_end_layer: u16,
    scheduled_count: u16,
    evicted_count: u16,
    cancelled_stale_count: u16,
    dedup_resident_count: u16,
    dedup_inflight_count: u16,
    skipped_budget_count: u16,
    skipped_hysteresis_count: u16,
    skipped_no_victim_count: u16,
    scheduled_bytes: u64,
    total_transfer_us: u64,
    overlapped_us: u64,
    exposed_stall_us: u64,
};

pub const HorizonStats = struct {
    total_scheduled: u64 = 0,
    total_completed: u64 = 0,
    total_cancelled: u64 = 0,
    total_stale_cancelled: u64 = 0,
    total_evicted: u64 = 0,
    total_dedup_hits: u64 = 0,
    total_hysteresis_blocks: u64 = 0,
    total_bytes_scheduled: u64 = 0,
};

pub const HorizonCandidate = struct {
    distance: u16,
    layer_idx: u16,
    expert_id: u16,
    score: u64,
};

/// Canonical multi-layer order: distance asc, score desc, layer asc, expert_id asc.
pub fn horizonCandidateLessThan(_: void, lhs: HorizonCandidate, rhs: HorizonCandidate) bool {
    if (lhs.distance != rhs.distance) return lhs.distance < rhs.distance;
    if (lhs.score != rhs.score) return lhs.score > rhs.score;
    if (lhs.layer_idx != rhs.layer_idx) return lhs.layer_idx < rhs.layer_idx;
    return lhs.expert_id < rhs.expert_id;
}

/// Computes exact integer ceiling transfer latency in microseconds with overflow checks.
pub fn transferDurationUs(
    bytes: u64,
    bandwidth_bytes_per_ms: u64,
    overhead_us: u64,
) HorizonError!u64 {
    if (bandwidth_bytes_per_ms == 0) return error.InvalidBandwidth;
    if (bytes == 0) return overhead_us;
    const bw: u128 = bandwidth_bytes_per_ms;
    const numerator: u128 = @as(u128, bytes) * 1000;
    const ceil_us: u128 = (numerator + bw - 1) / bw;
    const total: u128 = ceil_us + @as(u128, overhead_us);
    return std.math.cast(u64, total) orelse error.CounterOverflow;
}

/// Computes integer compute-overlap window in microseconds between current and target layer.
pub fn availableHideWindowUs(
    current_layer: u16,
    target_layer: u16,
    layer_compute_budget_us: u64,
) HorizonError!u64 {
    if (layer_compute_budget_us == 0) return error.InvalidComputeBudget;
    if (target_layer <= current_layer) return 0;
    const distance: u64 = target_layer - current_layer;
    return std.math.mul(u64, distance, layer_compute_budget_us) catch error.CounterOverflow;
}
