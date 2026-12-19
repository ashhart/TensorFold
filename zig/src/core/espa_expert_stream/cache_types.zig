//! Shared types, configuration validation, and slot metadata for the inclusive 3-tier MoE expert cache.
const std = @import("std");
const aligned_row = @import("aligned_row.zig");

pub const ExpertId = aligned_row.ExpertId;
pub const page_align = aligned_row.page_align;

/// Sentinel indicating an unassigned GPU or Host slot.
pub const none: u32 = std.math.maxInt(u32);

/// Current ready residency tier of a `(layer, expert)` row.
pub const Tier = enum(u8) {
    gpu,
    host,
    ssd,
};

/// In-flight transfer kind tracked by a `TransferTicket`.
pub const TransferKind = enum(u8) {
    ssd_to_host,
    ssd_to_unified,
    host_to_gpu,
};

/// Configuration for an inclusive 3-tier multi-layer expert cache.
pub const Config = struct {
    num_layers: u16,
    experts_per_layer: u16,
    row_stride_bytes: u64,
    gpu_slots: u32,
    host_slots: u32,
    unified_memory: bool = false,
    anchor_per_layer: bool = true,
    h2d_ns_per_row: u64 = 120_000,
    ssd_ns_per_row: u64 = 450_000,

    pub fn validate(self: Config) CacheError!void {
        if (self.num_layers == 0) return error.ZeroLayers;
        if (self.experts_per_layer == 0) return error.ZeroExperts;
        if (self.row_stride_bytes == 0 or (self.row_stride_bytes & (page_align - 1)) != 0) {
            return error.UnalignedRowStride;
        }
        if (self.gpu_slots == 0 or self.host_slots == 0) return error.ZeroCapacity;
        if (self.unified_memory) {
            if (self.gpu_slots != self.host_slots) return error.UnifiedTierMismatch;
        } else {
            if (self.gpu_slots > self.host_slots) return error.NonInclusiveCapacity;
        }
        const total = std.math.mul(u64, self.num_layers, self.experts_per_layer) catch return error.Overflow;
        if (total >= none) return error.Overflow;
    }

    /// Derives inclusive slot counts from byte budgets using checked 4 KiB-aligned division.
    pub fn fromBudgets(
        num_layers: u16,
        experts_per_layer: u16,
        row_stride_bytes: u64,
        gpu_budget_bytes: u64,
        host_budget_bytes: u64,
        unified_memory: bool,
    ) CacheError!Config {
        if (row_stride_bytes == 0 or (row_stride_bytes & (page_align - 1)) != 0) {
            return error.UnalignedRowStride;
        }
        const raw_gpu = std.math.cast(u32, gpu_budget_bytes / row_stride_bytes) orelse return error.Overflow;
        const raw_host = std.math.cast(u32, host_budget_bytes / row_stride_bytes) orelse return error.Overflow;
        const cfg: Config = if (unified_memory) .{
            .num_layers = num_layers,
            .experts_per_layer = experts_per_layer,
            .row_stride_bytes = row_stride_bytes,
            .gpu_slots = raw_gpu,
            .host_slots = raw_gpu,
            .unified_memory = true,
        } else .{
            .num_layers = num_layers,
            .experts_per_layer = experts_per_layer,
            .row_stride_bytes = row_stride_bytes,
            .gpu_slots = @min(raw_gpu, raw_host),
            .host_slots = raw_host,
            .unified_memory = false,
        };
        try cfg.validate();
        return cfg;
    }
};

pub const CacheError = error{
    ZeroLayers,
    ZeroExperts,
    UnalignedRowStride,
    ZeroCapacity,
    UnifiedTierMismatch,
    NonInclusiveCapacity,
    Overflow,
    InvalidLayer,
    InvalidExpertId,
    GpuSlotsExhausted,
    HostSlotsExhausted,
    InsufficientTierCapacity,
    AlreadyResident,
    NotHostResident,
    NotGpuResident,
    TransferInFlight,
    InvalidTicket,
    PinOverflow,
    PinUnderflow,
    OutputBufferTooSmall,
    InvariantViolation,
};

/// Handle identifying an in-flight DMA/NVMe transfer for commit or rollback.
pub const TransferTicket = struct {
    id: ExpertId,
    host_slot: u32,
    gpu_slot: u32,
    kind: TransferKind,
};

/// Eq. 2 decode transfer plan partitioning a layer's routed experts into GPU hits, Host hits, and SSD misses.
pub const DecodePlan = struct {
    layer: u16,
    routed_unique_count: u16,
    h1_gpu_hits: []ExpertId,
    h2_host_hits: []ExpertId,
    m_ssd_misses: []ExpertId,
    h2d_bytes: u64,
    ssd_bytes: u64,
    overlap_ns: u64,
    serial_ns: u64,
};

/// Lifetime counters proving zero D2H swaps, zero speculative prefetch, and anchor-protection telemetry.
pub const Stats = struct {
    decode_steps: u64 = 0,
    h1_gpu_hits: u64 = 0,
    h2_host_hits: u64 = 0,
    m_ssd_misses: u64 = 0,
    gpu_evictions: u64 = 0,
    host_evictions: u64 = 0,
    host_cascade_gpu_evictions: u64 = 0,
    d2h_transfers: u64 = 0,
    anchor_evictions_avoided: u64 = 0,
    rollbacks: u64 = 0,
};

pub const ExpertMeta = struct {
    gpu_slot: u32 = none,
    host_slot: u32 = none,
    in_flight_ssd: bool = false,
    in_flight_h2d: bool = false,
};

pub const GpuSlot = struct {
    expert_flat: u32 = none,
    layer: u16 = 0,
    last_access_tick: u64 = 0,
    pinned_count: u16 = 0,
    pending_load: bool = false,
};

pub const HostSlot = struct {
    expert_flat: u32 = none,
    layer: u16 = 0,
    last_access_tick: u64 = 0,
    dma_pin_count: u16 = 0,
    pending_ssd: bool = false,
};

pub const LayerMeta = struct {
    explicit_anchor: ?u16 = null,
    gpu_resident_count: u32 = 0,
    host_resident_count: u32 = 0,
};
