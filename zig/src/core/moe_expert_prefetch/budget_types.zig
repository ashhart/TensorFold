//! Configuration, pressure snapshots, and canonical tie-break types for VRAM/RAM pinning budgets.
const config = @import("config.zig");
const prefetcher = @import("prefetcher.zig");

pub const BudgetError = prefetcher.Error || error{
    InvalidVramBudget,
    InvalidSlotBounds,
    UnsatisfiableFloor,
    PolicyMismatch,
    RamBudgetExceeded,
    AlreadyRamPinned,
    NotRamPinned,
};

pub const BudgetConfig = struct {
    vram_byte_budget: u64,
    vram_slot_budget: u32,
    ram_pin_byte_budget: u64,
    ram_pin_slot_budget: u32,
    min_slots_per_layer: u16,
    max_slots_per_layer: u16,

    /// Validates hard VRAM/RAM byte and slot budget invariants against the base policy.
    pub fn validate(self: BudgetConfig, policy: config.PrefetchPolicy) BudgetError!void {
        try policy.validate();
        if (self.vram_byte_budget == 0 or self.vram_slot_budget == 0) {
            return error.InvalidVramBudget;
        }
        if (self.max_slots_per_layer == 0 or
            self.max_slots_per_layer > policy.resident_vram_slots_per_layer or
            self.min_slots_per_layer > self.max_slots_per_layer)
        {
            return error.InvalidSlotBounds;
        }
        const slots_by_bytes = self.vram_byte_budget / policy.expert_bytes;
        const eff_slots = @min(@as(u64, self.vram_slot_budget), slots_by_bytes);
        if (eff_slots == 0) return error.InvalidVramBudget;
        const min_total = @as(u64, policy.num_layers) * @as(u64, self.min_slots_per_layer);
        if (min_total > eff_slots) return error.UnsatisfiableFloor;
    }

    /// Computes effective global VRAM slot cap from byte and slot limits.
    pub fn effectiveVramSlots(self: BudgetConfig, expert_bytes: u64, available_vram_bytes: u64) u32 {
        if (expert_bytes == 0) return 0;
        const bounded_bytes = @min(self.vram_byte_budget, available_vram_bytes);
        const by_bytes = bounded_bytes / expert_bytes;
        return @intCast(@min(@as(u64, self.vram_slot_budget), by_bytes));
    }

    /// Computes effective global pinned host-RAM slot cap from byte and slot limits.
    pub fn effectiveRamSlots(self: BudgetConfig, expert_bytes: u64, available_ram_bytes: u64) u32 {
        if (expert_bytes == 0) return 0;
        const bounded_bytes = @min(self.ram_pin_byte_budget, available_ram_bytes);
        const by_bytes = bounded_bytes / expert_bytes;
        return @intCast(@min(@as(u64, self.ram_pin_slot_budget), by_bytes));
    }
};

pub const PressureLevel = enum(u8) {
    normal = 0,
    elevated = 1,
    critical = 2,
};

pub const PressureSnapshot = struct {
    available_vram_bytes: u64,
    available_ram_bytes: u64,
    level: PressureLevel = .normal,
};

pub const ResizePlan = struct {
    effective_vram_slot_cap: u32,
    effective_vram_byte_cap: u64,
    effective_ram_slot_cap: u32,
    effective_ram_byte_cap: u64,
    allocated_vram_slots: u32,
    evicted_to_ram_count: u32,
    evicted_to_cold_count: u32,
    ram_evicted_count: u32,
    unreclaimable_pinned_excess: u32,
};

pub const BudgetStats = struct {
    total_rebalances: u64 = 0,
    total_vram_pressure_evictions: u64 = 0,
    total_ram_promotions: u64 = 0,
    total_ram_evictions: u64 = 0,
};

pub const LayerPriority = struct {
    layer_idx: u16,
    hot_weight: u64,
    remainder: u128,
};

pub const PlannedVramEvict = struct {
    layer_idx: u16,
    expert_id: u16,
    score: u64,
    promote_to_ram: bool,
};

pub const RamVictim = struct {
    layer_idx: u16,
    expert_id: u16,
    score: u64,
    ram_pin_tick: u64,
};

/// Canonical largest-remainder order: remainder desc, hot_weight desc, layer_idx asc.
pub fn layerPriorityLessThan(_: void, lhs: LayerPriority, rhs: LayerPriority) bool {
    if (lhs.remainder != rhs.remainder) return lhs.remainder > rhs.remainder;
    if (lhs.hot_weight != rhs.hot_weight) return lhs.hot_weight > rhs.hot_weight;
    return lhs.layer_idx < rhs.layer_idx;
}

/// Canonical layer heat order: hot_weight desc, layer_idx asc.
pub fn layerWeightLessThan(_: void, lhs: LayerPriority, rhs: LayerPriority) bool {
    if (lhs.hot_weight != rhs.hot_weight) return lhs.hot_weight > rhs.hot_weight;
    return lhs.layer_idx < rhs.layer_idx;
}

/// Canonical RAM-promotion priority for evicted VRAM experts: score desc, (layer, expert) asc.
pub fn vramPromotionLessThan(_: void, lhs: PlannedVramEvict, rhs: PlannedVramEvict) bool {
    if (lhs.score != rhs.score) return lhs.score > rhs.score;
    if (lhs.layer_idx != rhs.layer_idx) return lhs.layer_idx < rhs.layer_idx;
    return lhs.expert_id < rhs.expert_id;
}

/// Canonical receipt emission order: layer_idx asc, expert_id asc.
pub fn vramCanonicalLessThan(_: void, lhs: PlannedVramEvict, rhs: PlannedVramEvict) bool {
    if (lhs.layer_idx != rhs.layer_idx) return lhs.layer_idx < rhs.layer_idx;
    return lhs.expert_id < rhs.expert_id;
}

/// Canonical RAM eviction order: score asc, ram_pin_tick asc, (layer, expert) asc.
pub fn ramVictimLessThan(_: void, lhs: RamVictim, rhs: RamVictim) bool {
    if (lhs.score != rhs.score) return lhs.score < rhs.score;
    if (lhs.ram_pin_tick != rhs.ram_pin_tick) return lhs.ram_pin_tick < rhs.ram_pin_tick;
    if (lhs.layer_idx != rhs.layer_idx) return lhs.layer_idx < rhs.layer_idx;
    return lhs.expert_id < rhs.expert_id;
}

/// Distributes remaining VRAM slots across layers via pure-integer largest-remainder apportionment.
pub fn distributeProportionalCaps(
    caps: []u16,
    weights: []const u64,
    priorities: []LayerPriority,
    min_slots: u16,
    max_slots: u16,
    initial_remaining: u32,
) void {
    const std = @import("std");
    var remaining = initial_remaining;
    for (0..caps.len) |l_usize| {
        priorities[l_usize] = .{
            .layer_idx = @intCast(l_usize),
            .hot_weight = weights[l_usize],
            .remainder = 0,
        };
    }
    std.mem.sort(LayerPriority, priorities[0..caps.len], {}, layerWeightLessThan);
    for (priorities[0..caps.len]) |lp| {
        if (remaining == 0) break;
        const cur = caps[lp.layer_idx];
        if (cur < min_slots) {
            const grant: u32 = @min(@as(u32, min_slots - cur), remaining);
            caps[lp.layer_idx] = cur + @as(u16, @intCast(grant));
            remaining -= grant;
        }
    }

    while (remaining > 0) {
        var eligible_len: usize = 0;
        var weight_sum: u128 = 0;
        for (0..caps.len) |l_usize| {
            if (caps[l_usize] < max_slots) {
                const w: u64 = @max(weights[l_usize], 1);
                priorities[eligible_len] = .{
                    .layer_idx = @intCast(l_usize),
                    .hot_weight = w,
                    .remainder = 0,
                };
                weight_sum += w;
                eligible_len += 1;
            }
        }
        if (eligible_len == 0 or weight_sum == 0) break;

        const rem_before = remaining;
        for (priorities[0..eligible_len]) |*lp| {
            const numer: u128 = @as(u128, rem_before) * @as(u128, lp.hot_weight);
            const floor_share: u32 = @intCast(numer / weight_sum);
            lp.remainder = numer % weight_sum;
            const room: u32 = max_slots - caps[lp.layer_idx];
            const grant = @min(floor_share, @min(room, remaining));
            caps[lp.layer_idx] += @intCast(grant);
            remaining -= grant;
        }
        if (remaining > 0) {
            std.mem.sort(LayerPriority, priorities[0..eligible_len], {}, layerPriorityLessThan);
            for (priorities[0..eligible_len]) |lp| {
                if (remaining == 0) break;
                if (caps[lp.layer_idx] < max_slots) {
                    caps[lp.layer_idx] += 1;
                    remaining -= 1;
                }
            }
        }
        if (remaining == rem_before) break;
    }
}
