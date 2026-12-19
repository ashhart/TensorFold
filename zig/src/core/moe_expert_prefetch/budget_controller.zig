//! Hard VRAM/RAM pinning-budget controller and adaptive per-layer hot-set pressure resizer.
const std = @import("std");
const config = @import("config.zig");
const prefetcher = @import("prefetcher.zig");
const horizon_types = @import("horizon_types.zig");
const types = @import("budget_types.zig");

pub const ResidencyReceipt = horizon_types.ResidencyReceipt;
pub const BudgetError = types.BudgetError;
pub const BudgetConfig = types.BudgetConfig;
pub const PressureLevel = types.PressureLevel;
pub const PressureSnapshot = types.PressureSnapshot;
pub const ResizePlan = types.ResizePlan;
pub const BudgetStats = types.BudgetStats;

pub const PinBudgetController = struct {
    allocator: std.mem.Allocator,
    num_layers: u16,
    num_experts: u16,
    expert_bytes: u64,
    policy_resident_cap: u16,
    cfg: BudgetConfig,
    layer_slot_caps: []u16,
    ram_pinned: []bool,
    ram_pin_tick: []u64,
    ram_pinned_count: u32 = 0,
    scratch_weights: []u64,
    scratch_new_caps: []u16,
    scratch_priorities: []types.LayerPriority,
    scratch_layer_victims: []config.RankedVictim,
    scratch_vram_evicts: []types.PlannedVramEvict,
    scratch_ram_existing: []types.RamVictim,
    scratch_ram_evicts: []types.RamVictim,
    stats: BudgetStats = .{},

    /// Pre-allocates per-layer caps, RAM pin bitmap, and rebalance scratch with zero hot-path allocs.
    pub fn init(
        allocator: std.mem.Allocator,
        policy: config.PrefetchPolicy,
        cfg: BudgetConfig,
    ) BudgetError!PinBudgetController {
        try cfg.validate(policy);
        const total_slots = policy.totalExpertSlots();

        const layer_slot_caps = try allocator.alloc(u16, policy.num_layers);
        errdefer allocator.free(layer_slot_caps);

        const ram_pinned = try allocator.alloc(bool, total_slots);
        errdefer allocator.free(ram_pinned);
        @memset(ram_pinned, false);

        const ram_pin_tick = try allocator.alloc(u64, total_slots);
        errdefer allocator.free(ram_pin_tick);
        @memset(ram_pin_tick, 0);

        const scratch_weights = try allocator.alloc(u64, policy.num_layers);
        errdefer allocator.free(scratch_weights);

        const scratch_new_caps = try allocator.alloc(u16, policy.num_layers);
        errdefer allocator.free(scratch_new_caps);

        const scratch_priorities = try allocator.alloc(types.LayerPriority, policy.num_layers);
        errdefer allocator.free(scratch_priorities);

        const scratch_layer_victims = try allocator.alloc(config.RankedVictim, policy.num_experts);
        errdefer allocator.free(scratch_layer_victims);

        const scratch_vram_evicts = try allocator.alloc(types.PlannedVramEvict, total_slots);
        errdefer allocator.free(scratch_vram_evicts);

        const scratch_ram_existing = try allocator.alloc(types.RamVictim, total_slots);
        errdefer allocator.free(scratch_ram_existing);

        const scratch_ram_evicts = try allocator.alloc(types.RamVictim, total_slots);
        errdefer allocator.free(scratch_ram_evicts);

        var ctrl = PinBudgetController{
            .allocator = allocator,
            .num_layers = policy.num_layers,
            .num_experts = policy.num_experts,
            .expert_bytes = policy.expert_bytes,
            .policy_resident_cap = policy.resident_vram_slots_per_layer,
            .cfg = cfg,
            .layer_slot_caps = layer_slot_caps,
            .ram_pinned = ram_pinned,
            .ram_pin_tick = ram_pin_tick,
            .ram_pinned_count = 0,
            .scratch_weights = scratch_weights,
            .scratch_new_caps = scratch_new_caps,
            .scratch_priorities = scratch_priorities,
            .scratch_layer_victims = scratch_layer_victims,
            .scratch_vram_evicts = scratch_vram_evicts,
            .scratch_ram_existing = scratch_ram_existing,
            .scratch_ram_evicts = scratch_ram_evicts,
            .stats = .{},
        };
        ctrl.initDefaultCaps();
        return ctrl;
    }

    /// Releases all pre-allocated budget tables and scratch buffers.
    pub fn deinit(self: *PinBudgetController) void {
        self.allocator.free(self.scratch_ram_evicts);
        self.allocator.free(self.scratch_ram_existing);
        self.allocator.free(self.scratch_vram_evicts);
        self.allocator.free(self.scratch_layer_victims);
        self.allocator.free(self.scratch_priorities);
        self.allocator.free(self.scratch_new_caps);
        self.allocator.free(self.scratch_weights);
        self.allocator.free(self.ram_pin_tick);
        self.allocator.free(self.ram_pinned);
        self.allocator.free(self.layer_slot_caps);
        self.* = undefined;
    }

    /// Resizes per-layer VRAM hot-set caps under memory pressure and enforces VRAM/RAM budgets.
    pub fn rebalanceForPressure(
        self: *PinBudgetController,
        pf: *prefetcher.ExpertPrefetcher,
        pressure: PressureSnapshot,
        tick: u64,
        out_receipts: []ResidencyReceipt,
    ) BudgetError!ResizePlan {
        try self.validatePrefetcher(pf);

        const eff_vram_slots = self.cfg.effectiveVramSlots(
            self.expert_bytes,
            pressure.available_vram_bytes,
        );
        const eff_ram_slots = self.cfg.effectiveRamSlots(
            self.expert_bytes,
            pressure.available_ram_bytes,
        );
        const eff_vram_bytes = @min(self.cfg.vram_byte_budget, pressure.available_vram_bytes);
        const eff_ram_bytes = @min(self.cfg.ram_pin_byte_budget, pressure.available_ram_bytes);

        var unreclaimable = try self.computeAdaptiveCaps(pf, eff_vram_slots, tick);
        const vram_plan = try self.planVramShrink(pf, pressure.level, tick);
        unreclaimable += vram_plan.unreclaimable;

        const ram_plan = try self.planRamDemotions(pf, eff_ram_slots, vram_plan.evict_len, tick);
        unreclaimable += ram_plan.unreclaimable_ram;
        const total_receipts = vram_plan.evict_len + ram_plan.ram_evict_len;
        if (total_receipts > out_receipts.len) return error.OutputBufferTooSmall;

        const next_stats = try self.preflightStats(
            pf,
            vram_plan.evict_len,
            ram_plan.to_ram_count,
            ram_plan.ram_evict_len,
        );

        @memcpy(self.layer_slot_caps, self.scratch_new_caps);
        try self.clearStaleRamPins(pf);

        var receipt_idx: usize = 0;
        for (self.scratch_ram_evicts[0..ram_plan.ram_evict_len]) |rv| {
            const flat = self.flatIndex(rv.layer_idx, rv.expert_id);
            if (self.ram_pinned[flat]) {
                self.ram_pinned[flat] = false;
                self.ram_pinned_count -= 1;
            }
            out_receipts[receipt_idx] = .{
                .kind = .pressure_evicted,
                .layer_idx = rv.layer_idx,
                .expert_id = rv.expert_id,
                .replaced_by_expert_id = null,
                .freed_bytes = self.expert_bytes,
                .tick = tick,
            };
            receipt_idx += 1;
        }

        for (self.scratch_vram_evicts[0..vram_plan.evict_len]) |ev| {
            try pf.evictResidentExpert(ev.layer_idx, ev.expert_id);
            if (ev.promote_to_ram) {
                const flat = self.flatIndex(ev.layer_idx, ev.expert_id);
                self.ram_pinned[flat] = true;
                self.ram_pin_tick[flat] = tick;
                self.ram_pinned_count += 1;
            }
            out_receipts[receipt_idx] = .{
                .kind = .pressure_evicted,
                .layer_idx = ev.layer_idx,
                .expert_id = ev.expert_id,
                .replaced_by_expert_id = null,
                .freed_bytes = self.expert_bytes,
                .tick = tick,
            };
            receipt_idx += 1;
        }

        var allocated_vram: u32 = 0;
        for (self.layer_slot_caps) |cap| allocated_vram += cap;
        self.stats = next_stats;

        return .{
            .effective_vram_slot_cap = eff_vram_slots,
            .effective_vram_byte_cap = eff_vram_bytes,
            .effective_ram_slot_cap = eff_ram_slots,
            .effective_ram_byte_cap = eff_ram_bytes,
            .allocated_vram_slots = allocated_vram,
            .evicted_to_ram_count = ram_plan.to_ram_count,
            .evicted_to_cold_count = ram_plan.to_cold_count,
            .ram_evicted_count = @intCast(ram_plan.ram_evict_len),
            .unreclaimable_pinned_excess = unreclaimable,
        };
    }

    /// Explicitly pins one cold expert into the host-RAM tier within hard RAM budgets.
    pub fn pinRamExpert(
        self: *PinBudgetController,
        pf: *const prefetcher.ExpertPrefetcher,
        layer_idx: u16,
        expert_id: u16,
        tick: u64,
    ) BudgetError!void {
        try self.validatePrefetcher(pf);
        const st = try pf.expertState(layer_idx, expert_id);
        if (st.residency != .host_or_nvme) return error.ExpertNotHostOrNvme;
        const flat = self.flatIndex(layer_idx, expert_id);
        if (self.ram_pinned[flat]) return error.AlreadyRamPinned;
        const cap = self.cfg.effectiveRamSlots(self.expert_bytes, self.cfg.ram_pin_byte_budget);
        if (self.ram_pinned_count >= cap) return error.RamBudgetExceeded;
        self.ram_pinned[flat] = true;
        self.ram_pin_tick[flat] = tick;
        self.ram_pinned_count += 1;
    }

    /// Clears a pinned host-RAM reservation if present after promotion into VRAM.
    pub fn clearRamPinIfPresent(self: *PinBudgetController, layer_idx: u16, expert_id: u16) void {
        if (layer_idx >= self.num_layers or expert_id >= self.num_experts) return;
        const flat = self.flatIndex(layer_idx, expert_id);
        if (self.ram_pinned[flat]) {
            self.ram_pinned[flat] = false;
            self.ram_pinned_count -= 1;
        }
    }

    /// Clears a pinned host-RAM reservation for one expert.
    pub fn unpinRamExpert(self: *PinBudgetController, layer_idx: u16, expert_id: u16) BudgetError!void {
        if (layer_idx >= self.num_layers) return error.InvalidLayer;
        if (expert_id >= self.num_experts) return error.InvalidExpert;
        const flat = self.flatIndex(layer_idx, expert_id);
        if (!self.ram_pinned[flat]) return error.NotRamPinned;
        self.ram_pinned[flat] = false;
        self.ram_pinned_count -= 1;
    }

    /// Returns whether (layer_idx, expert_id) is currently pinned in host RAM.
    pub fn isRamPinned(self: *const PinBudgetController, layer_idx: u16, expert_id: u16) BudgetError!bool {
        if (layer_idx >= self.num_layers) return error.InvalidLayer;
        if (expert_id >= self.num_experts) return error.InvalidExpert;
        return self.ram_pinned[self.flatIndex(layer_idx, expert_id)];
    }

    /// Returns the current adaptive VRAM slot cap for one layer.
    pub fn layerCap(self: *const PinBudgetController, layer_idx: u16) BudgetError!u16 {
        if (layer_idx >= self.num_layers) return error.InvalidLayer;
        return self.layer_slot_caps[layer_idx];
    }

    /// Returns the read-only per-layer VRAM slot cap table for HorizonQueue integration.
    pub fn layerCaps(self: *const PinBudgetController) []const u16 {
        return self.layer_slot_caps;
    }

    /// Computes live resident plus inflight VRAM bytes tracked by the prefetcher.
    pub fn usedVramBytes(self: *const PinBudgetController, pf: *const prefetcher.ExpertPrefetcher) u64 {
        var slots: u64 = 0;
        for (0..self.num_layers) |l_usize| {
            const summary = pf.layerSummary(@intCast(l_usize)) catch continue;
            slots += @as(u64, summary.resident_count) + @as(u64, summary.inflight_count);
        }
        return slots *| self.expert_bytes;
    }

    /// Computes live pinned host-RAM bytes held by this controller.
    pub fn usedRamBytes(self: *const PinBudgetController) u64 {
        return @as(u64, self.ram_pinned_count) *| self.expert_bytes;
    }

    /// Returns a snapshot of lifetime budget controller statistics.
    pub fn snapshotStats(self: *const PinBudgetController) BudgetStats {
        return self.stats;
    }

    fn computeAdaptiveCaps(
        self: *PinBudgetController,
        pf: *const prefetcher.ExpertPrefetcher,
        eff_vram_slots: u32,
        tick: u64,
    ) BudgetError!u32 {
        var total_immovable: u32 = 0;
        var any_nonzero = false;
        for (0..self.num_layers) |l_usize| {
            const l_idx: u16 = @intCast(l_usize);
            const summary = try pf.layerSummary(l_idx);
            const immovable: u16 = summary.pinned_count + summary.inflight_count;
            self.scratch_new_caps[l_usize] = immovable;
            total_immovable += immovable;

            var weight: u64 = 0;
            for (0..self.num_experts) |e_usize| {
                weight +|= try pf.effectiveScore(l_idx, @intCast(e_usize), tick);
            }
            self.scratch_weights[l_usize] = weight;
            if (weight > 0) any_nonzero = true;
        }
        if (!any_nonzero) @memset(self.scratch_weights, 1);

        const unreclaimable: u32 = if (total_immovable > eff_vram_slots)
            total_immovable - eff_vram_slots
        else
            0;
        const remaining: u32 = eff_vram_slots -| total_immovable;
        types.distributeProportionalCaps(
            self.scratch_new_caps,
            self.scratch_weights,
            self.scratch_priorities,
            self.cfg.min_slots_per_layer,
            self.cfg.max_slots_per_layer,
            remaining,
        );
        return unreclaimable;
    }

    const VramShrinkPlan = struct { evict_len: usize, unreclaimable: u32 };

    fn planVramShrink(
        self: *PinBudgetController,
        pf: *const prefetcher.ExpertPrefetcher,
        level: PressureLevel,
        tick: u64,
    ) BudgetError!VramShrinkPlan {
        var evict_len: usize = 0;
        var unreclaimable: u32 = 0;
        for (0..self.num_layers) |l_usize| {
            const l_idx: u16 = @intCast(l_usize);
            const summary = try pf.layerSummary(l_idx);
            const occupied = summary.resident_count + summary.inflight_count;
            const target = self.scratch_new_caps[l_usize];
            if (occupied <= target) continue;

            const excess: usize = occupied - target;
            var cand_len: usize = 0;
            for (0..self.num_experts) |e_usize| {
                const eid: u16 = @intCast(e_usize);
                const st = try pf.expertState(l_idx, eid);
                if (st.residency != .resident_vram or st.pinned) continue;
                if (level != .critical and tick -| st.last_hit_tick < pf.policy.hysteresis_pin_ticks) {
                    continue;
                }
                self.scratch_layer_victims[cand_len] = .{
                    .expert_id = eid,
                    .score = try pf.effectiveScore(l_idx, eid, tick),
                    .last_hit_tick = st.last_hit_tick,
                };
                cand_len += 1;
            }
            std.mem.sort(
                config.RankedVictim,
                self.scratch_layer_victims[0..cand_len],
                {},
                config.victimLessThan,
            );
            const take = @min(excess, cand_len);
            for (self.scratch_layer_victims[0..take]) |v| {
                self.scratch_vram_evicts[evict_len] = .{
                    .layer_idx = l_idx,
                    .expert_id = v.expert_id,
                    .score = v.score,
                    .promote_to_ram = false,
                };
                evict_len += 1;
            }
            if (excess > take) unreclaimable += @intCast(excess - take);
        }
        return .{ .evict_len = evict_len, .unreclaimable = unreclaimable };
    }

    const RamDemotionPlan = struct {
        ram_evict_len: usize,
        to_ram_count: u32,
        to_cold_count: u32,
        unreclaimable_ram: u32,
    };

    fn planRamDemotions(
        self: *PinBudgetController,
        pf: *const prefetcher.ExpertPrefetcher,
        eff_ram_slots: u32,
        vram_evict_len: usize,
        tick: u64,
    ) BudgetError!RamDemotionPlan {
        var existing_len: usize = 0;
        var protected_ram_len: usize = 0;
        for (0..self.num_layers) |l_usize| {
            const l_idx: u16 = @intCast(l_usize);
            for (0..self.num_experts) |e_usize| {
                const eid: u16 = @intCast(e_usize);
                const flat = self.flatIndex(l_idx, eid);
                if (!self.ram_pinned[flat]) continue;
                switch ((try pf.expertState(l_idx, eid)).residency) {
                    .resident_vram => continue,
                    .staging_inflight => {
                        protected_ram_len += 1;
                        continue;
                    },
                    .host_or_nvme => {},
                }
                self.scratch_ram_existing[existing_len] = .{
                    .layer_idx = l_idx,
                    .expert_id = eid,
                    .score = try pf.effectiveScore(l_idx, eid, tick),
                    .ram_pin_tick = self.ram_pin_tick[flat],
                };
                existing_len += 1;
            }
        }
        std.mem.sort(
            types.RamVictim,
            self.scratch_ram_existing[0..existing_len],
            {},
            types.ramVictimLessThan,
        );

        const eff_ram_cap: usize = eff_ram_slots;
        const unreclaimable_ram: u32 = if (protected_ram_len > eff_ram_cap)
            @intCast(protected_ram_len - eff_ram_cap)
        else
            0;
        const evictable_cap: usize = eff_ram_cap -| protected_ram_len;

        var ram_evict_len: usize = 0;
        var ram_cursor: usize = 0;
        if (existing_len > evictable_cap) {
            const over = existing_len - evictable_cap;
            for (self.scratch_ram_existing[0..over]) |rv| {
                self.scratch_ram_evicts[ram_evict_len] = rv;
                ram_evict_len += 1;
            }
            ram_cursor = over;
        }
        var sim_ram_len: usize = protected_ram_len + (existing_len - ram_cursor);

        std.mem.sort(
            types.PlannedVramEvict,
            self.scratch_vram_evicts[0..vram_evict_len],
            {},
            types.vramPromotionLessThan,
        );
        var to_ram: u32 = 0;
        var to_cold: u32 = 0;
        for (self.scratch_vram_evicts[0..vram_evict_len]) |*ev| {
            if (evictable_cap == 0) {
                to_cold += 1;
            } else if (sim_ram_len < eff_ram_cap) {
                ev.promote_to_ram = true;
                sim_ram_len += 1;
                to_ram += 1;
            } else if (ram_cursor < existing_len and
                ev.score > self.scratch_ram_existing[ram_cursor].score)
            {
                self.scratch_ram_evicts[ram_evict_len] = self.scratch_ram_existing[ram_cursor];
                ram_evict_len += 1;
                ram_cursor += 1;
                ev.promote_to_ram = true;
                to_ram += 1;
            } else {
                to_cold += 1;
            }
        }
        std.mem.sort(
            types.PlannedVramEvict,
            self.scratch_vram_evicts[0..vram_evict_len],
            {},
            types.vramCanonicalLessThan,
        );
        return .{
            .ram_evict_len = ram_evict_len,
            .to_ram_count = to_ram,
            .to_cold_count = to_cold,
            .unreclaimable_ram = unreclaimable_ram,
        };
    }

    fn preflightStats(
        self: *const PinBudgetController,
        pf: *const prefetcher.ExpertPrefetcher,
        vram_evict_len: usize,
        to_ram_count: u32,
        ram_evict_len: usize,
    ) BudgetError!BudgetStats {
        _ = std.math.add(u64, pf.stats.total_evictions, @as(u64, vram_evict_len)) catch {
            return error.CounterOverflow;
        };
        return .{
            .total_rebalances = std.math.add(u64, self.stats.total_rebalances, 1) catch
                return error.CounterOverflow,
            .total_vram_pressure_evictions = std.math.add(
                u64,
                self.stats.total_vram_pressure_evictions,
                vram_evict_len,
            ) catch return error.CounterOverflow,
            .total_ram_promotions = std.math.add(
                u64,
                self.stats.total_ram_promotions,
                to_ram_count,
            ) catch return error.CounterOverflow,
            .total_ram_evictions = std.math.add(
                u64,
                self.stats.total_ram_evictions,
                ram_evict_len,
            ) catch return error.CounterOverflow,
        };
    }

    fn clearStaleRamPins(self: *PinBudgetController, pf: *const prefetcher.ExpertPrefetcher) BudgetError!void {
        for (0..self.num_layers) |l_usize| {
            const l_idx: u16 = @intCast(l_usize);
            for (0..self.num_experts) |e_usize| {
                const eid: u16 = @intCast(e_usize);
                const flat = self.flatIndex(l_idx, eid);
                if (self.ram_pinned[flat] and
                    (try pf.expertState(l_idx, eid)).residency == .resident_vram)
                {
                    self.ram_pinned[flat] = false;
                    self.ram_pinned_count -= 1;
                }
            }
        }
    }

    fn initDefaultCaps(self: *PinBudgetController) void {
        const eff_slots = self.cfg.effectiveVramSlots(self.expert_bytes, self.cfg.vram_byte_budget);
        @memset(self.layer_slot_caps, self.cfg.min_slots_per_layer);
        var rem: u32 = eff_slots -| (@as(u32, self.num_layers) * @as(u32, self.cfg.min_slots_per_layer));
        const headroom_each: u32 = self.cfg.max_slots_per_layer - self.cfg.min_slots_per_layer;
        if (headroom_each == 0 or rem == 0) return;
        const even_add = @min(headroom_each, rem / @as(u32, self.num_layers));
        for (self.layer_slot_caps) |*cap| {
            cap.* += @intCast(even_add);
            rem -= even_add;
        }
        for (self.layer_slot_caps) |*cap| {
            if (rem == 0) break;
            if (cap.* < self.cfg.max_slots_per_layer) {
                cap.* += 1;
                rem -= 1;
            }
        }
    }

    fn validatePrefetcher(
        self: *const PinBudgetController,
        pf: *const prefetcher.ExpertPrefetcher,
    ) BudgetError!void {
        if (pf.policy.num_layers != self.num_layers or
            pf.policy.num_experts != self.num_experts or
            pf.policy.expert_bytes != self.expert_bytes or
            pf.policy.resident_vram_slots_per_layer != self.policy_resident_cap)
        {
            return error.PolicyMismatch;
        }
    }

    fn flatIndex(self: *const PinBudgetController, layer_idx: u16, expert_id: u16) usize {
        return @as(usize, layer_idx) * @as(usize, self.num_experts) + @as(usize, expert_id);
    }
};
