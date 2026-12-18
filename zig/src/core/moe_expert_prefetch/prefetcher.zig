//! Bounded-memory, integer-only MoE lookahead expert prefetcher and pinning-budget controller.
const std = @import("std");
const config = @import("config.zig");

pub const PrefetchPolicy = config.PrefetchPolicy;
pub const PolicyError = config.PolicyError;
pub const Residency = config.Residency;
pub const ExpertState = config.ExpertState;
pub const LayerSummary = config.LayerSummary;
pub const PrefetchAction = config.PrefetchAction;
pub const PrefetchPlan = config.PrefetchPlan;
pub const PrefetchStats = config.PrefetchStats;

pub const Error = PolicyError || std.mem.Allocator.Error || error{
    InvalidLayer,
    InvalidExpert,
    NotStagingInflight,
    ExpertNotResident,
    ExpertPinned,
    ExpertNotHostOrNvme,
    InvalidSlotCap,
    LayerSlotCapExceeded,
    OutputBufferTooSmall,
    CounterOverflow,
};

const ExpertEntry = struct {
    residency: Residency = .host_or_nvme,
    score: u64 = 0,
    last_hit_tick: u64 = 0,
    pinned: bool = false,
};

const LayerMeta = struct {
    resident_count: u16 = 0,
    inflight_count: u16 = 0,
    pinned_count: u16 = 0,
    last_aging_tick: u64 = 0,
};

pub const ExpertPrefetcher = struct {
    allocator: std.mem.Allocator,
    policy: PrefetchPolicy,
    entries: []ExpertEntry,
    layers: []LayerMeta,
    scratch_seen: []bool,
    scratch_unique: []u16,
    scratch_candidates: []config.RankedCandidate,
    scratch_victims: []config.RankedVictim,
    stats: PrefetchStats = .{},

    /// Allocates all per-layer residency tables and scratch buffers up front with zero hot-path allocations.
    pub fn init(allocator: std.mem.Allocator, policy: PrefetchPolicy) Error!ExpertPrefetcher {
        try policy.validate();

        const total_entries = policy.totalExpertSlots();
        const entries = try allocator.alloc(ExpertEntry, total_entries);
        errdefer allocator.free(entries);
        @memset(entries, ExpertEntry{});

        const layers = try allocator.alloc(LayerMeta, policy.num_layers);
        errdefer allocator.free(layers);
        @memset(layers, LayerMeta{});

        const scratch_seen = try allocator.alloc(bool, policy.num_experts);
        errdefer allocator.free(scratch_seen);
        @memset(scratch_seen, false);

        const scratch_unique = try allocator.alloc(u16, policy.num_experts);
        errdefer allocator.free(scratch_unique);

        const scratch_candidates = try allocator.alloc(config.RankedCandidate, policy.num_experts);
        errdefer allocator.free(scratch_candidates);

        const scratch_victims = try allocator.alloc(config.RankedVictim, policy.num_experts);
        errdefer allocator.free(scratch_victims);

        return .{
            .allocator = allocator,
            .policy = policy,
            .entries = entries,
            .layers = layers,
            .scratch_seen = scratch_seen,
            .scratch_unique = scratch_unique,
            .scratch_candidates = scratch_candidates,
            .scratch_victims = scratch_victims,
            .stats = .{},
        };
    }

    /// Releases all pre-allocated residency tables and scratch buffers.
    pub fn deinit(self: *ExpertPrefetcher) void {
        self.allocator.free(self.scratch_victims);
        self.allocator.free(self.scratch_candidates);
        self.allocator.free(self.scratch_unique);
        self.allocator.free(self.scratch_seen);
        self.allocator.free(self.layers);
        self.allocator.free(self.entries);
        self.* = undefined;
    }

    /// Records exact observed expert routing for a layer without altering routing decisions.
    pub fn recordLayerRouting(
        self: *ExpertPrefetcher,
        layer_idx: u16,
        expert_ids: []const u16,
        tick: u64,
    ) Error!void {
        if (layer_idx >= self.policy.num_layers) return error.InvalidLayer;

        const layer_entries = self.layerEntriesConst(layer_idx);
        @memset(self.scratch_seen, false);
        var unique_len: usize = 0;
        var hits: u64 = 0;
        var misses: u64 = 0;

        for (expert_ids) |expert_id| {
            if (expert_id >= self.policy.num_experts) return error.InvalidExpert;
            if (self.scratch_seen[expert_id]) continue;
            self.scratch_seen[expert_id] = true;
            self.scratch_unique[unique_len] = expert_id;
            unique_len += 1;
            if (layer_entries[expert_id].residency == .resident_vram) {
                hits += 1;
            } else {
                misses += 1;
            }
        }

        const next_hits = std.math.add(u64, self.stats.total_hits, hits) catch return error.CounterOverflow;
        const next_misses = std.math.add(u64, self.stats.total_misses, misses) catch return error.CounterOverflow;

        self.applyLayerAging(layer_idx, tick);
        const mutable_entries = self.layerEntries(layer_idx);
        for (self.scratch_unique[0..unique_len]) |expert_id| {
            mutable_entries[expert_id].score +|= 1;
            if (mutable_entries[expert_id].residency == .resident_vram) {
                if (tick > mutable_entries[expert_id].last_hit_tick) {
                    mutable_entries[expert_id].last_hit_tick = tick;
                }
            }
        }
        self.stats.total_hits = next_hits;
        self.stats.total_misses = next_misses;
    }

    /// Plans and stages deterministic lookahead prefetches within slot, byte, and hysteresis budgets.
    pub fn planLookaheadPrefetch(
        self: *ExpertPrefetcher,
        current_layer: u16,
        lookahead_layer: u16,
        candidate_experts: []const u16,
        tick: u64,
        out_actions: []PrefetchAction,
    ) Error!PrefetchPlan {
        if (current_layer >= self.policy.num_layers or lookahead_layer >= self.policy.num_layers) {
            return error.InvalidLayer;
        }

        const layer_meta = &self.layers[lookahead_layer];
        const layer_entries_const = self.layerEntriesConst(lookahead_layer);
        @memset(self.scratch_seen, false);

        var cand_len: usize = 0;
        var already_resident: u16 = 0;
        var already_inflight: u16 = 0;

        for (candidate_experts) |expert_id| {
            if (expert_id >= self.policy.num_experts) return error.InvalidExpert;
            if (self.scratch_seen[expert_id]) continue;
            self.scratch_seen[expert_id] = true;

            const entry = layer_entries_const[expert_id];
            switch (entry.residency) {
                .resident_vram => already_resident += 1,
                .staging_inflight => already_inflight += 1,
                .host_or_nvme => {
                    const effective = config.decayedScore(
                        entry.score,
                        layer_meta.last_aging_tick,
                        tick,
                        self.policy.aging_interval_ticks,
                    );
                    self.scratch_candidates[cand_len] = .{
                        .expert_id = expert_id,
                        .score = effective,
                    };
                    cand_len += 1;
                },
            }
        }

        std.mem.sort(
            config.RankedCandidate,
            self.scratch_candidates[0..cand_len],
            {},
            config.candidateLessThan,
        );

        const budget_cap: usize = self.policy.maxPrefetchesWithinBudget();
        const desired = @min(cand_len, budget_cap);
        const occupied = @as(usize, layer_meta.resident_count) + @as(usize, layer_meta.inflight_count);
        const free_slots = @as(usize, self.policy.resident_vram_slots_per_layer) - occupied;

        var victim_len: usize = 0;
        var actual_evictions: usize = 0;
        var scheduled_count: usize = desired;

        if (desired > free_slots) {
            const needed_victims = desired - free_slots;
            for (layer_entries_const, 0..) |entry, idx| {
                if (entry.residency != .resident_vram) continue;
                if (entry.pinned) continue;
                if (tick -| entry.last_hit_tick < self.policy.hysteresis_pin_ticks) continue;

                const effective = config.decayedScore(
                    entry.score,
                    layer_meta.last_aging_tick,
                    tick,
                    self.policy.aging_interval_ticks,
                );
                self.scratch_victims[victim_len] = .{
                    .expert_id = @intCast(idx),
                    .score = effective,
                    .last_hit_tick = entry.last_hit_tick,
                };
                victim_len += 1;
            }

            std.mem.sort(
                config.RankedVictim,
                self.scratch_victims[0..victim_len],
                {},
                config.victimLessThan,
            );

            actual_evictions = @min(needed_victims, victim_len);
            scheduled_count = free_slots + actual_evictions;
        }

        if (scheduled_count > out_actions.len) return error.OutputBufferTooSmall;

        const next_evictions = std.math.add(
            u64,
            self.stats.total_evictions,
            @as(u64, actual_evictions),
        ) catch return error.CounterOverflow;

        const scheduled_bytes = std.math.mul(
            u64,
            @as(u64, scheduled_count),
            self.policy.expert_bytes,
        ) catch return error.CounterOverflow;

        self.applyLayerAging(lookahead_layer, tick);
        const mutable_entries = self.layerEntries(lookahead_layer);
        for (0..scheduled_count) |i| {
            const cand = self.scratch_candidates[i];
            var evict_id: ?u16 = null;
            if (i >= free_slots) {
                const victim = self.scratch_victims[i - free_slots];
                evict_id = victim.expert_id;
                mutable_entries[victim.expert_id].residency = .host_or_nvme;
                layer_meta.resident_count -= 1;
            }
            mutable_entries[cand.expert_id].residency = .staging_inflight;
            layer_meta.inflight_count += 1;
            out_actions[i] = .{
                .layer_idx = lookahead_layer,
                .expert_id = cand.expert_id,
                .evict_expert_id = evict_id,
                .score = cand.score,
                .bytes = self.policy.expert_bytes,
            };
        }
        self.stats.total_evictions = next_evictions;

        return .{
            .current_layer = current_layer,
            .lookahead_layer = lookahead_layer,
            .scheduled_count = @intCast(scheduled_count),
            .evicted_count = @intCast(actual_evictions),
            .scheduled_bytes = scheduled_bytes,
            .already_resident_count = already_resident,
            .already_inflight_count = already_inflight,
            .skipped_budget_or_cap_count = @intCast(cand_len - desired),
            .skipped_no_victim_count = @intCast(desired - scheduled_count),
        };
    }

    /// Atomically commits a completed staging transfer into VRAM residency with overflow preflight.
    pub fn commitPrefetchComplete(
        self: *ExpertPrefetcher,
        layer_idx: u16,
        expert_id: u16,
        tick: u64,
    ) Error!void {
        const entry = try self.entryMut(layer_idx, expert_id);
        if (entry.residency != .staging_inflight) return error.NotStagingInflight;

        const next_prefetches = std.math.add(u64, self.stats.total_prefetches, 1) catch {
            return error.CounterOverflow;
        };

        const layer_meta = &self.layers[layer_idx];
        entry.residency = .resident_vram;
        entry.last_hit_tick = tick;
        layer_meta.inflight_count -= 1;
        layer_meta.resident_count += 1;
        self.stats.total_prefetches = next_prefetches;
    }

    /// Atomically cancels an in-flight staging transfer and frees its reserved VRAM slot.
    pub fn cancelPrefetch(self: *ExpertPrefetcher, layer_idx: u16, expert_id: u16) Error!void {
        const entry = try self.entryMut(layer_idx, expert_id);
        if (entry.residency != .staging_inflight) return error.NotStagingInflight;

        const layer_meta = &self.layers[layer_idx];
        entry.residency = .host_or_nvme;
        layer_meta.inflight_count -= 1;
    }

    /// Pins a resident VRAM expert against eviction until explicitly unpinned.
    pub fn pinExpert(self: *ExpertPrefetcher, layer_idx: u16, expert_id: u16) Error!void {
        const entry = try self.entryMut(layer_idx, expert_id);
        if (entry.residency != .resident_vram) return error.ExpertNotResident;
        if (!entry.pinned) {
            entry.pinned = true;
            self.layers[layer_idx].pinned_count += 1;
        }
    }

    /// Clears an explicit pin on a resident expert so hysteresis rules govern eviction.
    pub fn unpinExpert(self: *ExpertPrefetcher, layer_idx: u16, expert_id: u16) Error!void {
        const entry = try self.entryMut(layer_idx, expert_id);
        if (entry.pinned) {
            entry.pinned = false;
            self.layers[layer_idx].pinned_count -= 1;
        }
    }

    /// Applies deterministic right-shift aging for one layer up to tick.
    pub fn applyAgingForLayer(self: *ExpertPrefetcher, layer_idx: u16, tick: u64) Error!void {
        if (layer_idx >= self.policy.num_layers) return error.InvalidLayer;
        self.applyLayerAging(layer_idx, tick);
    }

    /// Evicts one unpinned resident VRAM expert atomically with counter overflow preflight.
    pub fn evictResidentExpert(self: *ExpertPrefetcher, layer_idx: u16, expert_id: u16) Error!void {
        const entry = try self.entryMut(layer_idx, expert_id);
        if (entry.residency != .resident_vram) return error.ExpertNotResident;
        if (entry.pinned) return error.ExpertPinned;
        const next_evictions = std.math.add(u64, self.stats.total_evictions, 1) catch {
            return error.CounterOverflow;
        };
        entry.residency = .host_or_nvme;
        self.layers[layer_idx].resident_count -= 1;
        self.stats.total_evictions = next_evictions;
    }

    /// Stages one cold expert into inflight VRAM residency under an explicit per-layer slot cap.
    pub fn stagePrefetchSlot(
        self: *ExpertPrefetcher,
        layer_idx: u16,
        expert_id: u16,
        slot_cap: u16,
    ) Error!void {
        if (slot_cap > self.policy.resident_vram_slots_per_layer) return error.InvalidSlotCap;
        const entry = try self.entryMut(layer_idx, expert_id);
        if (entry.residency != .host_or_nvme) return error.ExpertNotHostOrNvme;
        const meta = &self.layers[layer_idx];
        const occupied = @as(usize, meta.resident_count) + @as(usize, meta.inflight_count);
        if (occupied >= slot_cap) return error.LayerSlotCapExceeded;
        entry.residency = .staging_inflight;
        meta.inflight_count += 1;
    }

    /// Returns a snapshot of all lifetime integer statistics counters.
    pub fn snapshotStats(self: *const ExpertPrefetcher) PrefetchStats {
        return self.stats;
    }

    /// Returns the stored state for a single layer and expert.
    pub fn expertState(self: *const ExpertPrefetcher, layer_idx: u16, expert_id: u16) Error!ExpertState {
        const entry = try self.entryConst(layer_idx, expert_id);
        return .{
            .residency = entry.residency,
            .score = entry.score,
            .last_hit_tick = entry.last_hit_tick,
            .pinned = entry.pinned,
        };
    }

    /// Returns the effective right-shift aged score for a single expert at tick without mutating state.
    pub fn effectiveScore(
        self: *const ExpertPrefetcher,
        layer_idx: u16,
        expert_id: u16,
        tick: u64,
    ) Error!u64 {
        const entry = try self.entryConst(layer_idx, expert_id);
        return config.decayedScore(
            entry.score,
            self.layers[layer_idx].last_aging_tick,
            tick,
            self.policy.aging_interval_ticks,
        );
    }

    /// Returns per-layer residency, inflight, pin, and free-slot totals.
    pub fn layerSummary(self: *const ExpertPrefetcher, layer_idx: u16) Error!LayerSummary {
        if (layer_idx >= self.policy.num_layers) return error.InvalidLayer;
        const meta = self.layers[layer_idx];
        const occupied = meta.resident_count + meta.inflight_count;
        return .{
            .resident_count = meta.resident_count,
            .inflight_count = meta.inflight_count,
            .pinned_count = meta.pinned_count,
            .free_slots = self.policy.resident_vram_slots_per_layer - occupied,
            .last_aging_tick = meta.last_aging_tick,
        };
    }

    fn applyLayerAging(self: *ExpertPrefetcher, layer_idx: u16, tick: u64) void {
        const meta = &self.layers[layer_idx];
        if (tick <= meta.last_aging_tick) return;
        const epochs = (tick - meta.last_aging_tick) / self.policy.aging_interval_ticks;
        if (epochs == 0) return;

        const entries = self.layerEntries(layer_idx);
        if (epochs >= 64) {
            for (entries) |*entry| entry.score = 0;
        } else {
            const shift: u6 = @intCast(epochs);
            for (entries) |*entry| entry.score >>= shift;
        }
        meta.last_aging_tick += epochs * self.policy.aging_interval_ticks;
    }

    fn layerEntries(self: *ExpertPrefetcher, layer_idx: u16) []ExpertEntry {
        const stride: usize = self.policy.num_experts;
        const start = @as(usize, layer_idx) * stride;
        return self.entries[start .. start + stride];
    }

    fn layerEntriesConst(self: *const ExpertPrefetcher, layer_idx: u16) []const ExpertEntry {
        const stride: usize = self.policy.num_experts;
        const start = @as(usize, layer_idx) * stride;
        return self.entries[start .. start + stride];
    }

    fn entryMut(self: *ExpertPrefetcher, layer_idx: u16, expert_id: u16) Error!*ExpertEntry {
        if (layer_idx >= self.policy.num_layers) return error.InvalidLayer;
        if (expert_id >= self.policy.num_experts) return error.InvalidExpert;
        const idx = @as(usize, layer_idx) * @as(usize, self.policy.num_experts) + @as(usize, expert_id);
        return &self.entries[idx];
    }

    fn entryConst(self: *const ExpertPrefetcher, layer_idx: u16, expert_id: u16) Error!*const ExpertEntry {
        if (layer_idx >= self.policy.num_layers) return error.InvalidLayer;
        if (expert_id >= self.policy.num_experts) return error.InvalidExpert;
        const idx = @as(usize, layer_idx) * @as(usize, self.policy.num_experts) + @as(usize, expert_id);
        return &self.entries[idx];
    }
};
