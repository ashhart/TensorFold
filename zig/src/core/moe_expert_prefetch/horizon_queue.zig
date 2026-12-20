//! Multi-layer routing-horizon prefetch queue with integer latency accounting and receipts.
const std = @import("std");
const config = @import("config.zig");
const prefetcher = @import("prefetcher.zig");
const types = @import("horizon_types.zig");

pub const max_horizon_layers = types.max_horizon_layers;
pub const max_queue_entries = types.max_queue_entries;
pub const HorizonError = types.HorizonError;
pub const HorizonConfig = types.HorizonConfig;
pub const LayerCandidates = types.LayerCandidates;
pub const QueuedPrefetch = types.QueuedPrefetch;
pub const ReceiptKind = types.ReceiptKind;
pub const ResidencyReceipt = types.ResidencyReceipt;
pub const HorizonPlan = types.HorizonPlan;
pub const HorizonStats = types.HorizonStats;
pub const transferDurationUs = types.transferDurationUs;
pub const availableHideWindowUs = types.availableHideWindowUs;

pub const HorizonQueue = struct {
    allocator: std.mem.Allocator,
    num_layers: u16,
    num_experts: u16,
    expert_bytes: u64,
    cfg: HorizonConfig,
    active: []QueuedPrefetch,
    active_len: usize = 0,
    scratch_seen: []bool,
    scratch_inflight: []bool,
    scratch_candidates: []types.HorizonCandidate,
    scratch_victims: []config.RankedVictim,
    scratch_victim_offsets: []usize,
    scratch_victim_counts: []usize,
    scratch_victim_cursor: []usize,
    scratch_occupied: []u16,
    scratch_layer_caps: []u16,
    scratch_planned: []QueuedPrefetch,
    stats: HorizonStats = .{},

    /// Pre-allocates bounded horizon queue and scratch tables with zero hot-path allocations.
    pub fn init(
        allocator: std.mem.Allocator,
        policy: config.PrefetchPolicy,
        cfg: HorizonConfig,
    ) HorizonError!HorizonQueue {
        try policy.validate();
        try cfg.validate();

        const horizon_slots = @as(usize, cfg.horizon_layers) * @as(usize, policy.num_experts);
        const active = try allocator.alloc(QueuedPrefetch, cfg.max_queue_depth);
        errdefer allocator.free(active);

        const scratch_seen = try allocator.alloc(bool, horizon_slots);
        errdefer allocator.free(scratch_seen);
        @memset(scratch_seen, false);

        const scratch_inflight = try allocator.alloc(bool, horizon_slots);
        errdefer allocator.free(scratch_inflight);
        @memset(scratch_inflight, false);

        const scratch_candidates = try allocator.alloc(types.HorizonCandidate, horizon_slots);
        errdefer allocator.free(scratch_candidates);

        const scratch_victims = try allocator.alloc(config.RankedVictim, horizon_slots);
        errdefer allocator.free(scratch_victims);

        const scratch_victim_offsets = try allocator.alloc(usize, cfg.horizon_layers);
        errdefer allocator.free(scratch_victim_offsets);

        const scratch_victim_counts = try allocator.alloc(usize, cfg.horizon_layers);
        errdefer allocator.free(scratch_victim_counts);

        const scratch_victim_cursor = try allocator.alloc(usize, cfg.horizon_layers);
        errdefer allocator.free(scratch_victim_cursor);

        const scratch_occupied = try allocator.alloc(u16, cfg.horizon_layers);
        errdefer allocator.free(scratch_occupied);

        const scratch_layer_caps = try allocator.alloc(u16, cfg.horizon_layers);
        errdefer allocator.free(scratch_layer_caps);

        const scratch_planned = try allocator.alloc(QueuedPrefetch, cfg.max_step_prefetches);
        errdefer allocator.free(scratch_planned);

        return .{
            .allocator = allocator,
            .num_layers = policy.num_layers,
            .num_experts = policy.num_experts,
            .expert_bytes = policy.expert_bytes,
            .cfg = cfg,
            .active = active,
            .active_len = 0,
            .scratch_seen = scratch_seen,
            .scratch_inflight = scratch_inflight,
            .scratch_candidates = scratch_candidates,
            .scratch_victims = scratch_victims,
            .scratch_victim_offsets = scratch_victim_offsets,
            .scratch_victim_counts = scratch_victim_counts,
            .scratch_victim_cursor = scratch_victim_cursor,
            .scratch_occupied = scratch_occupied,
            .scratch_layer_caps = scratch_layer_caps,
            .scratch_planned = scratch_planned,
            .stats = .{},
        };
    }

    /// Releases all pre-allocated queue and scratch storage.
    pub fn deinit(self: *HorizonQueue) void {
        self.allocator.free(self.scratch_planned);
        self.allocator.free(self.scratch_layer_caps);
        self.allocator.free(self.scratch_occupied);
        self.allocator.free(self.scratch_victim_cursor);
        self.allocator.free(self.scratch_victim_counts);
        self.allocator.free(self.scratch_victim_offsets);
        self.allocator.free(self.scratch_victims);
        self.allocator.free(self.scratch_candidates);
        self.allocator.free(self.scratch_inflight);
        self.allocator.free(self.scratch_seen);
        self.allocator.free(self.active);
        self.* = undefined;
    }

    /// Plans multi-layer lookahead prefetches across L+1..L+H atomically without routing mutation.
    pub fn planHorizon(
        self: *HorizonQueue,
        pf: *prefetcher.ExpertPrefetcher,
        layer_slot_caps: ?[]const u16,
        current_layer: u16,
        horizon_candidates: []const LayerCandidates,
        tick: u64,
        out_scheduled: []QueuedPrefetch,
        out_receipts: []ResidencyReceipt,
    ) HorizonError!HorizonPlan {
        try self.validateInputs(pf, layer_slot_caps, current_layer, horizon_candidates);

        const horizon_start: u16 = current_layer + 1;
        const max_end: u16 = @min(self.num_layers, current_layer +| self.cfg.horizon_layers +| 1);
        const horizon_span: usize = if (horizon_start < max_end) max_end - horizon_start else 0;
        const horizon_end: u16 = if (horizon_span > 0) max_end - 1 else current_layer;

        const used_seen = horizon_span * @as(usize, self.num_experts);
        @memset(self.scratch_seen[0..used_seen], false);
        @memset(self.scratch_inflight[0..used_seen], false);

        var stale_count: usize = 0;
        for (self.active[0..self.active_len]) |item| {
            if (item.layer_idx <= current_layer) {
                stale_count += 1;
            } else if (item.layer_idx < max_end) {
                // In-window inflight set, so each candidate below checks membership in O(1).
                const h_idx: usize = item.layer_idx - horizon_start;
                self.scratch_inflight[h_idx * @as(usize, self.num_experts) + item.expert_id] = true;
            }
        }
        const remaining_active = self.active_len - stale_count;

        var cand_len: usize = 0;
        var dedup_resident: u16 = 0;
        var dedup_inflight: u16 = 0;
        for (horizon_candidates) |lc| {
            if (lc.layer_idx < horizon_start or lc.layer_idx >= max_end) continue;
            const h_idx: usize = lc.layer_idx - horizon_start;
            const row_base = h_idx * @as(usize, self.num_experts);
            for (lc.expert_ids) |eid| {
                const seen_idx = row_base + @as(usize, eid);
                if (self.scratch_seen[seen_idx]) continue;
                self.scratch_seen[seen_idx] = true;

                const state = try pf.expertState(lc.layer_idx, eid);
                switch (state.residency) {
                    .resident_vram => dedup_resident += 1,
                    .staging_inflight => dedup_inflight += 1,
                    .host_or_nvme => {
                        if (self.scratch_inflight[seen_idx]) {
                            dedup_inflight += 1;
                            continue;
                        }
                        self.scratch_candidates[cand_len] = .{
                            .distance = lc.layer_idx - current_layer,
                            .layer_idx = lc.layer_idx,
                            .expert_id = eid,
                            .score = try pf.effectiveScore(lc.layer_idx, eid, tick),
                        };
                        cand_len += 1;
                    },
                }
            }
        }
        std.mem.sort(
            types.HorizonCandidate,
            self.scratch_candidates[0..cand_len],
            {},
            types.horizonCandidateLessThan,
        );

        try self.collectHorizonVictims(pf, layer_slot_caps, horizon_start, horizon_span, tick);

        const item_transfer_us = try transferDurationUs(
            self.expert_bytes,
            self.cfg.bandwidth_bytes_per_ms,
            self.cfg.transfer_overhead_us,
        );

        var planned_len: usize = 0;
        var evict_count: usize = 0;
        var skipped_budget: u16 = 0;
        var skipped_hysteresis: u16 = 0;
        var skipped_no_victim: u16 = 0;
        var scheduled_bytes: u64 = 0;
        var cum_transfer_us: u64 = 0;
        var max_exposed_stall_us: u64 = 0;

        for (self.scratch_candidates[0..cand_len]) |cand| {
            if (remaining_active + planned_len >= self.cfg.max_queue_depth or
                planned_len >= self.cfg.max_step_prefetches)
            {
                skipped_budget += 1;
                continue;
            }
            const next_bytes = std.math.add(u64, scheduled_bytes, self.expert_bytes) catch {
                skipped_budget += 1;
                continue;
            };
            if (next_bytes > self.cfg.step_byte_budget) {
                skipped_budget += 1;
                continue;
            }

            const h_idx: usize = cand.layer_idx - horizon_start;
            const cap = self.scratch_layer_caps[h_idx];
            const occupied = self.scratch_occupied[h_idx];
            if (occupied > cap) {
                skipped_budget += 1;
                continue;
            }

            var evict_id: ?u16 = null;
            if (occupied == cap) {
                if (cap == 0) {
                    skipped_budget += 1;
                    continue;
                }
                const cur = self.scratch_victim_cursor[h_idx];
                if (cur >= self.scratch_victim_counts[h_idx]) {
                    skipped_no_victim += 1;
                    continue;
                }
                const victim = self.scratch_victims[self.scratch_victim_offsets[h_idx] + cur];
                const min_req: u128 = @as(u128, victim.score) +
                    @as(u128, self.cfg.hysteresis_score_margin);
                if (@as(u128, cand.score) < min_req) {
                    skipped_hysteresis += 1;
                    continue;
                }
                evict_id = victim.expert_id;
                self.scratch_victim_cursor[h_idx] = cur + 1;
                evict_count += 1;
            } else {
                self.scratch_occupied[h_idx] = occupied + 1;
            }

            const next_cum = std.math.add(u64, cum_transfer_us, item_transfer_us) catch {
                return error.CounterOverflow;
            };
            const hide_us = try availableHideWindowUs(
                current_layer,
                cand.layer_idx,
                self.cfg.layer_compute_budget_us,
            );
            const stall_us = next_cum -| hide_us;
            max_exposed_stall_us = @max(max_exposed_stall_us, stall_us);
            cum_transfer_us = next_cum;
            scheduled_bytes = next_bytes;

            self.scratch_planned[planned_len] = .{
                .layer_idx = cand.layer_idx,
                .expert_id = cand.expert_id,
                .distance = cand.distance,
                .evict_expert_id = evict_id,
                .score = cand.score,
                .bytes = self.expert_bytes,
                .est_transfer_us = item_transfer_us,
                .hide_window_us = hide_us,
                .exposed_stall_us = stall_us,
                .enqueued_tick = tick,
            };
            planned_len += 1;
        }

        if (planned_len > out_scheduled.len or stale_count + evict_count > out_receipts.len) {
            return error.OutputBufferTooSmall;
        }

        const next_stats = try self.preflightStats(
            pf,
            planned_len,
            stale_count,
            evict_count,
            @as(u64, dedup_resident) + @as(u64, dedup_inflight),
            skipped_hysteresis,
            scheduled_bytes,
        );

        var receipt_idx: usize = 0;
        var write_idx: usize = 0;
        for (self.active[0..self.active_len]) |item| {
            if (item.layer_idx <= current_layer) {
                const st = try pf.expertState(item.layer_idx, item.expert_id);
                const was_inflight = st.residency == .staging_inflight;
                if (was_inflight) try pf.cancelPrefetch(item.layer_idx, item.expert_id);
                out_receipts[receipt_idx] = .{
                    .kind = .stale_layer_cancelled,
                    .layer_idx = item.layer_idx,
                    .expert_id = item.expert_id,
                    .replaced_by_expert_id = null,
                    .freed_bytes = if (was_inflight) self.expert_bytes else 0,
                    .tick = tick,
                };
                receipt_idx += 1;
            } else {
                self.active[write_idx] = item;
                write_idx += 1;
            }
        }
        self.active_len = write_idx;

        for (0..horizon_span) |h_idx| {
            try pf.applyAgingForLayer(horizon_start + @as(u16, @intCast(h_idx)), tick);
        }

        for (self.scratch_planned[0..planned_len], 0..) |item, i| {
            const h_idx: usize = item.layer_idx - horizon_start;
            if (item.evict_expert_id) |victim_id| {
                try pf.evictResidentExpert(item.layer_idx, victim_id);
                out_receipts[receipt_idx] = .{
                    .kind = .evicted,
                    .layer_idx = item.layer_idx,
                    .expert_id = victim_id,
                    .replaced_by_expert_id = item.expert_id,
                    .freed_bytes = self.expert_bytes,
                    .tick = tick,
                };
                receipt_idx += 1;
            }
            try pf.stagePrefetchSlot(item.layer_idx, item.expert_id, self.scratch_layer_caps[h_idx]);
            self.active[self.active_len] = item;
            self.active_len += 1;
            out_scheduled[i] = item;
        }
        self.stats = next_stats;

        return .{
            .current_layer = current_layer,
            .horizon_end_layer = horizon_end,
            .scheduled_count = @intCast(planned_len),
            .evicted_count = @intCast(evict_count),
            .cancelled_stale_count = @intCast(stale_count),
            .dedup_resident_count = dedup_resident,
            .dedup_inflight_count = dedup_inflight,
            .skipped_budget_count = skipped_budget,
            .skipped_hysteresis_count = skipped_hysteresis,
            .skipped_no_victim_count = skipped_no_victim,
            .scheduled_bytes = scheduled_bytes,
            .total_transfer_us = cum_transfer_us,
            .overlapped_us = cum_transfer_us -| max_exposed_stall_us,
            .exposed_stall_us = max_exposed_stall_us,
        };
    }

    /// Atomically completes an active queued prefetch and promotes it into VRAM residency.
    pub fn completePrefetch(
        self: *HorizonQueue,
        pf: *prefetcher.ExpertPrefetcher,
        layer_idx: u16,
        expert_id: u16,
        tick: u64,
    ) HorizonError!void {
        try self.validatePrefetcher(pf);
        const pos = self.findActiveIndex(layer_idx, expert_id) orelse return error.NotInQueue;
        const next_completed = std.math.add(u64, self.stats.total_completed, 1) catch {
            return error.CounterOverflow;
        };
        try pf.commitPrefetchComplete(layer_idx, expert_id, tick);
        self.removeActiveAt(pos);
        self.stats.total_completed = next_completed;
    }

    /// Atomically cancels an active queued prefetch and emits an explicit cancellation receipt.
    pub fn cancelPrefetch(
        self: *HorizonQueue,
        pf: *prefetcher.ExpertPrefetcher,
        layer_idx: u16,
        expert_id: u16,
        tick: u64,
    ) HorizonError!ResidencyReceipt {
        try self.validatePrefetcher(pf);
        const pos = self.findActiveIndex(layer_idx, expert_id) orelse return error.NotInQueue;
        const next_cancelled = std.math.add(u64, self.stats.total_cancelled, 1) catch {
            return error.CounterOverflow;
        };
        try pf.cancelPrefetch(layer_idx, expert_id);
        self.removeActiveAt(pos);
        self.stats.total_cancelled = next_cancelled;
        return .{
            .kind = .cancelled,
            .layer_idx = layer_idx,
            .expert_id = expert_id,
            .replaced_by_expert_id = null,
            .freed_bytes = self.expert_bytes,
            .tick = tick,
        };
    }

    /// Returns whether (layer_idx, expert_id) currently has an active inflight queue entry.
    pub fn isInflight(self: *const HorizonQueue, layer_idx: u16, expert_id: u16) bool {
        return self.findActiveIndex(layer_idx, expert_id) != null;
    }

    /// Returns the live slice of currently active queued prefetches.
    pub fn activeSlice(self: *const HorizonQueue) []const QueuedPrefetch {
        return self.active[0..self.active_len];
    }

    /// Returns a snapshot of lifetime horizon queue integer counters.
    pub fn snapshotStats(self: *const HorizonQueue) HorizonStats {
        return self.stats;
    }

    fn validateInputs(
        self: *const HorizonQueue,
        pf: *const prefetcher.ExpertPrefetcher,
        layer_slot_caps: ?[]const u16,
        current_layer: u16,
        horizon_candidates: []const LayerCandidates,
    ) HorizonError!void {
        try self.validatePrefetcher(pf);
        if (current_layer >= self.num_layers) return error.InvalidLayer;
        if (layer_slot_caps) |caps| {
            if (caps.len != self.num_layers) return error.InvalidSlotCap;
            for (caps) |cap| {
                if (cap > pf.policy.resident_vram_slots_per_layer) return error.InvalidSlotCap;
            }
        }
        for (horizon_candidates) |lc| {
            if (lc.layer_idx >= self.num_layers) return error.InvalidLayer;
            for (lc.expert_ids) |eid| {
                if (eid >= self.num_experts) return error.InvalidExpert;
            }
        }
    }

    fn collectHorizonVictims(
        self: *HorizonQueue,
        pf: *const prefetcher.ExpertPrefetcher,
        layer_slot_caps: ?[]const u16,
        horizon_start: u16,
        horizon_span: usize,
        tick: u64,
    ) HorizonError!void {
        var total_victims: usize = 0;
        for (0..horizon_span) |h_idx| {
            const layer_idx: u16 = horizon_start + @as(u16, @intCast(h_idx));
            const summary = try pf.layerSummary(layer_idx);
            self.scratch_occupied[h_idx] = summary.resident_count + summary.inflight_count;
            self.scratch_layer_caps[h_idx] = if (layer_slot_caps) |caps|
                caps[layer_idx]
            else
                pf.policy.resident_vram_slots_per_layer;
            self.scratch_victim_offsets[h_idx] = total_victims;
            self.scratch_victim_cursor[h_idx] = 0;

            var count: usize = 0;
            for (0..self.num_experts) |eid_usize| {
                const eid: u16 = @intCast(eid_usize);
                const st = try pf.expertState(layer_idx, eid);
                if (st.residency != .resident_vram or st.pinned) continue;
                if (tick -| st.last_hit_tick < pf.policy.hysteresis_pin_ticks) continue;
                self.scratch_victims[total_victims + count] = .{
                    .expert_id = eid,
                    .score = try pf.effectiveScore(layer_idx, eid, tick),
                    .last_hit_tick = st.last_hit_tick,
                };
                count += 1;
            }
            std.mem.sort(
                config.RankedVictim,
                self.scratch_victims[total_victims .. total_victims + count],
                {},
                config.victimLessThan,
            );
            self.scratch_victim_counts[h_idx] = count;
            total_victims += count;
        }
    }

    fn preflightStats(
        self: *const HorizonQueue,
        pf: *const prefetcher.ExpertPrefetcher,
        planned_len: usize,
        stale_count: usize,
        evict_count: usize,
        dedup_total: u64,
        skipped_hysteresis: u16,
        scheduled_bytes: u64,
    ) HorizonError!HorizonStats {
        _ = std.math.add(u64, pf.stats.total_evictions, @as(u64, evict_count)) catch {
            return error.CounterOverflow;
        };
        return .{
            .total_scheduled = std.math.add(u64, self.stats.total_scheduled, planned_len) catch
                return error.CounterOverflow,
            .total_completed = self.stats.total_completed,
            .total_cancelled = self.stats.total_cancelled,
            .total_stale_cancelled = std.math.add(u64, self.stats.total_stale_cancelled, stale_count) catch
                return error.CounterOverflow,
            .total_evicted = std.math.add(u64, self.stats.total_evicted, evict_count) catch
                return error.CounterOverflow,
            .total_dedup_hits = std.math.add(u64, self.stats.total_dedup_hits, dedup_total) catch
                return error.CounterOverflow,
            .total_hysteresis_blocks = std.math.add(
                u64,
                self.stats.total_hysteresis_blocks,
                skipped_hysteresis,
            ) catch return error.CounterOverflow,
            .total_bytes_scheduled = std.math.add(
                u64,
                self.stats.total_bytes_scheduled,
                scheduled_bytes,
            ) catch return error.CounterOverflow,
        };
    }

    fn validatePrefetcher(
        self: *const HorizonQueue,
        pf: *const prefetcher.ExpertPrefetcher,
    ) HorizonError!void {
        if (pf.policy.num_layers != self.num_layers or
            pf.policy.num_experts != self.num_experts or
            pf.policy.expert_bytes != self.expert_bytes)
        {
            return error.PolicyMismatch;
        }
    }

    fn findActiveIndex(self: *const HorizonQueue, layer_idx: u16, expert_id: u16) ?usize {
        for (self.active[0..self.active_len], 0..) |item, idx| {
            if (item.layer_idx == layer_idx and item.expert_id == expert_id) return idx;
        }
        return null;
    }

    fn removeActiveAt(self: *HorizonQueue, pos: usize) void {
        var i = pos;
        while (i + 1 < self.active_len) : (i += 1) {
            self.active[i] = self.active[i + 1];
        }
        self.active_len -= 1;
    }
};
