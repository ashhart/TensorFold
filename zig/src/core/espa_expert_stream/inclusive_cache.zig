//! Inclusive 3-tier (GPU <= Host <= SSD) multi-layer MoE expert cache with 1-anchor/layer LRU and DMA pin safety.
const std = @import("std");
const types = @import("cache_types.zig");
const planner = @import("decode_planner.zig");

pub const ExpertId = types.ExpertId;
pub const page_align = types.page_align;
pub const none = types.none;
pub const Tier = types.Tier;
pub const TransferKind = types.TransferKind;
pub const Config = types.Config;
pub const CacheError = types.CacheError;
pub const TransferTicket = types.TransferTicket;
pub const DecodePlan = types.DecodePlan;
pub const Stats = types.Stats;

const ExpertMeta = types.ExpertMeta;
const GpuSlot = types.GpuSlot;
const HostSlot = types.HostSlot;
const LayerMeta = types.LayerMeta;

/// Deterministic inclusive GPU <= Host <= SSD expert residency manager with zero hot-path allocations.
pub const InclusiveCache = struct {
    allocator: std.mem.Allocator,
    config: Config,
    experts: []ExpertMeta,
    gpu_slots: []GpuSlot,
    host_slots: []HostSlot,
    layers: []LayerMeta,
    scratch_seen: []bool,
    scratch_unique: []u16,
    tick: u64 = 0,
    stats: Stats = .{},

    pub const Error = CacheError || std.mem.Allocator.Error;

    pub fn init(allocator: std.mem.Allocator, config: Config) Error!InclusiveCache {
        try config.validate();
        const total_experts: usize = @as(usize, config.num_layers) * @as(usize, config.experts_per_layer);

        const experts = try allocator.alloc(ExpertMeta, total_experts);
        errdefer allocator.free(experts);
        @memset(experts, .{});

        const gpu_slots = try allocator.alloc(GpuSlot, config.gpu_slots);
        errdefer allocator.free(gpu_slots);
        @memset(gpu_slots, .{});

        const host_slots = try allocator.alloc(HostSlot, config.host_slots);
        errdefer allocator.free(host_slots);
        @memset(host_slots, .{});

        const layers = try allocator.alloc(LayerMeta, config.num_layers);
        errdefer allocator.free(layers);
        @memset(layers, .{});

        const scratch_seen = try allocator.alloc(bool, config.experts_per_layer);
        errdefer allocator.free(scratch_seen);
        @memset(scratch_seen, false);

        const scratch_unique = try allocator.alloc(u16, config.experts_per_layer);
        errdefer allocator.free(scratch_unique);

        return .{
            .allocator = allocator,
            .config = config,
            .experts = experts,
            .gpu_slots = gpu_slots,
            .host_slots = host_slots,
            .layers = layers,
            .scratch_seen = scratch_seen,
            .scratch_unique = scratch_unique,
        };
    }

    pub fn deinit(self: *InclusiveCache) void {
        self.allocator.free(self.scratch_unique);
        self.allocator.free(self.scratch_seen);
        self.allocator.free(self.layers);
        self.allocator.free(self.host_slots);
        self.allocator.free(self.gpu_slots);
        self.allocator.free(self.experts);
        self.* = undefined;
    }

    pub fn expertIdOf(self: *const InclusiveCache, flat: u32) ExpertId {
        const epl: u32 = self.config.experts_per_layer;
        return .{ .layer = @intCast(flat / epl), .expert = @intCast(flat % epl) };
    }

    fn flatOf(self: *const InclusiveCache, id: ExpertId) CacheError!u32 {
        if (id.layer >= self.config.num_layers or id.expert >= self.config.experts_per_layer) {
            return error.InvalidExpertId;
        }
        return @as(u32, id.layer) * @as(u32, self.config.experts_per_layer) + @as(u32, id.expert);
    }

    fn nextTick(self: *InclusiveCache) CacheError!u64 {
        self.tick = std.math.add(u64, self.tick, 1) catch return error.Overflow;
        return self.tick;
    }

    /// Sets or clears the designated 1-per-layer anchor expert for `layer`.
    pub fn setLayerAnchor(self: *InclusiveCache, layer: u16, expert: ?u16) CacheError!void {
        if (layer >= self.config.num_layers) return error.InvalidLayer;
        if (expert) |e| {
            if (e >= self.config.experts_per_layer) return error.InvalidExpertId;
        }
        self.layers[layer].explicit_anchor = expert;
    }

    /// Returns the ready residency tier of `id` (in-flight staging counts as its prior ready tier).
    pub fn residency(self: *const InclusiveCache, id: ExpertId) CacheError!Tier {
        const flat = try self.flatOf(id);
        const meta = self.experts[flat];
        if (meta.gpu_slot != none and !meta.in_flight_h2d and !meta.in_flight_ssd) return .gpu;
        if (meta.host_slot != none and !meta.in_flight_ssd) return .host;
        return .ssd;
    }

    /// Returns the GPU slot index of a ready GPU-resident expert, or `null`.
    pub fn gpuSlotOf(self: *const InclusiveCache, id: ExpertId) CacheError!?u32 {
        const flat = try self.flatOf(id);
        const meta = self.experts[flat];
        if (meta.gpu_slot != none and !meta.in_flight_h2d and !meta.in_flight_ssd) return meta.gpu_slot;
        return null;
    }

    /// Returns the Host slot index of a ready Host-resident expert, or `null`.
    pub fn hostSlotOf(self: *const InclusiveCache, id: ExpertId) CacheError!?u32 {
        const flat = try self.flatOf(id);
        const meta = self.experts[flat];
        if (meta.host_slot != none and !meta.in_flight_ssd) return meta.host_slot;
        return null;
    }

    /// Touches a ready GPU-resident expert to advance its LRU recency timestamp on both GPU and Host.
    pub fn touchGpu(self: *InclusiveCache, id: ExpertId) CacheError!u32 {
        const flat = try self.flatOf(id);
        const meta = self.experts[flat];
        if (meta.gpu_slot == none or meta.in_flight_h2d or meta.in_flight_ssd) return error.NotGpuResident;
        const t = try self.nextTick();
        self.gpu_slots[meta.gpu_slot].last_access_tick = t;
        self.host_slots[meta.host_slot].last_access_tick = t;
        return meta.gpu_slot;
    }

    /// Increments the active compute/step pin refcount on a GPU-resident expert so it cannot be evicted.
    pub fn pinGpu(self: *InclusiveCache, id: ExpertId) CacheError!u32 {
        const flat = try self.flatOf(id);
        const meta = self.experts[flat];
        if (meta.gpu_slot == none or meta.in_flight_h2d or meta.in_flight_ssd) return error.NotGpuResident;
        const slot = &self.gpu_slots[meta.gpu_slot];
        slot.pinned_count = std.math.add(u16, slot.pinned_count, 1) catch return error.PinOverflow;
        return meta.gpu_slot;
    }

    /// Decrements the active compute/step pin refcount on a GPU-resident expert.
    pub fn unpinGpu(self: *InclusiveCache, id: ExpertId) CacheError!void {
        const flat = try self.flatOf(id);
        const meta = self.experts[flat];
        if (meta.gpu_slot == none) return error.NotGpuResident;
        const slot = &self.gpu_slots[meta.gpu_slot];
        if (slot.pinned_count == 0) return error.PinUnderflow;
        slot.pinned_count -= 1;
    }

    /// Increments the in-flight DMA refcount on a Host-resident expert so Host eviction skips it.
    pub fn pinHostDma(self: *InclusiveCache, id: ExpertId) CacheError!u32 {
        const flat = try self.flatOf(id);
        const meta = self.experts[flat];
        if (meta.host_slot == none or meta.in_flight_ssd) return error.NotHostResident;
        const slot = &self.host_slots[meta.host_slot];
        slot.dma_pin_count = std.math.add(u16, slot.dma_pin_count, 1) catch return error.PinOverflow;
        return meta.host_slot;
    }

    /// Decrements the in-flight DMA refcount on a Host-resident expert.
    pub fn unpinHostDma(self: *InclusiveCache, id: ExpertId) CacheError!void {
        const flat = try self.flatOf(id);
        const meta = self.experts[flat];
        if (meta.host_slot == none) return error.NotHostResident;
        const slot = &self.host_slots[meta.host_slot];
        if (slot.dma_pin_count == 0) return error.PinUnderflow;
        slot.dma_pin_count -= 1;
    }

    fn isGpuSlotAnchor(self: *const InclusiveCache, slot_idx: u32) bool {
        if (!self.config.anchor_per_layer) return false;
        const slot = self.gpu_slots[slot_idx];
        if (slot.expert_flat == none) return false;
        const lm = self.layers[slot.layer];
        if (lm.gpu_resident_count <= 1) return true;
        if (lm.explicit_anchor) |exp| return self.expertIdOf(slot.expert_flat).expert == exp;
        return false;
    }

    fn isHostSlotAnchor(self: *const InclusiveCache, slot_idx: u32) bool {
        if (!self.config.anchor_per_layer) return false;
        const slot = self.host_slots[slot_idx];
        if (slot.expert_flat == none) return false;
        const lm = self.layers[slot.layer];
        if (lm.host_resident_count <= 1) return true;
        if (lm.explicit_anchor) |exp| return self.expertIdOf(slot.expert_flat).expert == exp;
        return false;
    }

    fn acquireGpuSlot(self: *InclusiveCache) CacheError!u32 {
        for (self.gpu_slots, 0..) |slot, i| {
            if (slot.expert_flat == none) return @intCast(i);
        }
        var best_non_anchor: ?u32 = null;
        var best_non_anchor_tick: u64 = std.math.maxInt(u64);
        var best_anchor: ?u32 = null;
        var best_anchor_tick: u64 = std.math.maxInt(u64);

        for (self.gpu_slots, 0..) |slot, i| {
            if (slot.pinned_count > 0 or slot.pending_load) continue;
            if (self.config.unified_memory and self.host_slots[i].dma_pin_count > 0) continue;
            const idx: u32 = @intCast(i);
            if (self.isGpuSlotAnchor(idx)) {
                if (best_anchor == null or slot.last_access_tick < best_anchor_tick) {
                    best_anchor = idx;
                    best_anchor_tick = slot.last_access_tick;
                }
            } else {
                if (best_non_anchor == null or slot.last_access_tick < best_non_anchor_tick) {
                    best_non_anchor = idx;
                    best_non_anchor_tick = slot.last_access_tick;
                }
            }
        }

        const victim = if (best_non_anchor) |v| blk: {
            if (best_anchor != null and best_anchor_tick < best_non_anchor_tick) {
                self.stats.anchor_evictions_avoided += 1;
            }
            break :blk v;
        } else best_anchor orelse return error.GpuSlotsExhausted;

        self.evictGpuSlotMetadataOnly(victim);
        return victim;
    }

    fn evictGpuSlotMetadataOnly(self: *InclusiveCache, slot_idx: u32) void {
        const slot = &self.gpu_slots[slot_idx];
        const flat = slot.expert_flat;
        if (flat == none) return;
        self.layers[slot.layer].gpu_resident_count -= 1;
        self.experts[flat].gpu_slot = none;
        self.experts[flat].in_flight_h2d = false;
        slot.* = .{};
        self.stats.gpu_evictions += 1;
        if (self.config.unified_memory) {
            const hs = &self.host_slots[slot_idx];
            self.layers[hs.layer].host_resident_count -= 1;
            self.experts[flat].host_slot = none;
            self.experts[flat].in_flight_ssd = false;
            hs.* = .{};
            self.stats.host_evictions += 1;
        }
    }

    fn acquireHostSlot(self: *InclusiveCache) CacheError!u32 {
        if (self.config.unified_memory) return self.acquireGpuSlot();
        for (self.host_slots, 0..) |slot, i| {
            if (slot.expert_flat == none) return @intCast(i);
        }

        var best: [4]?u32 = .{ null, null, null, null };
        var best_tick: [4]u64 = .{
            std.math.maxInt(u64),
            std.math.maxInt(u64),
            std.math.maxInt(u64),
            std.math.maxInt(u64),
        };

        for (self.host_slots, 0..) |slot, i| {
            if (slot.dma_pin_count > 0 or slot.pending_ssd) continue;
            const meta = self.experts[slot.expert_flat];
            const on_gpu = meta.gpu_slot != none;
            if (on_gpu) {
                const gs = self.gpu_slots[meta.gpu_slot];
                if (gs.pinned_count > 0 or gs.pending_load) continue;
            }
            const idx: u32 = @intCast(i);
            const is_anchor = self.isHostSlotAnchor(idx) or (on_gpu and self.isGpuSlotAnchor(meta.gpu_slot));
            const bucket: usize = (@as(usize, @intFromBool(on_gpu)) << 1) | @as(usize, @intFromBool(is_anchor));
            if (best[bucket] == null or slot.last_access_tick < best_tick[bucket]) {
                best[bucket] = idx;
                best_tick[bucket] = slot.last_access_tick;
            }
        }

        var chosen_bucket: ?usize = null;
        for (0..4) |b| {
            if (best[b] != null) {
                chosen_bucket = b;
                break;
            }
        }
        const cb = chosen_bucket orelse return error.HostSlotsExhausted;
        if ((cb & 1) == 0 and best[cb | 1] != null and best_tick[cb | 1] < best_tick[cb]) {
            self.stats.anchor_evictions_avoided += 1;
        }

        const victim = best[cb].?;
        const flat = self.host_slots[victim].expert_flat;
        const meta = &self.experts[flat];
        if (meta.gpu_slot != none) {
            self.evictGpuSlotMetadataOnly(meta.gpu_slot);
            self.stats.host_cascade_gpu_evictions += 1;
        }
        const hs = &self.host_slots[victim];
        self.layers[hs.layer].host_resident_count -= 1;
        meta.host_slot = none;
        meta.in_flight_ssd = false;
        hs.* = .{};
        self.stats.host_evictions += 1;
        return victim;
    }

    /// Reserves and pins a Host slot (or unified GPU+Host slot) for an SSD read of `id`.
    pub fn beginSsdLoad(self: *InclusiveCache, id: ExpertId) CacheError!TransferTicket {
        const flat = try self.flatOf(id);
        const meta = &self.experts[flat];
        if (meta.in_flight_ssd or meta.in_flight_h2d) return error.TransferInFlight;
        if (meta.host_slot != none) return error.AlreadyResident;

        const slot_idx = try self.acquireHostSlot();
        const t = try self.nextTick();
        self.host_slots[slot_idx] = .{
            .expert_flat = flat,
            .layer = id.layer,
            .last_access_tick = t,
            .dma_pin_count = 1,
            .pending_ssd = true,
        };
        self.layers[id.layer].host_resident_count += 1;
        meta.host_slot = slot_idx;
        meta.in_flight_ssd = true;

        if (self.config.unified_memory) {
            self.gpu_slots[slot_idx] = .{
                .expert_flat = flat,
                .layer = id.layer,
                .last_access_tick = t,
                .pinned_count = 1,
                .pending_load = true,
            };
            self.layers[id.layer].gpu_resident_count += 1;
            meta.gpu_slot = slot_idx;
            return .{ .id = id, .host_slot = slot_idx, .gpu_slot = slot_idx, .kind = .ssd_to_unified };
        }
        return .{ .id = id, .host_slot = slot_idx, .gpu_slot = none, .kind = .ssd_to_host };
    }

    fn validateSsdTicket(self: *const InclusiveCache, ticket: TransferTicket) CacheError!u32 {
        const expected_kind: TransferKind = if (self.config.unified_memory) .ssd_to_unified else .ssd_to_host;
        if (ticket.kind != expected_kind) return error.InvalidTicket;
        const flat = try self.flatOf(ticket.id);
        const meta = self.experts[flat];
        if (!meta.in_flight_ssd or meta.host_slot != ticket.host_slot) return error.InvalidTicket;
        if (ticket.host_slot >= self.host_slots.len) return error.InvalidTicket;
        const hs = self.host_slots[ticket.host_slot];
        if (!hs.pending_ssd or hs.dma_pin_count == 0 or hs.expert_flat != flat) return error.InvalidTicket;
        if (self.config.unified_memory) {
            if (meta.gpu_slot != ticket.gpu_slot or ticket.gpu_slot != ticket.host_slot) return error.InvalidTicket;
            if (ticket.gpu_slot >= self.gpu_slots.len) return error.InvalidTicket;
            const gs = self.gpu_slots[ticket.gpu_slot];
            if (!gs.pending_load or gs.pinned_count == 0 or gs.expert_flat != flat) return error.InvalidTicket;
        } else {
            if (ticket.gpu_slot != none) return error.InvalidTicket;
        }
        return flat;
    }

    /// Marks an in-flight SSD load complete and releases its staging pin.
    pub fn completeSsdLoad(self: *InclusiveCache, ticket: TransferTicket) CacheError!void {
        const flat = try self.validateSsdTicket(ticket);
        const t = try self.nextTick();
        const meta = &self.experts[flat];
        const hs = &self.host_slots[ticket.host_slot];
        hs.pending_ssd = false;
        hs.dma_pin_count -= 1;
        hs.last_access_tick = t;
        meta.in_flight_ssd = false;

        if (self.config.unified_memory) {
            const gs = &self.gpu_slots[ticket.gpu_slot];
            gs.pending_load = false;
            gs.pinned_count -= 1;
            gs.last_access_tick = t;
        }
    }

    /// Rolls back a failed SSD load, clearing the reserved slot and releasing pins cleanly.
    pub fn abortSsdLoad(self: *InclusiveCache, ticket: TransferTicket) CacheError!void {
        const flat = try self.validateSsdTicket(ticket);
        const meta = &self.experts[flat];
        const hs = &self.host_slots[ticket.host_slot];
        self.layers[hs.layer].host_resident_count -= 1;
        hs.* = .{};
        meta.host_slot = none;
        meta.in_flight_ssd = false;

        if (self.config.unified_memory) {
            const gs = &self.gpu_slots[ticket.gpu_slot];
            self.layers[gs.layer].gpu_resident_count -= 1;
            gs.* = .{};
            meta.gpu_slot = none;
        }
        self.stats.rollbacks += 1;
    }

    /// Pins the source Host slot for DMA and allocates a zero-copy GPU destination slot for H2D transfer.
    pub fn beginH2d(self: *InclusiveCache, id: ExpertId) CacheError!TransferTicket {
        if (self.config.unified_memory) return error.AlreadyResident;
        const flat = try self.flatOf(id);
        const meta = &self.experts[flat];
        if (meta.in_flight_ssd or meta.in_flight_h2d) return error.TransferInFlight;
        if (meta.host_slot == none) return error.NotHostResident;
        if (meta.gpu_slot != none) return error.AlreadyResident;

        const host_slot = meta.host_slot;
        const hs = &self.host_slots[host_slot];
        hs.dma_pin_count = std.math.add(u16, hs.dma_pin_count, 1) catch return error.PinOverflow;
        errdefer hs.dma_pin_count -= 1;

        const gpu_slot = try self.acquireGpuSlot();
        const t = try self.nextTick();
        hs.last_access_tick = t;
        self.gpu_slots[gpu_slot] = .{
            .expert_flat = flat,
            .layer = id.layer,
            .last_access_tick = t,
            .pinned_count = 1,
            .pending_load = true,
        };
        self.layers[id.layer].gpu_resident_count += 1;
        meta.gpu_slot = gpu_slot;
        meta.in_flight_h2d = true;
        return .{ .id = id, .host_slot = host_slot, .gpu_slot = gpu_slot, .kind = .host_to_gpu };
    }

    /// Marks an in-flight H2D transfer complete and releases both GPU load pin and Host DMA pin.
    pub fn completeH2d(self: *InclusiveCache, ticket: TransferTicket) CacheError!void {
        if (ticket.kind != .host_to_gpu) return error.InvalidTicket;
        const flat = try self.flatOf(ticket.id);
        const meta = &self.experts[flat];
        if (!meta.in_flight_h2d or meta.gpu_slot != ticket.gpu_slot or meta.host_slot != ticket.host_slot) {
            return error.InvalidTicket;
        }
        const gs = &self.gpu_slots[ticket.gpu_slot];
        const hs = &self.host_slots[ticket.host_slot];
        if (!gs.pending_load or gs.pinned_count == 0 or hs.dma_pin_count == 0) return error.InvalidTicket;

        const t = try self.nextTick();
        gs.pending_load = false;
        gs.pinned_count -= 1;
        gs.last_access_tick = t;
        hs.dma_pin_count -= 1;
        hs.last_access_tick = t;
        meta.in_flight_h2d = false;
    }

    /// Rolls back a failed H2D transfer, dropping the GPU slot metadata while preserving the Host copy.
    pub fn abortH2d(self: *InclusiveCache, ticket: TransferTicket) CacheError!void {
        if (ticket.kind != .host_to_gpu) return error.InvalidTicket;
        const flat = try self.flatOf(ticket.id);
        const meta = &self.experts[flat];
        if (!meta.in_flight_h2d or meta.gpu_slot != ticket.gpu_slot or meta.host_slot != ticket.host_slot) {
            return error.InvalidTicket;
        }
        if (ticket.gpu_slot >= self.gpu_slots.len or ticket.host_slot >= self.host_slots.len) {
            return error.InvalidTicket;
        }
        const gs = &self.gpu_slots[ticket.gpu_slot];
        const hs = &self.host_slots[ticket.host_slot];
        if (!gs.pending_load or gs.pinned_count == 0 or hs.dma_pin_count == 0) return error.InvalidTicket;
        self.layers[gs.layer].gpu_resident_count -= 1;
        gs.* = .{};
        meta.gpu_slot = none;
        meta.in_flight_h2d = false;
        hs.dma_pin_count -= 1;
        self.stats.rollbacks += 1;
    }

    /// Plans an Eq. 2 demand-driven decode step overlapping Host-only hits (`h2`) with SSD misses (`m`).
    pub fn planDecodeStep(
        self: *InclusiveCache,
        layer: u16,
        routed_experts: []const u16,
        out_h1: []ExpertId,
        out_h2: []ExpertId,
        out_m: []ExpertId,
    ) CacheError!DecodePlan {
        return planner.planDecodeStep(self, layer, routed_experts, out_h1, out_h2, out_m);
    }

    /// Executes a `DecodePlan` atomically: pins hits, overlaps `h2` H2D with `m` SSD reads, rolls back on error.
    pub fn executeDecodePlan(self: *InclusiveCache, plan: DecodePlan) CacheError!void {
        return planner.executeDecodePlan(self, plan);
    }

    /// Audits every inclusivity, refcount, layer count, and zero-D2H invariant across all tables.
    pub fn verifyInvariants(self: *const InclusiveCache) CacheError!void {
        return planner.verifyInvariants(self);
    }
};
