//! Three-tier adaptive MoE expert residency (VRAM Hot, Pinned RAM Warm, NVMe SSD Cold).

const std = @import("std");
const direct_file = @import("direct_file.zig");

const Allocator = std.mem.Allocator;

/// Sentinel for an unassigned slot or unmapped expert tier slot.
pub const none: u32 = std.math.maxInt(u32);

/// Platform-native alignment for direct slab reads (16 KiB F_NOCACHE on macOS, 4 KiB O_DIRECT elsewhere).
pub const direct_alignment: usize = direct_file.alignment;

/// Placement tier of an expert slab.
pub const Tier = enum(u8) {
    vram_hot,
    ram_warm,
    ssd_cold,
};

pub const PlatformHint = direct_file.PlatformHint;
pub const alignForwardChecked = direct_file.alignForwardChecked;
pub const DirectIoDescriptor = direct_file.DirectIoDescriptor;

/// File-backed cold storage source for NVMe SSD expert slabs.
pub const FileColdSource = struct {
    io: std.Io,
    file: std.Io.File,
    base_offset: u64 = 0,
    alignment: usize = direct_alignment,
};

/// DirectFile-backed cold storage source applying O_DIRECT or F_NOCACHE on reads.
pub const DirectColdSource = struct {
    io: std.Io,
    file: *direct_file.DirectFile,
    base_offset: u64 = 0,
    alignment: usize = direct_alignment,
};

/// Backing store for NVMe SSD cold expert slabs.
pub const ColdSource = union(enum) {
    memory: []const u8,
    file: FileColdSource,
    direct_file: DirectColdSource,
};

/// Pluggable DMA slab transfer interface binding VRAM Hot and Pinned RAM Warm moves.
pub const SlabTransport = struct {
    ctx: ?*anyopaque = null,
    copyRamToVramFn: *const fn (?*anyopaque, []u8, []const u8) void = hostCopy,
    swapVramRamFn: *const fn (?*anyopaque, []u8, []u8) void = hostSwap,

    pub fn hostDefault() SlabTransport {
        return .{};
    }

    fn hostCopy(_: ?*anyopaque, dst: []u8, src: []const u8) void {
        @memcpy(dst, src);
    }

    fn hostSwap(_: ?*anyopaque, vram_dst: []u8, ram_src: []u8) void {
        for (vram_dst, ram_src) |*v, *r| {
            const tmp = v.*;
            v.* = r.*;
            r.* = tmp;
        }
    }
};

/// Hit-rate breakdown across the three residency tiers.
pub const HitRates = struct {
    vram: f64,
    ram: f64,
    ssd: f64,
};

/// Cumulative residency hit, promotion, eviction, and byte-movement telemetry.
pub const Telemetry = struct {
    vram_hits: u64 = 0,
    ram_hits: u64 = 0,
    ssd_hits: u64 = 0,
    promotions: u64 = 0,
    evictions: u64 = 0,
    bytes_moved: u64 = 0,
    transport_ops: u64 = 0,

    pub fn totalAccesses(self: Telemetry) u64 {
        return self.vram_hits + self.ram_hits + self.ssd_hits;
    }

    pub fn hitRates(self: Telemetry) HitRates {
        const total = self.totalAccesses();
        if (total == 0) return .{ .vram = 0.0, .ram = 0.0, .ssd = 0.0 };
        const denom: f64 = @floatFromInt(total);
        return .{
            .vram = @as(f64, @floatFromInt(self.vram_hits)) / denom,
            .ram = @as(f64, @floatFromInt(self.ram_hits)) / denom,
            .ssd = @as(f64, @floatFromInt(self.ssd_hits)) / denom,
        };
    }

    pub fn promotionsPerSec(self: Telemetry, elapsed_ns: u64) f64 {
        if (elapsed_ns == 0) return 0.0;
        const secs = @as(f64, @floatFromInt(elapsed_ns)) / 1e9;
        return @as(f64, @floatFromInt(self.promotions)) / secs;
    }
};

/// Snapshot of live expert placement counts, integer percentages, and byte footprints.
pub const Census = struct {
    vram_hot_experts: u32,
    ram_warm_experts: u32,
    ssd_cold_experts: u32,
    total_experts: u32,
    vram_hot_pct: u8,
    ram_warm_pct: u8,
    ssd_cold_pct: u8,
    vram_bytes: u64,
    ram_bytes: u64,
    ssd_bytes: u64,
    pinned_vram: u32,
    pinned_ram: u32,
};

/// Configuration for the three-tier expert residency manager.
pub const Config = struct {
    total_experts: u32,
    vram_slots: u32,
    ram_slots: u32,
    slab_bytes: usize,
    promote_threshold: u32 = 2,
    decay_interval: u64 = 64,
    transport: SlabTransport = SlabTransport.hostDefault(),
};

/// Result returned when acquiring a bit-exact expert slab for compute.
pub const AcquiredSlab = struct {
    expert_id: u32,
    source_tier: Tier,
    resident_tier: Tier,
    slot: u32,
    promoted: bool,
    data: []const u8,
};

const SlotMeta = struct {
    expert_id: u32 = none,
    pin_count: u32 = 0,
};

const ExpertMeta = struct {
    tier: Tier = .ssd_cold,
    slot: u32 = none,
    freq: u32 = 0,
    last_tick: u64 = 0,
};

/// Computes exact integer percentages summing to 100 using largest-remainder rounding.
pub fn splitPercentages(a: u64, b: u64, c: u64) [3]u8 {
    const total = a + b + c;
    if (total == 0) return .{ 0, 0, 0 };
    const vals = [3]u64{ a, b, c };
    var pcts = [3]u8{ 0, 0, 0 };
    var rems = [3]u64{ 0, 0, 0 };
    var sum: u16 = 0;
    for (0..3) |i| {
        const scaled = vals[i] * 100;
        pcts[i] = @intCast(scaled / total);
        rems[i] = scaled % total;
        sum += pcts[i];
    }
    while (sum < 100) : (sum += 1) {
        var best: usize = 0;
        for (1..3) |i| {
            if (rems[i] > rems[best]) best = i;
        }
        pcts[best] += 1;
        rems[best] = 0;
    }
    return pcts;
}

/// Adaptive three-tier MoE expert slab manager with LFU/LRU promotion, eviction, and direct IO.
pub const TierCache = struct {
    gpa: Allocator,
    cfg: Config,
    cold: ColdSource,
    experts: []ExpertMeta,
    vram_meta: []SlotMeta,
    ram_meta: []SlotMeta,
    vram_buf: []align(16) u8,
    ram_buf: []align(16) u8,
    io_scratch: []align(direct_alignment) u8,
    tick: u64 = 0,
    telemetry: Telemetry = .{},

    pub fn init(gpa: Allocator, cfg: Config, cold: ColdSource) !TierCache {
        if (cfg.total_experts == 0 or cfg.slab_bytes == 0) return error.InvalidTierConfig;
        if (cfg.vram_slots == 0 and cfg.ram_slots == 0) return error.InvalidTierConfig;
        if (cfg.promote_threshold == 0 or cfg.decay_interval == 0) return error.InvalidTierConfig;
        const total_bytes = std.math.mul(usize, cfg.total_experts, cfg.slab_bytes) catch return error.Overflow;
        if (cold == .memory and cold.memory.len < total_bytes) return error.ColdSourceTooSmall;

        const vram_bytes = std.math.mul(usize, cfg.vram_slots, cfg.slab_bytes) catch return error.Overflow;
        const ram_bytes = std.math.mul(usize, cfg.ram_slots, cfg.slab_bytes) catch return error.Overflow;
        const raw_scratch = std.math.add(usize, cfg.slab_bytes, direct_alignment) catch return error.Overflow;
        const scratch_len = try alignForwardChecked(usize, raw_scratch, direct_alignment);

        const experts = try gpa.alloc(ExpertMeta, cfg.total_experts);
        errdefer gpa.free(experts);
        const vram_meta = try gpa.alloc(SlotMeta, cfg.vram_slots);
        errdefer gpa.free(vram_meta);
        const ram_meta = try gpa.alloc(SlotMeta, cfg.ram_slots);
        errdefer gpa.free(ram_meta);
        const vram_buf = try gpa.alignedAlloc(u8, .fromByteUnits(16), vram_bytes);
        errdefer gpa.free(vram_buf);
        const ram_buf = try gpa.alignedAlloc(u8, .fromByteUnits(16), ram_bytes);
        errdefer gpa.free(ram_buf);
        const io_scratch = try gpa.alignedAlloc(u8, .fromByteUnits(direct_alignment), scratch_len);

        @memset(experts, .{});
        @memset(vram_meta, .{});
        @memset(ram_meta, .{});
        @memset(vram_buf, 0);
        @memset(ram_buf, 0);
        @memset(io_scratch, 0);

        return .{
            .gpa = gpa,
            .cfg = cfg,
            .cold = cold,
            .experts = experts,
            .vram_meta = vram_meta,
            .ram_meta = ram_meta,
            .vram_buf = vram_buf,
            .ram_buf = ram_buf,
            .io_scratch = io_scratch,
        };
    }

    pub fn deinit(self: *TierCache) void {
        self.gpa.free(self.io_scratch);
        self.gpa.free(self.ram_buf);
        self.gpa.free(self.vram_buf);
        self.gpa.free(self.ram_meta);
        self.gpa.free(self.vram_meta);
        self.gpa.free(self.experts);
        self.* = undefined;
    }

    /// Pre-populates hot VRAM slots and warm RAM slots sequentially from cold backing.
    pub fn seedInitial(self: *TierCache) !void {
        var next_expert: u32 = 0;
        for (0..self.cfg.vram_slots) |slot_idx| {
            if (next_expert >= self.cfg.total_experts) break;
            try self.loadFromCold(next_expert, self.vramSlice(@intCast(slot_idx)));
            self.vram_meta[slot_idx] = .{ .expert_id = next_expert, .pin_count = 0 };
            self.experts[next_expert] = .{ .tier = .vram_hot, .slot = @intCast(slot_idx), .freq = 1, .last_tick = 1 };
            next_expert += 1;
        }
        for (0..self.cfg.ram_slots) |slot_idx| {
            if (next_expert >= self.cfg.total_experts) break;
            try self.loadFromCold(next_expert, self.ramSlice(@intCast(slot_idx)));
            self.ram_meta[slot_idx] = .{ .expert_id = next_expert, .pin_count = 0 };
            self.experts[next_expert] = .{ .tier = .ram_warm, .slot = @intCast(slot_idx), .freq = 1, .last_tick = 1 };
            next_expert += 1;
        }
    }

    /// Acquires and pins an expert slab, promoting or fetching across tiers bit-exactly.
    pub fn acquire(self: *TierCache, expert_id: u32) !AcquiredSlab {
        if (expert_id >= self.cfg.total_experts) return error.InvalidExpertId;
        self.tick += 1;
        if (self.tick % self.cfg.decay_interval == 0) self.decayFrequencies();

        const entry = &self.experts[expert_id];
        entry.freq = std.math.add(u32, entry.freq, 1) catch std.math.maxInt(u32);
        entry.last_tick = self.tick;

        switch (entry.tier) {
            .vram_hot => {
                self.telemetry.vram_hits += 1;
                const slot = entry.slot;
                self.vram_meta[slot].pin_count += 1;
                return .{
                    .expert_id = expert_id,
                    .source_tier = .vram_hot,
                    .resident_tier = .vram_hot,
                    .slot = slot,
                    .promoted = false,
                    .data = self.vramSlice(slot),
                };
            },
            .ram_warm => {
                self.telemetry.ram_hits += 1;
                const ram_slot = entry.slot;
                if (entry.freq >= self.cfg.promote_threshold and self.cfg.vram_slots > 0 and self.ram_meta[ram_slot].pin_count == 0) {
                    if (self.selectVictim(self.vram_meta)) |vram_slot| {
                        self.promoteRamToVram(expert_id, ram_slot, vram_slot);
                        self.vram_meta[vram_slot].pin_count += 1;
                        return .{
                            .expert_id = expert_id,
                            .source_tier = .ram_warm,
                            .resident_tier = .vram_hot,
                            .slot = vram_slot,
                            .promoted = true,
                            .data = self.vramSlice(vram_slot),
                        };
                    }
                }
                self.ram_meta[ram_slot].pin_count += 1;
                return .{
                    .expert_id = expert_id,
                    .source_tier = .ram_warm,
                    .resident_tier = .ram_warm,
                    .slot = ram_slot,
                    .promoted = false,
                    .data = self.ramSlice(ram_slot),
                };
            },
            .ssd_cold => {
                self.telemetry.ssd_hits += 1;
                if (self.cfg.ram_slots > 0) {
                    const ram_slot = self.selectVictim(self.ram_meta) orelse return error.NoEvictableSlot;
                    try self.loadFromCold(expert_id, self.ramSlice(ram_slot));
                    self.evictRamVictim(ram_slot);
                    self.ram_meta[ram_slot] = .{ .expert_id = expert_id, .pin_count = 0 };
                    entry.tier = .ram_warm;
                    entry.slot = ram_slot;
                    self.telemetry.bytes_moved += self.cfg.slab_bytes;
                    if (entry.freq >= self.cfg.promote_threshold and self.cfg.vram_slots > 0) {
                        if (self.selectVictim(self.vram_meta)) |vram_slot| {
                            self.promoteRamToVram(expert_id, ram_slot, vram_slot);
                            self.vram_meta[vram_slot].pin_count += 1;
                            return .{
                                .expert_id = expert_id,
                                .source_tier = .ssd_cold,
                                .resident_tier = .vram_hot,
                                .slot = vram_slot,
                                .promoted = true,
                                .data = self.vramSlice(vram_slot),
                            };
                        }
                    }
                    self.ram_meta[ram_slot].pin_count += 1;
                    return .{
                        .expert_id = expert_id,
                        .source_tier = .ssd_cold,
                        .resident_tier = .ram_warm,
                        .slot = ram_slot,
                        .promoted = false,
                        .data = self.ramSlice(ram_slot),
                    };
                }
                const vram_slot = self.selectVictim(self.vram_meta) orelse return error.NoEvictableSlot;
                try self.loadFromCold(expert_id, self.vramSlice(vram_slot));
                self.evictVramToCold(vram_slot);
                self.vram_meta[vram_slot] = .{ .expert_id = expert_id, .pin_count = 1 };
                entry.tier = .vram_hot;
                entry.slot = vram_slot;
                self.telemetry.promotions += 1;
                self.telemetry.bytes_moved += self.cfg.slab_bytes;
                return .{
                    .expert_id = expert_id,
                    .source_tier = .ssd_cold,
                    .resident_tier = .vram_hot,
                    .slot = vram_slot,
                    .promoted = true,
                    .data = self.vramSlice(vram_slot),
                };
            },
        }
    }

    /// Executes a non-pinning prefetch move to bring `expert_id` up to `target_tier`.
    pub fn prefetchSlab(self: *TierCache, expert_id: u32, target_tier: Tier) !bool {
        if (expert_id >= self.cfg.total_experts) return error.InvalidExpertId;
        const entry = &self.experts[expert_id];
        if (entry.tier == .vram_hot or entry.tier == target_tier) return false;
        if (target_tier == .ram_warm) {
            if (entry.tier != .ssd_cold or self.cfg.ram_slots == 0) return false;
            const ram_slot = self.selectVictim(self.ram_meta) orelse return false;
            try self.loadFromCold(expert_id, self.ramSlice(ram_slot));
            self.evictRamVictim(ram_slot);
            self.ram_meta[ram_slot] = .{ .expert_id = expert_id, .pin_count = 0 };
            entry.tier = .ram_warm;
            entry.slot = ram_slot;
            self.telemetry.bytes_moved += self.cfg.slab_bytes;
            return true;
        }
        if (target_tier == .vram_hot) {
            if (self.cfg.vram_slots == 0) return false;
            const vram_slot = self.selectVictim(self.vram_meta) orelse return false;
            if (entry.tier == .ram_warm) {
                if (self.ram_meta[entry.slot].pin_count > 0) return false;
                self.promoteRamToVram(expert_id, entry.slot, vram_slot);
                return true;
            }
            try self.loadFromCold(expert_id, self.vramSlice(vram_slot));
            self.evictVramToCold(vram_slot);
            self.vram_meta[vram_slot] = .{ .expert_id = expert_id, .pin_count = 0 };
            entry.tier = .vram_hot;
            entry.slot = vram_slot;
            self.telemetry.promotions += 1;
            self.telemetry.bytes_moved += self.cfg.slab_bytes;
            return true;
        }
        return false;
    }

    /// Releases one pin held on an expert slab.
    pub fn release(self: *TierCache, expert_id: u32) !void {
        if (expert_id >= self.cfg.total_experts) return error.InvalidExpertId;
        const entry = self.experts[expert_id];
        const meta = switch (entry.tier) {
            .vram_hot => &self.vram_meta[entry.slot],
            .ram_warm => &self.ram_meta[entry.slot],
            .ssd_cold => return error.ExpertNotPinned,
        };
        if (meta.pin_count == 0) return error.ExpertNotPinned;
        meta.pin_count -= 1;
    }

    /// Returns current tier residency counts, percentages, byte budgets, and active pins.
    pub fn census(self: *const TierCache) Census {
        var vram_n: u32 = 0;
        var ram_n: u32 = 0;
        var ssd_n: u32 = 0;
        for (self.experts) |e| {
            switch (e.tier) {
                .vram_hot => vram_n += 1,
                .ram_warm => ram_n += 1,
                .ssd_cold => ssd_n += 1,
            }
        }
        var pin_vram: u32 = 0;
        for (self.vram_meta) |s| if (s.pin_count > 0) {
            pin_vram += 1;
        };
        var pin_ram: u32 = 0;
        for (self.ram_meta) |s| if (s.pin_count > 0) {
            pin_ram += 1;
        };
        const pcts = splitPercentages(vram_n, ram_n, ssd_n);
        const slab_u64: u64 = @intCast(self.cfg.slab_bytes);
        return .{
            .vram_hot_experts = vram_n,
            .ram_warm_experts = ram_n,
            .ssd_cold_experts = ssd_n,
            .total_experts = self.cfg.total_experts,
            .vram_hot_pct = pcts[0],
            .ram_warm_pct = pcts[1],
            .ssd_cold_pct = pcts[2],
            .vram_bytes = @as(u64, vram_n) * slab_u64,
            .ram_bytes = @as(u64, ram_n) * slab_u64,
            .ssd_bytes = @as(u64, ssd_n) * slab_u64,
            .pinned_vram = pin_vram,
            .pinned_ram = pin_ram,
        };
    }

    pub fn expertTier(self: *const TierCache, expert_id: u32) !Tier {
        if (expert_id >= self.cfg.total_experts) return error.InvalidExpertId;
        return self.experts[expert_id].tier;
    }

    fn vramSlice(self: *TierCache, slot: u32) []u8 {
        const start = @as(usize, slot) * self.cfg.slab_bytes;
        return self.vram_buf[start .. start + self.cfg.slab_bytes];
    }

    fn ramSlice(self: *TierCache, slot: u32) []u8 {
        const start = @as(usize, slot) * self.cfg.slab_bytes;
        return self.ram_buf[start .. start + self.cfg.slab_bytes];
    }

    fn loadFromCold(self: *TierCache, expert_id: u32, dst: []u8) !void {
        const offset = std.math.mul(u64, @as(u64, expert_id), @as(u64, @intCast(self.cfg.slab_bytes))) catch {
            return error.Overflow;
        };
        switch (self.cold) {
            .memory => |mem| {
                const start = std.math.cast(usize, offset) orelse return error.Overflow;
                @memcpy(dst, mem[start .. start + self.cfg.slab_bytes]);
            },
            .file => |src| {
                const file_off = std.math.add(u64, src.base_offset, offset) catch return error.Overflow;
                const desc = try DirectIoDescriptor.plan(file_off, self.cfg.slab_bytes, src.alignment);
                _ = try desc.readInto(src.io, src.file, self.io_scratch, dst);
            },
            .direct_file => |src| {
                const file_off = std.math.add(u64, src.base_offset, offset) catch return error.Overflow;
                const desc = try DirectIoDescriptor.plan(file_off, self.cfg.slab_bytes, src.alignment);
                _ = try desc.readDirectInto(src.io, src.file, self.io_scratch, dst);
            },
        }
    }

    fn decayFrequencies(self: *TierCache) void {
        for (self.experts) |*e| {
            if (e.freq > 1) e.freq /= 2;
        }
    }

    fn selectVictim(self: *const TierCache, slots: []const SlotMeta) ?u32 {
        var best_slot: ?u32 = null;
        var best_freq: u32 = std.math.maxInt(u32);
        var best_tick: u64 = std.math.maxInt(u64);
        for (slots, 0..) |meta, i| {
            if (meta.expert_id == none) return @intCast(i);
            if (meta.pin_count > 0) continue;
            const e = self.experts[meta.expert_id];
            if (e.freq < best_freq or (e.freq == best_freq and e.last_tick < best_tick)) {
                best_freq = e.freq;
                best_tick = e.last_tick;
                best_slot = @intCast(i);
            }
        }
        return best_slot;
    }

    fn evictRamVictim(self: *TierCache, ram_slot: u32) void {
        const old_id = self.ram_meta[ram_slot].expert_id;
        if (old_id == none) return;
        self.experts[old_id].tier = .ssd_cold;
        self.experts[old_id].slot = none;
        self.ram_meta[ram_slot] = .{};
        self.telemetry.evictions += 1;
    }

    fn evictVramToCold(self: *TierCache, vram_slot: u32) void {
        const old_id = self.vram_meta[vram_slot].expert_id;
        if (old_id == none) return;
        self.experts[old_id].tier = .ssd_cold;
        self.experts[old_id].slot = none;
        self.vram_meta[vram_slot] = .{};
        self.telemetry.evictions += 1;
    }

    fn promoteRamToVram(self: *TierCache, expert_id: u32, ram_slot: u32, vram_slot: u32) void {
        const victim_id = self.vram_meta[vram_slot].expert_id;
        const vram_dst = self.vramSlice(vram_slot);
        const ram_src = self.ramSlice(ram_slot);
        if (victim_id == none) {
            self.cfg.transport.copyRamToVramFn(self.cfg.transport.ctx, vram_dst, ram_src);
            self.ram_meta[ram_slot] = .{};
            self.vram_meta[vram_slot] = .{ .expert_id = expert_id, .pin_count = 0 };
            self.experts[expert_id].tier = .vram_hot;
            self.experts[expert_id].slot = vram_slot;
            self.telemetry.promotions += 1;
            self.telemetry.transport_ops += 1;
            self.telemetry.bytes_moved += self.cfg.slab_bytes;
            return;
        }
        self.cfg.transport.swapVramRamFn(self.cfg.transport.ctx, vram_dst, ram_src);
        self.vram_meta[vram_slot] = .{ .expert_id = expert_id, .pin_count = 0 };
        self.ram_meta[ram_slot] = .{ .expert_id = victim_id, .pin_count = 0 };
        self.experts[expert_id].tier = .vram_hot;
        self.experts[expert_id].slot = vram_slot;
        self.experts[victim_id].tier = .ram_warm;
        self.experts[victim_id].slot = ram_slot;
        self.telemetry.promotions += 1;
        self.telemetry.evictions += 1;
        self.telemetry.transport_ops += 1;
        self.telemetry.bytes_moved += self.cfg.slab_bytes * 2;
    }
};

const prefetch = @import("prefetch.zig");

pub const PrefetchStage = prefetch.PrefetchStage;
pub const TransferKind = prefetch.TransferKind;
pub const PrefetchOp = prefetch.PrefetchOp;
pub const PrefetchOptions = prefetch.PrefetchOptions;
pub const PrefetchPlan = prefetch.PrefetchPlan;
pub const PrefetchExecReport = prefetch.PrefetchExecReport;
pub const planPrefetch = prefetch.planPrefetch;
pub const executePrefetch = prefetch.executePrefetch;
