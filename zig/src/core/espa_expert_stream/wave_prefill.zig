//! Demand-driven double-buffered alternating A/B wave prefill scheduler with explicit per-group completion fences.
const std = @import("std");
const aligned_row = @import("aligned_row.zig");
const inclusive_cache = @import("inclusive_cache.zig");

pub const ExpertId = aligned_row.ExpertId;
pub const InclusiveCache = inclusive_cache.InclusiveCache;
pub const Tier = inclusive_cache.Tier;

/// Double-buffer staging bank alternated across overlapped prefill transfer waves.
pub const Bank = enum(u1) {
    a = 0,
    b = 1,

    pub fn other(self: Bank) Bank {
        return if (self == .a) .b else .a;
    }
};

/// Lifecycle state of one staging bank enforced by explicit transfer and compute fences.
pub const BankState = enum(u8) {
    idle,
    loading,
    ready,
    computing,
};

/// Explicit completion fence binding one wave group to its staging bank and monotonic epoch.
pub const FenceToken = struct {
    wave_index: u32,
    epoch: u64,
    bank: Bank,
    expert_count: u16,

    pub fn eql(a: FenceToken, b: FenceToken) bool {
        return a.wave_index == b.wave_index and
            a.epoch == b.epoch and
            a.bank == b.bank and
            a.expert_count == b.expert_count;
    }
};

/// One wave group slice within a demand-driven layer prefill plan.
pub const WaveGroup = struct {
    wave_index: u32,
    bank: Bank,
    is_resident_hit_wave: bool,
    start: u16,
    len: u16,
    host_hit_count: u16,
    ssd_miss_count: u16,
};

/// Demand-driven layer prefill plan containing only experts routed by tokens in the current chunk.
pub const WavePlan = struct {
    layer: u16,
    total_routed_unique: u16,
    ordered_experts: []ExpertId,
    waves: []WaveGroup,
    resident_hits: u16,
    host_hits: u16,
    ssd_misses: u16,
};

/// Configuration for the double-buffered alternating A/B wave prefill scheduler.
pub const WaveConfig = struct {
    num_layers: u16,
    experts_per_layer: u16,
    bank_capacity: u16,
    wave_width: u16,

    pub fn validate(self: WaveConfig) WaveError!void {
        if (self.num_layers == 0) return error.ZeroLayers;
        if (self.experts_per_layer == 0) return error.ZeroExperts;
        if (self.bank_capacity == 0) return error.ZeroBankCapacity;
        if (self.wave_width == 0 or self.wave_width > self.bank_capacity) return error.InvalidWaveWidth;
    }
};

pub const WaveError = error{
    ZeroLayers,
    ZeroExperts,
    ZeroBankCapacity,
    InvalidWaveWidth,
    InvalidLayer,
    InvalidExpertId,
    OutputBufferTooSmall,
    BankBusy,
    BankExceedsCapacity,
    EmptyWave,
    TransferNotComplete,
    ComputeNotActive,
    InvalidFence,
    EpochOverflow,
    ResidentWaveNeedsNoTransfer,
};

/// Lifetime scheduling statistics for overlapped A/B prefill execution.
pub const WaveStats = struct {
    plans_built: u64 = 0,
    waves_loaded: u64 = 0,
    waves_computed: u64 = 0,
    overlapped_loads: u64 = 0,
    aborted_waves: u64 = 0,
    experts_streamed: u64 = 0,
};

const BankSlot = struct {
    state: BankState = .idle,
    fence: ?FenceToken = null,
    layer: u16 = 0,
    count: u16 = 0,
};

/// Double-buffered alternating A/B wave prefill scheduler with strict fence-checked bank ownership.
pub const WavePrefillScheduler = struct {
    allocator: std.mem.Allocator,
    config: WaveConfig,
    banks: [2]BankSlot = .{ .{}, .{} },
    scratch_seen: []bool,
    scratch_gpu: []u16,
    scratch_host: []u16,
    scratch_ssd: []u16,
    epoch: u64 = 0,
    stats: WaveStats = .{},

    pub const Error = WaveError || std.mem.Allocator.Error;

    pub fn init(allocator: std.mem.Allocator, config: WaveConfig) Error!WavePrefillScheduler {
        try config.validate();
        const epl: usize = config.experts_per_layer;

        const scratch_seen = try allocator.alloc(bool, epl);
        errdefer allocator.free(scratch_seen);
        @memset(scratch_seen, false);

        const scratch_gpu = try allocator.alloc(u16, epl);
        errdefer allocator.free(scratch_gpu);

        const scratch_host = try allocator.alloc(u16, epl);
        errdefer allocator.free(scratch_host);

        const scratch_ssd = try allocator.alloc(u16, epl);
        errdefer allocator.free(scratch_ssd);

        return .{
            .allocator = allocator,
            .config = config,
            .scratch_seen = scratch_seen,
            .scratch_gpu = scratch_gpu,
            .scratch_host = scratch_host,
            .scratch_ssd = scratch_ssd,
        };
    }

    pub fn deinit(self: *WavePrefillScheduler) void {
        self.allocator.free(self.scratch_ssd);
        self.allocator.free(self.scratch_host);
        self.allocator.free(self.scratch_gpu);
        self.allocator.free(self.scratch_seen);
        self.* = undefined;
    }

    /// Returns the current lifecycle state of staging bank `bank`.
    pub fn bankState(self: *const WavePrefillScheduler, bank: Bank) BankState {
        return self.banks[@backingInt(bank)].state;
    }

    /// Returns the active fence token on `bank`, or `null` when the bank is idle.
    pub fn activeFence(self: *const WavePrefillScheduler, bank: Bank) ?FenceToken {
        return self.banks[@backingInt(bank)].fence;
    }

    /// Returns true iff both A and B staging banks are idle.
    pub fn isIdle(self: *const WavePrefillScheduler) bool {
        return self.banks[0].state == .idle and self.banks[1].state == .idle;
    }

    fn nextEpoch(self: *WavePrefillScheduler) WaveError!u64 {
        self.epoch = std.math.add(u64, self.epoch, 1) catch return error.EpochOverflow;
        return self.epoch;
    }

    /// Builds a deterministic demand-driven wave plan strictly for the chunk's routed experts at `layer`.
    pub fn buildPlan(
        self: *WavePrefillScheduler,
        cache: *const InclusiveCache,
        layer: u16,
        chunk_routed_experts: []const u16,
        out_experts: []ExpertId,
        out_waves: []WaveGroup,
    ) WaveError!WavePlan {
        if (layer >= self.config.num_layers or layer >= cache.config.num_layers) return error.InvalidLayer;
        @memset(self.scratch_seen, false);

        var n_gpu: usize = 0;
        var n_host: usize = 0;
        var n_ssd: usize = 0;

        for (chunk_routed_experts) |exp| {
            if (exp >= self.config.experts_per_layer or exp >= cache.config.experts_per_layer) {
                return error.InvalidExpertId;
            }
            if (self.scratch_seen[exp]) continue;
            self.scratch_seen[exp] = true;
            const tier = cache.residency(.{ .layer = layer, .expert = exp }) catch return error.InvalidExpertId;
            switch (tier) {
                .gpu => {
                    self.scratch_gpu[n_gpu] = exp;
                    n_gpu += 1;
                },
                .host => {
                    self.scratch_host[n_host] = exp;
                    n_host += 1;
                },
                .ssd => {
                    self.scratch_ssd[n_ssd] = exp;
                    n_ssd += 1;
                },
            }
        }

        std.mem.sort(u16, self.scratch_gpu[0..n_gpu], {}, std.sort.asc(u16));
        std.mem.sort(u16, self.scratch_host[0..n_host], {}, std.sort.asc(u16));
        std.mem.sort(u16, self.scratch_ssd[0..n_ssd], {}, std.sort.asc(u16));

        const total_unique = n_gpu + n_host + n_ssd;
        if (total_unique > out_experts.len) return error.OutputBufferTooSmall;

        var cursor: usize = 0;
        for (self.scratch_gpu[0..n_gpu]) |exp| {
            out_experts[cursor] = .{ .layer = layer, .expert = exp };
            cursor += 1;
        }
        for (self.scratch_host[0..n_host]) |exp| {
            out_experts[cursor] = .{ .layer = layer, .expert = exp };
            cursor += 1;
        }
        for (self.scratch_ssd[0..n_ssd]) |exp| {
            out_experts[cursor] = .{ .layer = layer, .expert = exp };
            cursor += 1;
        }

        var wave_count: usize = 0;
        if (n_gpu > 0) {
            if (wave_count >= out_waves.len) return error.OutputBufferTooSmall;
            out_waves[wave_count] = .{
                .wave_index = @intCast(wave_count),
                .bank = .a,
                .is_resident_hit_wave = true,
                .start = 0,
                .len = @intCast(n_gpu),
                .host_hit_count = 0,
                .ssd_miss_count = 0,
            };
            wave_count += 1;
        }

        const transfer_start = n_gpu;
        const transfer_total = n_host + n_ssd;
        const host_end = n_gpu + n_host;
        var pos: usize = 0;
        var transfer_wave_ordinal: usize = 0;
        while (pos < transfer_total) {
            if (wave_count >= out_waves.len) return error.OutputBufferTooSmall;
            const take = @min(@as(usize, self.config.wave_width), transfer_total - pos);
            const abs_start = transfer_start + pos;
            const abs_end = abs_start + take;
            const h_lo = @min(abs_start, host_end);
            const h_hi = @min(abs_end, host_end);
            const h_in_wave = h_hi - h_lo;
            const s_in_wave = take - h_in_wave;
            const bank: Bank = if ((transfer_wave_ordinal & 1) == 0) .a else .b;
            out_waves[wave_count] = .{
                .wave_index = @intCast(wave_count),
                .bank = bank,
                .is_resident_hit_wave = false,
                .start = @intCast(abs_start),
                .len = @intCast(take),
                .host_hit_count = @intCast(h_in_wave),
                .ssd_miss_count = @intCast(s_in_wave),
            };
            wave_count += 1;
            transfer_wave_ordinal += 1;
            pos += take;
        }

        self.stats.plans_built += 1;
        return .{
            .layer = layer,
            .total_routed_unique = @intCast(total_unique),
            .ordered_experts = out_experts[0..total_unique],
            .waves = out_waves[0..wave_count],
            .resident_hits = @intCast(n_gpu),
            .host_hits = @intCast(n_host),
            .ssd_misses = @intCast(n_ssd),
        };
    }

    /// Begins streaming a non-resident `WaveGroup` into its designated A/B bank, refusing bank hazards.
    pub fn beginLoadWave(self: *WavePrefillScheduler, layer: u16, group: WaveGroup) WaveError!FenceToken {
        if (layer >= self.config.num_layers) return error.InvalidLayer;
        if (group.is_resident_hit_wave) return error.ResidentWaveNeedsNoTransfer;
        if (group.len == 0) return error.EmptyWave;
        if (group.len > self.config.bank_capacity) return error.BankExceedsCapacity;

        const slot = &self.banks[@backingInt(group.bank)];
        if (slot.state != .idle) return error.BankBusy;

        const other_slot = self.banks[@backingInt(group.bank.other())];
        if (other_slot.state == .computing or other_slot.state == .ready) {
            self.stats.overlapped_loads += 1;
        }

        const epoch = try self.nextEpoch();
        const fence: FenceToken = .{
            .wave_index = group.wave_index,
            .epoch = epoch,
            .bank = group.bank,
            .expert_count = group.len,
        };
        slot.* = .{
            .state = .loading,
            .fence = fence,
            .layer = layer,
            .count = group.len,
        };
        return fence;
    }

    /// Signals completion of the transfer fence for `fence`, transitioning its bank from `loading` to `ready`.
    pub fn signalTransferDone(self: *WavePrefillScheduler, fence: FenceToken) WaveError!void {
        const slot = &self.banks[@backingInt(fence.bank)];
        const active = slot.fence orelse return error.InvalidFence;
        if (slot.state != .loading or !FenceToken.eql(active, fence)) return error.InvalidFence;
        slot.state = .ready;
        self.stats.waves_loaded += 1;
        self.stats.experts_streamed += fence.expert_count;
    }

    /// Starts GPU compute on a bank whose transfer fence has already completed (`ready` -> `computing`).
    pub fn beginComputeWave(self: *WavePrefillScheduler, fence: FenceToken) WaveError!void {
        const slot = &self.banks[@backingInt(fence.bank)];
        const active = slot.fence orelse return error.InvalidFence;
        if (!FenceToken.eql(active, fence)) return error.InvalidFence;
        if (slot.state != .ready) return error.TransferNotComplete;
        slot.state = .computing;
    }

    /// Signals completion of GPU compute for `fence`, releasing its A/B staging bank back to `idle`.
    pub fn signalComputeDone(self: *WavePrefillScheduler, fence: FenceToken) WaveError!void {
        const slot = &self.banks[@backingInt(fence.bank)];
        const active = slot.fence orelse return error.InvalidFence;
        if (!FenceToken.eql(active, fence)) return error.InvalidFence;
        if (slot.state != .computing) return error.ComputeNotActive;
        slot.* = .{};
        self.stats.waves_computed += 1;
    }

    /// Aborts a `loading` or `ready` bank on I/O failure or rollback, leaving the alternate bank undisturbed.
    pub fn abortWave(self: *WavePrefillScheduler, fence: FenceToken) WaveError!void {
        const slot = &self.banks[@backingInt(fence.bank)];
        const active = slot.fence orelse return error.InvalidFence;
        if (!FenceToken.eql(active, fence)) return error.InvalidFence;
        if (slot.state != .loading and slot.state != .ready) return error.InvalidFence;
        slot.* = .{};
        self.stats.aborted_waves += 1;
    }
};
