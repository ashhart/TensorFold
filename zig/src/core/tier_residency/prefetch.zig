//! Async DMA prefetch queue planner and executor overlapping expert transfers with compute stages.

const std = @import("std");
const cache = @import("cache.zig");

/// Compute stage overlapped with asynchronous expert prefetch DMA transfers.
pub const PrefetchStage = enum(u8) {
    attention,
    shared_expert,
};

/// DMA transfer leg scheduled by the async prefetch queue planner.
pub const TransferKind = enum(u8) {
    ram_to_vram,
    ssd_to_ram,
    ssd_to_vram,
};

/// Single planned prefetch transfer overlapping with an active compute stage.
pub const PrefetchOp = struct {
    expert_id: u32,
    kind: TransferKind,
    overlap_stage: PrefetchStage,
    bytes: usize,
    est_us: f64,
};

/// Bandwidth and queue limits governing async prefetch overlap planning.
pub const PrefetchOptions = struct {
    overlap_stage: PrefetchStage = .shared_expert,
    stage_compute_us: f64 = 400.0,
    pcie_bw_gbps: f64 = 32.0,
    nvme_bw_gbps: f64 = 6.0,
    max_inflight: usize = 8,
    max_bytes_per_stage: usize = 64 << 20,
    allow_direct_ssd_to_vram: bool = false,
};

/// Summary of scheduled prefetch operations and overlap timing.
pub const PrefetchPlan = struct {
    queued_count: usize,
    skipped_hot: usize,
    skipped_duplicate: usize,
    queued_bytes: usize,
    total_transfer_us: f64,
    overlapped_us: f64,
    exposed_stall_us: f64,
};

/// Execution receipt returned after dispatching planned prefetch transfers into a TierCache.
pub const PrefetchExecReport = struct {
    completed: usize,
    skipped: usize,
    bytes_transferred: usize,
};

/// Covers every flat expert id for models under this bound; larger configs take the prefix scan.
const max_bitset_experts = 1 << 16;

/// Plans non-duplicate async DMA prefetch ops overlapped with shared-expert or attention stages.
pub fn planPrefetch(
    tc: *const cache.TierCache,
    next_experts: []const u32,
    opts: PrefetchOptions,
    out_ops: []PrefetchOp,
) !PrefetchPlan {
    if (opts.pcie_bw_gbps <= 0.0 or opts.nvme_bw_gbps <= 0.0 or opts.stage_compute_us < 0.0) {
        return error.InvalidPrefetchOptions;
    }
    var queued: usize = 0;
    var skipped_hot: usize = 0;
    var skipped_dup: usize = 0;
    var queued_bytes: usize = 0;
    var transfer_us: f64 = 0.0;
    const limit = @min(opts.max_inflight, out_ops.len);
    const use_bitset = tc.cfg.total_experts <= max_bitset_experts;
    var seen_words: [max_bitset_experts / 64]u64 = @splat(0);

    for (next_experts, 0..) |eid, idx| {
        if (eid >= tc.cfg.total_experts) return error.InvalidExpertId;
        const seen = if (use_bitset) blk: {
            const word = &seen_words[eid >> 6];
            const bit = @as(u64, 1) << @intCast(eid & 63);
            defer word.* |= bit;
            break :blk (word.* & bit) != 0;
        } else std.mem.indexOfScalar(u32, next_experts[0..idx], eid) != null;
        if (seen) {
            skipped_dup += 1;
            continue;
        }
        const tier = try tc.expertTier(eid);
        if (tier == .vram_hot) {
            skipped_hot += 1;
            continue;
        }
        if (queued >= limit) break;
        const next_bytes = std.math.add(usize, queued_bytes, tc.cfg.slab_bytes) catch break;
        if (next_bytes > opts.max_bytes_per_stage) break;

        const kind: TransferKind = switch (tier) {
            .ram_warm => .ram_to_vram,
            .ssd_cold => if (opts.allow_direct_ssd_to_vram) .ssd_to_vram else .ssd_to_ram,
            .vram_hot => unreachable,
        };
        const bw_gbps = switch (kind) {
            .ram_to_vram => opts.pcie_bw_gbps,
            .ssd_to_ram => opts.nvme_bw_gbps,
            .ssd_to_vram => @min(opts.nvme_bw_gbps, opts.pcie_bw_gbps),
        };
        const est_us = @as(f64, @floatFromInt(tc.cfg.slab_bytes)) / (bw_gbps * 1000.0);
        out_ops[queued] = .{
            .expert_id = eid,
            .kind = kind,
            .overlap_stage = opts.overlap_stage,
            .bytes = tc.cfg.slab_bytes,
            .est_us = est_us,
        };
        queued += 1;
        queued_bytes = next_bytes;
        transfer_us += est_us;
    }

    const overlapped = @min(transfer_us, opts.stage_compute_us);
    const stall = if (transfer_us > opts.stage_compute_us) transfer_us - opts.stage_compute_us else 0.0;
    return .{
        .queued_count = queued,
        .skipped_hot = skipped_hot,
        .skipped_duplicate = skipped_dup,
        .queued_bytes = queued_bytes,
        .total_transfer_us = transfer_us,
        .overlapped_us = overlapped,
        .exposed_stall_us = stall,
    };
}

/// Dispatches planned prefetch transfers through the cache transport into target tier slots.
pub fn executePrefetch(tc: *cache.TierCache, ops: []const PrefetchOp) !PrefetchExecReport {
    var completed: usize = 0;
    var skipped: usize = 0;
    var moved: usize = 0;
    for (ops) |op| {
        const target: cache.Tier = switch (op.kind) {
            .ram_to_vram, .ssd_to_vram => .vram_hot,
            .ssd_to_ram => .ram_warm,
        };
        if (try tc.prefetchSlab(op.expert_id, target)) {
            completed += 1;
            moved += op.bytes;
        } else {
            skipped += 1;
        }
    }
    return .{ .completed = completed, .skipped = skipped, .bytes_transferred = moved };
}
