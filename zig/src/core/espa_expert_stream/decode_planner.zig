//! Eq. 2 demand-driven decode transfer planner, atomic rollback executor, and full cache invariant auditor.
const std = @import("std");
const types = @import("cache_types.zig");

const CacheError = types.CacheError;
const DecodePlan = types.DecodePlan;
const ExpertId = types.ExpertId;
const none = types.none;

/// Builds an Eq. 2 demand-driven decode plan overlapping Host-only hits (`h2`) with SSD misses (`m`).
pub fn planDecodeStep(
    cache: anytype,
    layer: u16,
    routed_experts: []const u16,
    out_h1: []ExpertId,
    out_h2: []ExpertId,
    out_m: []ExpertId,
) CacheError!DecodePlan {
    if (layer >= cache.config.num_layers) return error.InvalidLayer;
    @memset(cache.scratch_seen, false);
    var unique_count: usize = 0;
    for (routed_experts) |e| {
        if (e >= cache.config.experts_per_layer) return error.InvalidExpertId;
        if (!cache.scratch_seen[e]) {
            cache.scratch_seen[e] = true;
            cache.scratch_unique[unique_count] = e;
            unique_count += 1;
        }
    }
    if (unique_count > cache.config.gpu_slots) return error.InsufficientTierCapacity;

    var n_h1: usize = 0;
    var n_h2: usize = 0;
    var n_m: usize = 0;
    for (cache.scratch_unique[0..unique_count]) |e| {
        const id: ExpertId = .{ .layer = layer, .expert = e };
        switch (try cache.residency(id)) {
            .gpu => {
                if (n_h1 >= out_h1.len) return error.OutputBufferTooSmall;
                out_h1[n_h1] = id;
                n_h1 += 1;
            },
            .host => {
                if (n_h2 >= out_h2.len) return error.OutputBufferTooSmall;
                out_h2[n_h2] = id;
                n_h2 += 1;
            },
            .ssd => {
                if (n_m >= out_m.len) return error.OutputBufferTooSmall;
                out_m[n_m] = id;
                n_m += 1;
            },
        }
    }

    const stride = cache.config.row_stride_bytes;
    const h2_bytes = std.math.mul(u64, n_h2, stride) catch return error.Overflow;
    const m_bytes = std.math.mul(u64, n_m, stride) catch return error.Overflow;
    const h2d_bytes = if (cache.config.unified_memory)
        0
    else
        std.math.add(u64, h2_bytes, m_bytes) catch return error.Overflow;

    const h2_ns = std.math.mul(u64, n_h2, cache.config.h2d_ns_per_row) catch return error.Overflow;
    const m_ssd_ns = std.math.mul(u64, n_m, cache.config.ssd_ns_per_row) catch return error.Overflow;
    const m_h2d_ns = if (cache.config.unified_memory)
        0
    else
        std.math.mul(u64, n_m, cache.config.h2d_ns_per_row) catch return error.Overflow;

    const overlap_ns = if (cache.config.unified_memory)
        m_ssd_ns
    else
        std.math.add(u64, @max(h2_ns, m_ssd_ns), m_h2d_ns) catch return error.Overflow;
    const serial_ns = blk: {
        const s1 = std.math.add(u64, h2_ns, m_ssd_ns) catch return error.Overflow;
        break :blk std.math.add(u64, s1, m_h2d_ns) catch return error.Overflow;
    };

    return .{
        .layer = layer,
        .routed_unique_count = @intCast(unique_count),
        .h1_gpu_hits = out_h1[0..n_h1],
        .h2_host_hits = out_h2[0..n_h2],
        .m_ssd_misses = out_m[0..n_m],
        .h2d_bytes = h2d_bytes,
        .ssd_bytes = m_bytes,
        .overlap_ns = overlap_ns,
        .serial_ns = serial_ns,
    };
}

/// Executes a `DecodePlan` atomically: pins hits, overlaps `h2` H2D with `m` SSD reads, rolls back on error.
pub fn executeDecodePlan(cache: anytype, plan: DecodePlan) CacheError!void {
    errdefer cache.stats.rollbacks += 1;
    var pinned_h1: usize = 0;
    errdefer {
        var i: usize = pinned_h1;
        while (i > 0) {
            i -= 1;
            cache.unpinGpu(plan.h1_gpu_hits[i]) catch {};
        }
    }
    for (plan.h1_gpu_hits) |id| {
        _ = try cache.touchGpu(id);
        _ = try cache.pinGpu(id);
        pinned_h1 += 1;
    }

    var pinned_h2: usize = 0;
    errdefer {
        var i: usize = pinned_h2;
        while (i > 0) {
            i -= 1;
            cache.unpinHostDma(plan.h2_host_hits[i]) catch {};
        }
    }
    for (plan.h2_host_hits) |id| {
        _ = try cache.pinHostDma(id);
        pinned_h2 += 1;
    }

    var completed_h2_pins: usize = 0;
    errdefer {
        var i: usize = completed_h2_pins;
        while (i > 0) {
            i -= 1;
            cache.unpinGpu(plan.h2_host_hits[i]) catch {};
        }
    }
    for (plan.h2_host_hits) |id| {
        const ticket = try cache.beginH2d(id);
        errdefer cache.abortH2d(ticket) catch {};
        try cache.completeH2d(ticket);
        _ = try cache.pinGpu(id);
        completed_h2_pins += 1;
    }

    var completed_m_pins: usize = 0;
    errdefer {
        var i: usize = completed_m_pins;
        while (i > 0) {
            i -= 1;
            cache.unpinGpu(plan.m_ssd_misses[i]) catch {};
        }
    }
    for (plan.m_ssd_misses) |id| {
        const ssd_ticket = try cache.beginSsdLoad(id);
        errdefer cache.abortSsdLoad(ssd_ticket) catch {};
        try cache.completeSsdLoad(ssd_ticket);
        if (!cache.config.unified_memory) {
            const h2d_ticket = try cache.beginH2d(id);
            errdefer cache.abortH2d(h2d_ticket) catch {};
            try cache.completeH2d(h2d_ticket);
        }
        _ = try cache.pinGpu(id);
        completed_m_pins += 1;
    }

    for (plan.m_ssd_misses) |id| try cache.unpinGpu(id);
    for (plan.h2_host_hits) |id| {
        try cache.unpinGpu(id);
        try cache.unpinHostDma(id);
    }
    for (plan.h1_gpu_hits) |id| try cache.unpinGpu(id);

    cache.stats.decode_steps += 1;
    cache.stats.h1_gpu_hits += plan.h1_gpu_hits.len;
    cache.stats.h2_host_hits += plan.h2_host_hits.len;
    cache.stats.m_ssd_misses += plan.m_ssd_misses.len;
}

/// Audits every inclusivity, refcount, layer count, and zero-D2H invariant across all cache tables.
pub fn verifyInvariants(cache: anytype) CacheError!void {
    if (cache.stats.d2h_transfers != 0) return error.InvariantViolation;

    var gpu_total: usize = 0;
    for (cache.gpu_slots, 0..) |gs, i| {
        if (gs.expert_flat == none) {
            if (gs.pinned_count != 0 or gs.pending_load) return error.InvariantViolation;
            continue;
        }
        if (gs.expert_flat >= cache.experts.len) return error.InvariantViolation;
        const meta = cache.experts[gs.expert_flat];
        if (meta.gpu_slot != i) return error.InvariantViolation;
        if (meta.host_slot == none) return error.InvariantViolation;
        if (cache.config.unified_memory and meta.host_slot != i) return error.InvariantViolation;
        if (gs.layer != cache.expertIdOf(gs.expert_flat).layer) return error.InvariantViolation;
        gpu_total += 1;
    }

    var host_total: usize = 0;
    for (cache.host_slots, 0..) |hs, i| {
        if (hs.expert_flat == none) {
            if (hs.dma_pin_count != 0 or hs.pending_ssd) return error.InvariantViolation;
            continue;
        }
        if (hs.expert_flat >= cache.experts.len) return error.InvariantViolation;
        const meta = cache.experts[hs.expert_flat];
        if (meta.host_slot != i) return error.InvariantViolation;
        if (hs.layer != cache.expertIdOf(hs.expert_flat).layer) return error.InvariantViolation;
        host_total += 1;
    }

    var sum_gpu_layers: usize = 0;
    var sum_host_layers: usize = 0;
    for (cache.layers) |lm| {
        sum_gpu_layers += lm.gpu_resident_count;
        sum_host_layers += lm.host_resident_count;
    }
    if (sum_gpu_layers != gpu_total or sum_host_layers != host_total) return error.InvariantViolation;

    for (cache.experts, 0..) |meta, flat| {
        if (meta.gpu_slot != none) {
            if (meta.host_slot == none) return error.InvariantViolation;
            if (cache.gpu_slots[meta.gpu_slot].expert_flat != flat) return error.InvariantViolation;
        }
        if (meta.host_slot != none) {
            if (cache.host_slots[meta.host_slot].expert_flat != flat) return error.InvariantViolation;
        }
        if (meta.in_flight_ssd) {
            if (meta.host_slot == none) return error.InvariantViolation;
            const hs = cache.host_slots[meta.host_slot];
            if (!hs.pending_ssd or hs.dma_pin_count == 0) return error.InvariantViolation;
        }
        if (meta.in_flight_h2d) {
            if (meta.gpu_slot == none or meta.host_slot == none) return error.InvariantViolation;
            const gs = cache.gpu_slots[meta.gpu_slot];
            const hs = cache.host_slots[meta.host_slot];
            if (!gs.pending_load or gs.pinned_count == 0 or hs.dma_pin_count == 0) {
                return error.InvariantViolation;
            }
        }
    }
}
