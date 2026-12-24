//! Host unit tests for CUDA SiOQ-DynaMoE sizing, compaction, staging, and tally gates.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const sioq = core.sioq_v098_types;
const lru = core.sioq_dynamoe_lru;
const dk = @import("dsv41_kernels");
const dm_mod = @import("sioq_dynamoe_cuda.zig");
const DynaMoE = dm_mod.DynaMoE;
const LayerCold = dm_mod.LayerCold;
const CptExpertMeta = dm_mod.CptExpertMeta;
const CPT_EXPERT_ELIDED_OFF = dm_mod.CPT_EXPERT_ELIDED_OFF;
const STAGING_SLOTS = dm_mod.STAGING_SLOTS;
const SLOT_BYTES = dm_mod.SLOT_BYTES;
const computeAutoHotGib = dm_mod.computeAutoHotGib;
const parseHotGibStr = dm_mod.parseHotGibStr;
const isSupportedRateQ4 = dm_mod.isSupportedRateQ4;
const isSupportedMixedRateQ4 = dm_mod.isSupportedMixedRateQ4;
const expectedExpertDataBytes = dm_mod.expectedExpertDataBytes;
const expectedExpertScaleBytes = dm_mod.expectedExpertScaleBytes;
const validateElidePinnedW2 = dm_mod.validateElidePinnedW2;
const parseMixedExpertAux = dm_mod.parseMixedExpertAux;
const buildCompactedProjPlan = dm_mod.buildCompactedProjPlan;
const types = dm_mod.types;
const DescEntry = types.DescEntry;
const StagingEntry = types.StagingEntry;
const Q_CAP = types.Q_CAP;
const Mode = dm_mod.Mode;

test "dsv41 cuda sioq_dynamoe: CptExpertMeta layout and TP2 EP-slice compaction start at offset 0" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(CptExpertMeta));
    try t.expectEqual(@as(usize, 0), @offsetOf(CptExpertMeta, "data_off"));
    try t.expectEqual(@as(usize, 8), @offsetOf(CptExpertMeta, "scale_off"));
    try t.expectEqual(@as(usize, 12), @offsetOf(CptExpertMeta, "rate_q4"));
    try t.expectEqual(@as(usize, 14), @offsetOf(CptExpertMeta, "flags"));
    try t.expectEqual(~@as(u64, 0), CPT_EXPERT_ELIDED_OFF);

    // Rank 1 of TP=2 holds experts [3..6) whose disk data_rel_off starts at 10 MiB
    const rows: u32 = 256;
    const cols: u32 = 256;
    const s_len: u32 = @intCast(try expectedExpertScaleBytes(rows, cols, @backingInt(sioq.ScaleMode.trellis_row_u4_g128)));
    const d0: u32 = @intCast(expectedExpertDataBytes(rows, cols, 12));
    const d1: u32 = @intCast(expectedExpertDataBytes(rows, cols, 4));
    const d2: u32 = @intCast(expectedExpertDataBytes(rows, cols, 8));
    const disk_base: u64 = 10 * 1024 * 1024;
    const scale_base: u32 = 4096;
    const slice = [_]sioq.ExpertTierEntry{
        .{ .expert_id = 3, .sub_tier = 6, .rate_q4 = 12, .codebook = 2, .flags = 1, .data_bytes = d0, .data_rel_off = disk_base, .scale_rel_off = scale_base, .scale_bytes = s_len },
        .{ .expert_id = 4, .sub_tier = 6, .rate_q4 = 4, .codebook = 2, .flags = 2, .data_bytes = d1, .data_rel_off = disk_base + d0, .scale_rel_off = scale_base + s_len, .scale_bytes = s_len },
        .{ .expert_id = 5, .sub_tier = 6, .rate_q4 = 8, .codebook = 2, .flags = 4, .data_bytes = d2, .data_rel_off = disk_base + d0 + d1, .scale_rel_off = scale_base + 2 * s_len, .scale_bytes = s_len },
    };

    const plan = try buildCompactedProjPlan(t.allocator, 3, &slice, 0, 0, 0, null);
    defer t.allocator.free(plan.meta);

    try t.expectEqual(@as(u64, 0), plan.meta[0].data_off);
    try t.expectEqual(@as(u64, d0), plan.meta[1].data_off);
    try t.expectEqual(@as(u64, d0 + d1), plan.meta[2].data_off);
    try t.expectEqual(@as(u32, 0), plan.meta[0].scale_off);
    try t.expectEqual(s_len, plan.meta[1].scale_off);
    try t.expectEqual(2 * s_len, plan.meta[2].scale_off);
    try t.expectEqual(@as(u16, 12), plan.meta[0].rate_q4);
    try t.expectEqual(@as(u16, 4), plan.meta[1].rate_q4);
    try t.expectEqual(@as(u16, 8), plan.meta[2].rate_q4);
    try t.expectEqual(@as(u32, 4), plan.min_rate_q4);
    try t.expectEqual(@as(u32, 12), plan.max_rate_q4);
    try t.expectEqual(@as(u64, 24), plan.sum_rate_q4);
    try t.expectEqual(@as(u64, d0 + d1 + d2), plan.data_bytes);
    try t.expect(plan.contiguous_data);
    try t.expect(plan.contiguous_scale);
}

test "dsv41 cuda sioq_dynamoe: ELIDE_PINNED_W2 saves ~2.2 GiB for 800 pinned experts and refuses non-pinned modes" {
    const t = std.testing;

    // 1. Fail-closed mode gate
    try t.expect(!(try validateElidePinnedW2(false, .adaptive)));
    try t.expect(!(try validateElidePinnedW2(false, .static)));
    try t.expect(!(try validateElidePinnedW2(false, .off)));
    try t.expect(!(try validateElidePinnedW2(false, .pinned)));
    try t.expect(try validateElidePinnedW2(true, .pinned));
    try t.expectError(error.ElideRequiresPinnedMode, validateElidePinnedW2(true, .adaptive));
    try t.expectError(error.ElideRequiresPinnedMode, validateElidePinnedW2(true, .static));
    try t.expectError(error.ElideRequiresPinnedMode, validateElidePinnedW2(true, .off));

    // 2. Real DeepSeek-V4.1 w2 geometry (40 layers x 384 experts, 5120 x 2304, rate_q4=8 + ROW_U4_G128) with 800
    const num_layers: u32 = 40;
    const ep_len: u32 = 384;
    const pinned_slots: u32 = 800;
    const w2_data_per_e = expectedExpertDataBytes(5120, 2304, 8); // 2,949,120 B
    const w2_scale_per_e = try expectedExpertScaleBytes(5120, 2304, @backingInt(sioq.ScaleMode.trellis_row_u4_g128));

    var layer_psi: [num_layers]f32 = @splat(1.0);
    const sens = try t.allocator.alloc(f32, num_layers * ep_len);
    defer t.allocator.free(sens);
    for (0..num_layers) |li| {
        for (0..ep_len) |e| {
            sens[li * ep_len + e] = @as(f32, @floatFromInt(ep_len - e)) + @as(f32, @floatFromInt(li)) * 0.01;
        }
    }
    const picks = try lru.selectGlobalPrewarm(t.allocator, num_layers, ep_len, pinned_slots, MIN_LAYER_FLOOR, &layer_psi, sens, 100);
    defer t.allocator.free(picks);
    try t.expectEqual(@as(usize, pinned_slots), picks.len);

    const elide_mask = try t.allocator.alloc(bool, num_layers * ep_len);
    defer t.allocator.free(elide_mask);
    @memset(elide_mask, false);
    for (picks) |pk| {
        try t.expect(pk.pinned);
        elide_mask[@as(usize, pk.layer) * ep_len + pk.local_slot] = true;
    }

    var total_saved_bytes: u64 = 0;
    var total_elided: u32 = 0;
    var total_kept_data: u64 = 0;
    var total_kept_scale: u64 = 0;
    for (0..num_layers) |li| {
        const layer_mask = elide_mask[li * ep_len ..][0..ep_len];
        const plan = try buildCompactedProjPlan(t.allocator, ep_len, null, w2_data_per_e, w2_scale_per_e, 8, layer_mask);
        defer t.allocator.free(plan.meta);
        total_saved_bytes += plan.elided_bytes;
        total_elided += plan.elided_count;
        total_kept_data += plan.data_bytes;
        total_kept_scale += plan.scale_bytes;

        // Every elided slot carries the ~0 sentinel; every non-elided slot has aligned compacted offsets
        for (0..ep_len) |loc| {
            if (layer_mask[loc]) {
                try t.expectEqual(CPT_EXPERT_ELIDED_OFF, plan.meta[loc].data_off);
                try t.expectEqual(@as(u32, 0), plan.meta[loc].scale_off);
            } else {
                try t.expect(plan.meta[loc].data_off != CPT_EXPERT_ELIDED_OFF);
                try t.expectEqual(@as(u64, 0), plan.meta[loc].data_off & 127);
                try t.expectEqual(@as(u32, 0), plan.meta[loc].scale_off & 15);
            }
        }
    }
    try t.expectEqual(pinned_slots, total_elided);
    const full_bytes: u64 = @as(u64, num_layers) * ep_len * (w2_data_per_e + w2_scale_per_e);
    try t.expectEqual(full_bytes, total_kept_data + total_kept_scale + total_saved_bytes);
    const saved_gib: f64 = @as(f64, @floatFromInt(total_saved_bytes)) / (1024.0 * 1024.0 * 1024.0);
    try t.expect(saved_gib > 2.20 and saved_gib < 2.28); // exact 2.239 GiB for 800 pinned w2 experts @ 2.0 bpw
}
