//! Hardware-aware catalog recommender tests across real Apple, NVIDIA, AMD, Vulkan, CPU, and cluster profiles.
const std = @import("std");
const rec = @import("fit_recommend.zig");
const t = std.testing;

const GiB = rec.GiB;
const MiB = rec.MiB;
const KiB = rec.KiB;

fn m6MacMini24() rec.HardwareProfile {
    return .{ .name = "M6 Mac mini 24 GB", .backend = .metal, .total_mem_bytes = 24 * GiB, .avail_mem_bytes = 20 * GiB, .bandwidth_gbps = 153, .is_unified_memory = true, .supports_metal4 = true };
}

fn m5Pro64() rec.HardwareProfile {
    return .{ .name = "M5 Pro 64 GB", .backend = .metal, .total_mem_bytes = 64 * GiB, .avail_mem_bytes = 54 * GiB, .bandwidth_gbps = 307, .is_unified_memory = true, .supports_metal4 = true };
}

fn m5Max128() rec.HardwareProfile {
    return .{ .name = "M5 Max 128 GB", .backend = .metal, .total_mem_bytes = 128 * GiB, .avail_mem_bytes = 112 * GiB, .bandwidth_gbps = 614, .is_unified_memory = true, .supports_metal4 = true };
}

fn m5Ultra256() rec.HardwareProfile {
    return .{ .name = "M5 Ultra 256 GB", .backend = .metal, .total_mem_bytes = 256 * GiB, .avail_mem_bytes = 228 * GiB, .bandwidth_gbps = 1200, .is_unified_memory = true, .supports_metal4 = true };
}

fn gb10_128(tmpfs: bool) rec.HardwareProfile {
    return .{ .name = "NVIDIA GB10 128 GB", .backend = .cuda, .total_mem_bytes = 128 * GiB, .avail_mem_bytes = 116 * GiB, .bandwidth_gbps = 273, .is_unified_memory = true, .sm_version = 121, .spill_fs_is_tmpfs = tmpfs };
}

fn rtx5090_32() rec.HardwareProfile {
    return .{ .name = "RTX 5090 32 GB", .backend = .cuda, .total_mem_bytes = 32 * GiB, .avail_mem_bytes = 31 * GiB, .bandwidth_gbps = 1792, .is_unified_memory = false, .sm_version = 120 };
}

fn radeonR9700_32() rec.HardwareProfile {
    return .{ .name = "Radeon R9700 32 GB", .backend = .hip, .total_mem_bytes = 32 * GiB, .avail_mem_bytes = 31 * GiB, .bandwidth_gbps = 640, .is_unified_memory = false };
}

fn cluster2xGb10() rec.HardwareProfile {
    return .{ .name = "2x GB10 256 GB Cluster", .backend = .cuda, .total_mem_bytes = 256 * GiB, .avail_mem_bytes = 232 * GiB, .bandwidth_gbps = 546, .is_unified_memory = true, .sm_version = 121, .device_count = 2, .node_count = 2 };
}

fn findById(list: []const rec.Recommendation, id: []const u8) ?rec.Recommendation {
    for (list) |r| if (std.mem.eql(u8, r.candidate.id, id)) return r;
    return null;
}

fn align16k(sz: u64) u64 {
    const s = @max(sz, 16);
    return ((s + 16383) / 16384) * 16384;
}

/// Independent Qwen3.8-27B exact-base runner lower bound (gdn_pool + prompt_memory + before-state + KV).
fn qwen27RunnerLowerBound(ctx: u32, slots: u32, rows: u32) u64 {
    const s: u64 = slots;
    const r: u64 = rows;
    const kv = 16 * s * (2 * align16k(@as(u64, ctx) * 1024 * 2));
    const state = 48 * s * (6144 * 128 * 4);
    const hist = 48 * s * (10240 * 3 * 2);
    const before: u64 = if (slots > 1) align16k(state) else 0;
    const gdn_shared = align16k(48 * r * 10240 * 2) + 2 * align16k(48 * r * 2048 * 2) + align16k(48 * r * 6144 * 2) + align16k(48 * r * 48 * 4) + align16k(48 * r * 48 * 2) + align16k(@as(u64, @min(r, 128)) * 6144 * 128 * 4) + align16k(r * 6144 * 2);
    const taps = align16k(r * 5 * 5120 * 2);
    return kv + align16k(state) + 2 * align16k(hist) + before + gdn_shared + taps + s * (256 * MiB);
}

/// Independent GLM-5.3-Flash Metal TP2 per-stream lower bound (2 KDA banks + 2 conv + duplicated MLA).
fn glmMetalPairStreamLowerBound(ctx: u32) u64 {
    const kda_rank: u64 = 34 * (2 * (32 * 128 * 128 * 4) + 2 * (3 * 3 * 32 * 128 * 2));
    const mla_rank: u64 = 12 * (@as(u64, ctx) * ((512 + 2 * 128) * 2 + (128 * 2) / 4));
    return 2 * (kda_rank + mla_rank);
}

/// Independent GLM-5.3-Flash CUDA TP2 shared prompt, twin, decode, and MTP buffer lower bound across 2 ranks.
fn glmCudaPairBuffersLowerBound(mtp: bool) u64 {
    const f15_rank: u64 = 692_060_160 + (10_240 * 32 * 512 * 4) + (3 * 2048 * 4096 * 2) + (3 * 2048 * 4096 * 4);
    const extra_bp_rank: u64 = 518_729_472;
    const pair_twin_rank: u64 = 225_996_800;
    const decode_pair_rank: u64 = 2 * 40_741_888;
    const mtp_shared_rank: u64 = if (mtp) 41_546_496 else 0;
    return 2 * (f15_rank + extra_bp_rank + pair_twin_rank + decode_pair_rank + mtp_shared_rank);
}

/// Independent GLM-5.3-Flash CUDA TP2 State lower bound (2 KDA banks, window saves, 4096-row rings, MLA).
fn glmCudaPairStateLowerBound(ctx: u32) u64 {
    const c: u64 = ctx;
    const ring: u64 = @min(c, 4096);
    const pk_rows: u64 = c / 4 + 2;
    const kda_rank: u64 = 34 * (9 * 4096 * 2 + 2 * 32 * 128 * 128 * 4 + 32 * 12584 * 2 + 32 * 4096 * 4 + 32 * 4096 * 2 + 32 * 4096 * 4 + 32 * 32 * 4);
    const mla_rank: u64 = 12 * (c * 512 * 2 + 2 * ring * 128 * 2 + pk_rows * 128 * 2);
    return 2 * (kda_rank + mla_rank);
}

test "parseIntent accepts all five intents case-insensitively and rejects unknown labels" {
    try t.expectEqual(@as(?rec.Intent, .coding), rec.parseIntent("coding"));
    try t.expectEqual(@as(?rec.Intent, .chat), rec.parseIntent(" CHAT "));
    try t.expectEqual(@as(?rec.Intent, .reasoning), rec.parseIntent("Reasoning"));
    try t.expectEqual(@as(?rec.Intent, .vision), rec.parseIntent("vision"));
    try t.expectEqual(@as(?rec.Intent, .fast), rec.parseIntent("FAST"));
    try t.expectEqual(@as(?rec.Intent, null), rec.parseIntent("audio"));
}

test "Qwen3.8-27B row-dependent scratch and before-state never overbook 21 GiB or M6 Mac mini 24 GB" {
    const tight_64: rec.HardwareProfile = .{ .name = "M5 Pro 23G avail", .backend = .metal, .total_mem_bytes = 64 * GiB, .avail_mem_bytes = 23 * GiB, .bandwidth_gbps = 307, .is_unified_memory = true, .supports_metal4 = true };
    const list64 = try rec.recommendDefault(t.allocator, tight_64, .coding);
    defer t.allocator.free(list64);
    const q27_64 = findById(list64, "qwen3.8-27b-dflash2").?;
    try t.expect(q27_64.usable_mem_bytes >= 21 * GiB and q27_64.usable_mem_bytes < 22 * GiB);
    try t.expect(q27_64.fits);
    try t.expectEqual(@as(u32, 1), q27_64.recommended_parallel);
    try t.expectEqual(@as(u32, 512), q27_64.recommended_prefill_chunk);
    try t.expectEqual(rec.DraftMode.off, q27_64.recommended_drafts);
    const lb_2slots = q27_64.candidate.weights_bytes + qwen27RunnerLowerBound(32768, 2, 512);
    try t.expect(lb_2slots > q27_64.usable_mem_bytes);
    const lb_chosen = q27_64.candidate.weights_bytes + qwen27RunnerLowerBound(q27_64.recommended_context, q27_64.recommended_parallel, q27_64.recommended_prefill_chunk);
    try t.expect(q27_64.estimated_footprint_bytes >= lb_chosen);
    try t.expect(lb_chosen <= q27_64.usable_mem_bytes);

    const coding24 = try rec.recommendDefault(t.allocator, m6MacMini24(), .coding);
    defer t.allocator.free(coding24);
    const q27_24 = findById(coding24, "qwen3.8-27b-dflash2").?;
    try t.expect(q27_24.fits);
    try t.expectEqual(rec.FitTier.tight, q27_24.fit);
    try t.expectEqual(@as(u32, 1), q27_24.recommended_parallel);
    try t.expectEqual(@as(u32, 128), q27_24.recommended_prefill_chunk);
    try t.expect(q27_24.recommended_context < 32768 and q27_24.recommended_context >= 16384);
    const lb_24 = q27_24.candidate.weights_bytes + qwen27RunnerLowerBound(q27_24.recommended_context, q27_24.recommended_parallel, q27_24.recommended_prefill_chunk);
    try t.expect(q27_24.estimated_footprint_bytes >= lb_24);
    try t.expect(lb_24 <= q27_24.usable_mem_bytes);

    const best_coding = rec.bestFit(coding24).?;
    try t.expectEqualStrings("lfm2.5-24b", best_coding.candidate.id);
    try t.expectEqual(rec.FitTier.optimal, best_coding.fit);
    try t.expect(best_coding.recommended_parallel >= 4);
}

test "GLM-5.3-Flash Metal and CUDA pairs preserve replicated MLA windows and both KDA state banks" {
    const mac_pair: rec.HardwareProfile = .{ .name = "2x Mac 256G/177G avail", .backend = .metal, .total_mem_bytes = 256 * GiB, .avail_mem_bytes = 177 * GiB, .bandwidth_gbps = 1200, .is_unified_memory = true, .supports_metal4 = true, .device_count = 2, .node_count = 2 };
    const list_m = try rec.recommendDefault(t.allocator, mac_pair, .coding);
    defer t.allocator.free(list_m);
    const glm_m = findById(list_m, "glm-5.3-flash-mlx").?;
    try t.expectEqual(@as(u64, 173 * GiB), glm_m.usable_mem_bytes);
    try t.expect(glm_m.fits);
    try t.expectEqual(@as(u32, 1), glm_m.recommended_parallel);
    try t.expectEqual(@as(u64, 38_400), glm_m.candidate.kv_bytes_per_token);
    const per_stream_lb = glmMetalPairStreamLowerBound(glm_m.recommended_context);
    try t.expect(glm_m.candidate.weights_bytes + 3 * per_stream_lb > glm_m.usable_mem_bytes);
    const chosen_lb = glm_m.candidate.weights_bytes + @as(u64, glm_m.recommended_parallel) * per_stream_lb;
    try t.expect(glm_m.estimated_footprint_bytes >= chosen_lb);
    try t.expect(chosen_lb <= glm_m.usable_mem_bytes);

    const list_c = try rec.recommendDefault(t.allocator, cluster2xGb10(), .coding);
    defer t.allocator.free(list_c);
    const glm_c = rec.bestFit(list_c).?;
    try t.expectEqualStrings("glm-5.3-flash-fp4", glm_c.candidate.id);
    try t.expectEqual(@as(u64, 38_400), glm_c.candidate.kv_bytes_per_token);
    try t.expect(glm_c.candidate.stream_fixed_bytes >= 484_713_472);
    try t.expect(glm_c.candidate.scratch_fixed_bytes >= glmCudaPairBuffersLowerBound(true));
    try t.expectEqual(rec.DraftMode.mtp, glm_c.recommended_drafts);
    try t.expect(glm_c.recommended_parallel >= 16);
    try t.expectEqual(rec.SpillMode.ssd, glm_c.recommended_spill);
    try t.expectEqual(rec.FitTier.unsupported_backend, findById(list_c, "glm-5.3-flash-mlx").?.fit);
}

test "GLM-5.3-Flash CUDA charges concurrent TP2 startup buffers before advertising fit and scales to TP4" {
    const overbooked_tp2: rec.HardwareProfile = .{ .name = "2x GB10 256G/173G avail", .backend = .cuda, .total_mem_bytes = 256 * GiB, .avail_mem_bytes = 173 * GiB, .bandwidth_gbps = 546, .is_unified_memory = true, .sm_version = 121, .device_count = 2, .node_count = 2 };
    const list_173 = try rec.recommendDefault(t.allocator, overbooked_tp2, .coding);
    defer t.allocator.free(list_173);
    const glm_173 = findById(list_173, "glm-5.3-flash-fp4").?;
    try t.expectEqual(@as(u64, 169 * GiB), glm_173.usable_mem_bytes);
    try t.expect(!glm_173.fits);
    try t.expectEqual(rec.FitTier.too_large, glm_173.fit);
    const exact_lb_173 = glm_173.candidate.weights_bytes + glmCudaPairBuffersLowerBound(false) + glmCudaPairStateLowerBound(32768);
    try t.expect(exact_lb_173 > glm_173.usable_mem_bytes);

    const tight_no_mtp: rec.HardwareProfile = .{ .name = "2x GB10 256G/175G avail", .backend = .cuda, .total_mem_bytes = 256 * GiB, .avail_mem_bytes = 175 * GiB, .bandwidth_gbps = 546, .is_unified_memory = true, .sm_version = 121, .device_count = 2, .node_count = 2 };
    const list_175 = try rec.recommendDefault(t.allocator, tight_no_mtp, .coding);
    defer t.allocator.free(list_175);
    const glm_175 = findById(list_175, "glm-5.3-flash-fp4").?;
    try t.expectEqual(@as(u64, 171 * GiB), glm_175.usable_mem_bytes);
    try t.expect(glm_175.fits);
    try t.expectEqual(rec.DraftMode.off, glm_175.recommended_drafts);
    try t.expectEqual(@as(u32, 1), glm_175.recommended_parallel);
    const lb_175 = glm_175.candidate.weights_bytes + glmCudaPairBuffersLowerBound(false) + glmCudaPairStateLowerBound(glm_175.recommended_context);
    try t.expect(glm_175.estimated_footprint_bytes >= lb_175);
    try t.expect(lb_175 <= glm_175.usable_mem_bytes);

    const constrained_mtp: rec.HardwareProfile = .{ .name = "2x GB10 256G/177G avail", .backend = .cuda, .total_mem_bytes = 256 * GiB, .avail_mem_bytes = 177 * GiB, .bandwidth_gbps = 546, .is_unified_memory = true, .sm_version = 121, .device_count = 2, .node_count = 2 };
    const list_177 = try rec.recommendDefault(t.allocator, constrained_mtp, .coding);
    defer t.allocator.free(list_177);
    const glm_177 = findById(list_177, "glm-5.3-flash-fp4").?;
    try t.expectEqual(@as(u64, 173 * GiB), glm_177.usable_mem_bytes);
    try t.expect(glm_177.fits);
    try t.expectEqual(rec.FitTier.tight, glm_177.fit);
    try t.expectEqual(@as(u32, 32768), glm_177.recommended_context);
    try t.expectEqual(@as(u32, 1), glm_177.recommended_parallel);
    try t.expectEqual(rec.DraftMode.mtp, glm_177.recommended_drafts);
    const lb_177 = glm_177.candidate.weights_bytes + glmCudaPairBuffersLowerBound(true) + glmCudaPairStateLowerBound(glm_177.recommended_context);
    try t.expect(glm_177.estimated_footprint_bytes >= lb_177);
    try t.expect(lb_177 <= glm_177.usable_mem_bytes);

    const tp4_tight: rec.HardwareProfile = .{ .name = "4x GB10 512G/181G avail", .backend = .cuda, .total_mem_bytes = 512 * GiB, .avail_mem_bytes = 181 * GiB, .bandwidth_gbps = 1092, .is_unified_memory = true, .sm_version = 121, .device_count = 4, .node_count = 4 };
    const list_tp4 = try rec.recommendDefault(t.allocator, tp4_tight, .coding);
    defer t.allocator.free(list_tp4);
    const glm_tp4 = findById(list_tp4, "glm-5.3-flash-fp4").?;
    try t.expect(!glm_tp4.fits);
    try t.expectEqual(rec.FitTier.too_large, glm_tp4.fit);
}

test "CUDA catalog startup scratch and sliding ring lower bounds hold for Kolibri, FlashNext, Nemotron, and Qwen" {
    const list = try rec.recommendDefault(t.allocator, gb10_128(false), .coding);
    defer t.allocator.free(list);
    const kol = findById(list, "kolibri-1-fp8").?;
    try t.expect(kol.fits);
    try t.expectEqual(@as(u64, 40 * 2 * 8768 * 4 * 128 * 2), kol.candidate.stream_fixed_bytes);
    try t.expect(kol.candidate.scratch_fixed_bytes >= 1_360_000_000);
    const fnx = findById(list, "qwen3.8-flash-next-4bit").?;
    try t.expect(fnx.fits);
    try t.expect(fnx.candidate.scratch_fixed_bytes >= 1_973_987_368);
    const sup = findById(list, "nemotron-3.5-super-vl").?;
    try t.expect(sup.fits);
    try t.expect(sup.candidate.scratch_fixed_bytes >= 2 * GiB);
    const q35 = findById(list, "qwen3.6-35b-mtp").?;
    try t.expect(q35.fits);
    try t.expect(q35.candidate.scratch_fixed_bytes >= 831_015_068);
    try t.expect(q35.candidate.stream_fixed_bytes >= 198_328_320);
}

test "HIP, Vulkan, and CPU enforce native backend families, Vulkan limits, and spill capability" {
    const hip_vis = try rec.recommendDefault(t.allocator, radeonR9700_32(), .vision);
    defer t.allocator.free(hip_vis);
    try t.expectEqual(rec.FitTier.unsupported_backend, findById(hip_vis, "gemma-4-31b-dflash").?.fit);
    try t.expectEqual(rec.FitTier.unsupported_backend, findById(hip_vis, "lfm2.5-24b").?.fit);
    try t.expectEqual(rec.FitTier.unsupported_backend, findById(hip_vis, "glm-5.3-flash-mlx").?.fit);
    const top_hip_vis = rec.bestFit(hip_vis).?;
    try t.expectEqualStrings("qwen3.8-27b-dflash2", top_hip_vis.candidate.id);
    try t.expect(top_hip_vis.supports_vision_on_backend);

    const vk = try rec.recommendDefault(t.allocator, .{ .name = "Vulkan 24 GB", .backend = .vulkan, .total_mem_bytes = 24 * GiB, .avail_mem_bytes = 22 * GiB, .bandwidth_gbps = 480 }, .coding);
    defer t.allocator.free(vk);
    const vk_top = rec.bestFit(vk).?;
    try t.expectEqualStrings("qwen3.5-2b", vk_top.candidate.id);
    try t.expectEqual(@as(u32, 1), vk_top.recommended_parallel);
    try t.expectEqual(@as(u32, 7168), vk_top.recommended_context);
    try t.expectEqual(rec.DraftMode.off, vk_top.recommended_drafts);
    try t.expectEqual(rec.SpillMode.off, vk_top.recommended_spill);
    try t.expectEqual(rec.FitTier.unsupported_backend, findById(vk, "lfm2.5-24b").?.fit);
    try t.expectEqual(rec.FitTier.unsupported_backend, findById(vk, "gemma-4-31b-dflash").?.fit);

    const cpu = try rec.recommendDefault(t.allocator, .{ .name = "CPU 64 GB", .backend = .cpu, .total_mem_bytes = 64 * GiB, .avail_mem_bytes = 48 * GiB }, .chat);
    defer t.allocator.free(cpu);
    const cpu_top = rec.bestFit(cpu).?;
    try t.expectEqualStrings("qwen3.5-2b", cpu_top.candidate.id);
    try t.expectEqual(rec.SpillMode.off, cpu_top.recommended_spill);
    try t.expectEqual(rec.DraftMode.off, cpu_top.recommended_drafts);
    try t.expectEqual(rec.FitTier.unsupported_backend, findById(cpu, "nemotron-3.5-30b-mtp").?.fit);
}

test "M5 Pro 64 GB ranks fast MTP, coding DFlash2, and Gemma 4 vision with real KV and sliding ring math" {
    const fast = try rec.recommendDefault(t.allocator, m5Pro64(), .fast);
    defer t.allocator.free(fast);
    const best_fast = rec.bestFit(fast).?;
    try t.expectEqualStrings("nemotron-3.5-30b-mtp", best_fast.candidate.id);
    try t.expectEqual(rec.DraftMode.mtp, best_fast.recommended_drafts);
    try t.expect(best_fast.recommended_parallel > 16);

    const coding = try rec.recommendDefault(t.allocator, m5Pro64(), .coding);
    defer t.allocator.free(coding);
    const best_coding = rec.bestFit(coding).?;
    try t.expectEqualStrings("qwen3.8-27b-dflash2", best_coding.candidate.id);
    try t.expectEqual(rec.DraftMode.dflash2, best_coding.recommended_drafts);
    try t.expect(best_coding.recommended_parallel >= 6);
    const q27_lb = best_coding.candidate.weights_bytes + best_coding.candidate.drafter_bytes + qwen27RunnerLowerBound(best_coding.recommended_context, best_coding.recommended_parallel, best_coding.recommended_prefill_chunk);
    try t.expect(best_coding.estimated_footprint_bytes >= q27_lb);
    try t.expect(q27_lb <= best_coding.usable_mem_bytes);

    const vision = try rec.recommendDefault(t.allocator, m5Pro64(), .vision);
    defer t.allocator.free(vision);
    const best_vis = rec.bestFit(vision).?;
    try t.expect(best_vis.supports_vision_on_backend);
    try t.expectEqual(rec.DraftMode.dflash2, best_vis.recommended_drafts);
    const gemma = findById(vision, "gemma-4-31b-dflash").?;
    try t.expect(gemma.fits and gemma.supports_vision_on_backend);
    try t.expectEqual(@as(u64, 10 * 4 * 512 * 2 * 2), gemma.candidate.kv_bytes_per_token);
    try t.expectEqual(@as(u64, 50 * 1536 * 16 * 256 * 2 * 2), gemma.candidate.stream_fixed_bytes);
    try t.expectEqual(rec.DraftMode.dflash2, gemma.recommended_drafts);
    try t.expect(gemma.estimated_footprint_bytes <= gemma.usable_mem_bytes);
}

test "M5 Max 128 GB and M5 Ultra 256 GB surface flagship Flash Next models with MTP" {
    const max_code = try rec.recommendDefault(t.allocator, m5Max128(), .coding);
    defer t.allocator.free(max_code);
    const top_max = rec.bestFit(max_code).?;
    try t.expectEqualStrings("qwen3.8-flash-next-4bit", top_max.candidate.id);
    try t.expectEqual(rec.DraftMode.mtp, top_max.recommended_drafts);
    try t.expect(top_max.recommended_parallel >= 16);

    const ultra_reason = try rec.recommendDefault(t.allocator, m5Ultra256(), .reasoning);
    defer t.allocator.free(ultra_reason);
    const top_ultra = rec.bestFit(ultra_reason).?;
    try t.expectEqualStrings("qwen3.8-flash-next-6bit", top_ultra.candidate.id);
    try t.expectEqual(rec.DraftMode.mtp, top_ultra.recommended_drafts);
    try t.expectEqual(@as(u32, 2048), top_ultra.recommended_prefill_chunk);
}

test "GB10 128 GB picks Super VL for vision and refuses tmpfs spill across every fitting model" {
    const vis = try rec.recommendDefault(t.allocator, gb10_128(true), .vision);
    defer t.allocator.free(vis);
    const top_vis = rec.bestFit(vis).?;
    try t.expectEqualStrings("nemotron-3.5-super-vl", top_vis.candidate.id);
    try t.expect(top_vis.supports_vision_on_backend);
    try t.expectEqual(rec.SpillMode.off, top_vis.recommended_spill);
    try t.expect(top_vis.warning != null);
    try t.expect(std.mem.indexOf(u8, top_vis.warning.?, "tmpfs") != null);

    for (vis) |r| {
        if (!r.fits) continue;
        try t.expectEqual(rec.SpillMode.off, r.recommended_spill);
        try t.expectEqualStrings("bit_exact", r.exactness);
        try t.expectEqualStrings("bf16", r.kv_precision);
        try t.expect(r.estimated_footprint_bytes <= r.usable_mem_bytes);
    }

    const pair_cuda = findById(vis, "glm-5.3-flash-fp4").?;
    try t.expect(!pair_cuda.fits);
    try t.expectEqual(rec.FitTier.cluster_required, pair_cuda.fit);
    try t.expectEqual(rec.FitTier.unsupported_backend, findById(vis, "glm-5.3-flash-mlx").?.fit);
}

test "RTX 5090 32 GB and Radeon R9700 32 GB produce strong coding, fast, and vision picks" {
    for ([_]rec.HardwareProfile{ rtx5090_32(), radeonR9700_32() }) |hw| {
        const coding = try rec.recommendDefault(t.allocator, hw, .coding);
        defer t.allocator.free(coding);
        const top_code = rec.bestFit(coding).?;
        try t.expectEqualStrings("qwen3.6-35b-mtp", top_code.candidate.id);
        try t.expectEqual(rec.DraftMode.mtp, top_code.recommended_drafts);
        try t.expect(top_code.recommended_parallel >= 4);
        try t.expect(top_code.recommended_prefill_chunk >= 1024);

        const fast = try rec.recommendDefault(t.allocator, hw, .fast);
        defer t.allocator.free(fast);
        try t.expectEqualStrings("nemotron-3.5-30b-mtp", rec.bestFit(fast).?.candidate.id);

        const vision = try rec.recommendDefault(t.allocator, hw, .vision);
        defer t.allocator.free(vision);
        try t.expect(rec.bestFit(vision).?.supports_vision_on_backend);
    }
}

test "recommender strictly rejects lossy KV defaults and never recommends them" {
    const custom = [_]rec.Candidate{
        .{ .id = "lossy-fake", .title = "Lossy KV Model", .format = "FP4 + int4 KV", .repo = "example/lossy", .weights_bytes = 4 * GiB, .backends = .{ .cuda = true, .metal = true }, .quality_score = 100, .intent_scores = .{ .coding = 100, .chat = 100, .reasoning = 100, .vision = 100, .fast = 100 }, .exact_kv_default = false },
        .{ .id = "exact-real", .title = "Exact BF16 Model", .format = "TFQ", .repo = "example/exact", .weights_bytes = 4 * GiB, .backends = .{ .cuda = true, .metal = true }, .quality_score = 70, .intent_scores = .{ .coding = 70, .chat = 70, .reasoning = 70, .vision = 0, .fast = 70 }, .exact_kv_default = true },
    };
    const recs = try rec.recommend(t.allocator, rtx5090_32(), .coding, &custom);
    defer t.allocator.free(recs);
    const top = rec.bestFit(recs).?;
    try t.expectEqualStrings("exact-real", top.candidate.id);
    try t.expectEqualStrings("bit_exact", top.exactness);
    try t.expectEqualStrings("bf16", top.kv_precision);

    const rejected = findById(recs, "lossy-fake").?;
    try t.expect(!rejected.fits);
    try t.expectEqual(rec.FitTier.lossy_rejected, rejected.fit);
    try t.expectEqual(@as(u32, 0), rejected.rank);
}

test "tight-memory, max_context cap, and zero-overflow extreme candidates never panic" {
    const max = std.math.maxInt(u64);
    const extreme = [_]rec.Candidate{
        .{ .id = "huge-overflow", .title = "Overflow Guard", .format = "TFQ", .repo = "example/huge", .weights_bytes = max, .kv_bytes_per_token = max, .stream_fixed_bytes = max, .backends = .{ .cuda = true } },
        .{ .id = "short-ctx", .title = "Short Context", .format = "TFQ", .repo = "example/short", .weights_bytes = 2 * GiB, .kv_bytes_per_token = 8 * KiB, .default_context = 32768, .max_context = 8192, .backends = .{ .cuda = true } },
    };
    const recs = try rec.recommend(t.allocator, rtx5090_32(), .chat, &extreme);
    defer t.allocator.free(recs);
    try t.expectEqual(rec.FitTier.too_large, findById(recs, "huge-overflow").?.fit);
    const short = findById(recs, "short-ctx").?;
    try t.expect(short.fits);
    try t.expectEqual(@as(u32, 8192), short.recommended_context);

    const zero_recs = try rec.recommendDefault(t.allocator, .{ .name = "Empty", .backend = .cpu, .total_mem_bytes = 0, .avail_mem_bytes = 0 }, .chat);
    defer t.allocator.free(zero_recs);
    try t.expect(rec.bestFit(zero_recs) == null);
}

test "terminal table and JSON outputs render cleanly and round-trip via std.json" {
    const hw = gb10_128(true);
    const recs = try rec.recommendDefault(t.allocator, hw, .coding);
    defer t.allocator.free(recs);

    var tbl: std.Io.Writer.Allocating = .init(t.allocator);
    defer tbl.deinit();
    try rec.writeTable(recs, hw, .coding, true, &tbl.writer);
    try t.expect(std.mem.indexOf(u8, tbl.written(), "Recommendations for NVIDIA GB10 128 GB") != null);
    try t.expect(std.mem.indexOf(u8, tbl.written(), "exact=bit_exact kv=bf16") != null);
    try t.expect(std.mem.indexOf(u8, tbl.written(), "RANK  MODEL") != null);
    try t.expect(std.mem.indexOf(u8, tbl.written(), "best: ") != null);
    try t.expect(std.mem.indexOf(u8, tbl.written(), "tmpfs") != null);

    const json_bytes = try rec.toJsonAlloc(t.allocator, recs, hw, .coding);
    defer t.allocator.free(json_bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json_bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try t.expectEqual(@as(i64, 1), root.get("schema").?.integer);
    try t.expectEqualStrings("coding", root.get("intent").?.string);
    try t.expectEqualStrings("bit_exact", root.get("exactness").?.string);
    try t.expectEqualStrings("bf16", root.get("kv_precision").?.string);
    try t.expect(root.get("fitting_count").?.integer > 0);
    const items = root.get("recommendations").?.array.items;
    try t.expectEqual(rec.default_catalog.len, items.len);
    const first = items[0].object;
    try t.expectEqual(@as(i64, 1), first.get("rank").?.integer);
    try t.expect(first.get("fits").?.bool);
    try t.expectEqualStrings(root.get("best_id").?.string, first.get("id").?.string);
    try t.expectEqualStrings("off", first.get("spill").?.string);
}

test "chat intent, slow disk warning, and deterministic repeatability hold across runs" {
    var hw = m5Pro64();
    hw.spill_disk_is_slow = true;
    const first = try rec.recommendDefault(t.allocator, hw, .chat);
    defer t.allocator.free(first);
    const second = try rec.recommendDefault(t.allocator, hw, .chat);
    defer t.allocator.free(second);

    try t.expectEqual(first.len, second.len);
    for (first, second) |a, b| {
        try t.expectEqual(a.rank, b.rank);
        try t.expectEqual(a.score, b.score);
        try t.expectEqual(a.fit, b.fit);
        try t.expectEqualStrings(a.candidate.id, b.candidate.id);
    }
    const top = rec.bestFit(first).?;
    try t.expectEqual(rec.SpillMode.off, top.recommended_spill);
    try t.expect(top.warning != null);
    try t.expect(std.mem.indexOf(u8, top.warning.?, "slow") != null);
}

/// Independent Flash Next 125B CUDA base per-rank sequence state at Heads.full (cuda_seq_bytes.zig:48).
fn flashNextFullHeadRankState(ctx: u32) u64 {
    const c: u64 = ctx;
    const linear: u64 = 36 * (3 * 10240 * 2 + 48 * 128 * 128 * 4);
    const attn: u64 = 12 * (c * (2 * 2 * 256 * 2 + 128 * 2) + ((c + 3) / 4) * 128 * 2);
    const tail: u64 = 9 * 4 * 2560 * 2;
    return linear + attn + tail;
}

/// Independent Flash Next 125B CUDA collective startup scratch across `ranks` with head_rows=3072.
fn flashNextCollectiveScratchLowerBound(ranks: u64) u64 {
    const base_rank: u64 = 1_973_987_368 + (3072 - 32) * 248_320;
    return ranks * base_rank;
}

test "Flash Next CUDA refuses MLX multi-rank admission and prices TP2 split vs TP4 full-head geometry" {
    const tp2_hw = cluster2xGb10();
    const list_tp2 = try rec.recommendDefault(t.allocator, tp2_hw, .coding);
    defer t.allocator.free(list_tp2);
    const mlx_tp2 = findById(list_tp2, "qwen3.8-flash-next-4bit").?;
    try t.expect(!mlx_tp2.fits);
    try t.expectEqual(rec.FitTier.unsupported_hardware, mlx_tp2.fit);
    try t.expect(findById(list_tp2, "nemotron-3.5-super-vl").?.fits);
    try t.expectEqual(rec.FitTier.unsupported_hardware, findById(list_tp2, "kolibri-1-fp8").?.fit);

    const tp4_100g: rec.HardwareProfile = .{ .name = "4x GB10 512G/100G avail", .backend = .cuda, .total_mem_bytes = 512 * GiB, .avail_mem_bytes = 100 * GiB, .bandwidth_gbps = 1092, .is_unified_memory = true, .sm_version = 121, .device_count = 4, .node_count = 4 };
    const list_tp4 = try rec.recommendDefault(t.allocator, tp4_100g, .coding);
    defer t.allocator.free(list_tp4);
    const mlx_tp4 = findById(list_tp4, "qwen3.8-flash-next-4bit").?;
    try t.expect(!mlx_tp4.fits);
    try t.expectEqual(rec.FitTier.unsupported_hardware, mlx_tp4.fit);
    try t.expectEqual(rec.FitTier.unsupported_hardware, findById(list_tp4, "nemotron-3.5-super-vl").?.fit);

    const fnx_modelopt = [_]rec.Candidate{
        .{ .id = "flash-next-nvfp4", .title = "Qwen3.8 Flash Next NVFP4", .format = "NVFP4 + MTP", .repo = "example/flash-next-nvfp4", .weights_bytes = 78_705_274_060, .kv_bytes_per_token = 32 * KiB, .stream_fixed_bytes = 384 * MiB, .scratch_fixed_bytes = 2 * GiB, .supports_mtp = true, .rank_policy = .flashnext_cuda_tp, .backends = .{ .cuda = true }, .quality_score = 92 },
    };
    const r_tp4_tight = try rec.recommend(t.allocator, tp4_100g, .coding, &fnx_modelopt);
    defer t.allocator.free(r_tp4_tight);
    try t.expect(!r_tp4_tight[0].fits);
    try t.expectEqual(rec.FitTier.too_large, r_tp4_tight[0].fit);

    const tp4_132g: rec.HardwareProfile = .{ .name = "4x GB10 512G/132G avail", .backend = .cuda, .total_mem_bytes = 512 * GiB, .avail_mem_bytes = 132 * GiB, .bandwidth_gbps = 1092, .is_unified_memory = true, .sm_version = 121, .device_count = 4, .node_count = 4 };
    const r_tp4_fit = try rec.recommend(t.allocator, tp4_132g, .coding, &fnx_modelopt);
    defer t.allocator.free(r_tp4_fit);
    const fit4 = r_tp4_fit[0];
    try t.expect(fit4.fits);
    try t.expect(fit4.recommended_parallel >= 1 and fit4.recommended_parallel <= 4);
    const lb_tp4 = fit4.candidate.weights_bytes + flashNextCollectiveScratchLowerBound(4) + 4 * @as(u64, fit4.recommended_parallel) * flashNextFullHeadRankState(fit4.recommended_context);
    try t.expect(fit4.estimated_footprint_bytes >= lb_tp4);
    try t.expect(lb_tp4 <= fit4.usable_mem_bytes);

    const r_tp2_fit = try rec.recommend(t.allocator, tp2_hw, .coding, &fnx_modelopt);
    defer t.allocator.free(r_tp2_fit);
    const fit2 = r_tp2_fit[0];
    try t.expect(fit2.fits);
    try t.expectEqual(rec.DraftMode.mtp, fit2.recommended_drafts);
    const lb_tp2 = fit2.candidate.weights_bytes + flashNextCollectiveScratchLowerBound(2);
    try t.expect(fit2.estimated_footprint_bytes >= lb_tp2);

    const tp3_bad: rec.HardwareProfile = .{ .name = "3x GB10 384G", .backend = .cuda, .total_mem_bytes = 384 * GiB, .avail_mem_bytes = 340 * GiB, .bandwidth_gbps = 819, .is_unified_memory = true, .sm_version = 121, .device_count = 3, .node_count = 3 };
    const r_tp3 = try rec.recommend(t.allocator, tp3_bad, .coding, &fnx_modelopt);
    defer t.allocator.free(r_tp3);
    try t.expect(!r_tp3[0].fits);
    try t.expectEqual(rec.FitTier.unsupported_hardware, r_tp3[0].fit);
}

/// Independent Metal Flash Next 125B startup floor per rank (2 prompt planes + 21x states + selectors).
fn flashNextMetalRankFloor(ctx: u32) u64 {
    const c: u64 = ctx;
    const prompts: u64 = 2 * 4_400_765_252;
    const states: u64 = 36 * 21 * (3 * 10240 * 2 + 48 * 128 * 128 * 4);
    const sel_p: u64 = 8192 * (c / 4) * 4 + 8192 * 2051 * 4 + 4 * 8192 * 4 + 13 * 256 + 320;
    const sel_d: u64 = 16 * (c / 4) * 4 + 16 * 2051 * 4 + 4 * 64 + 13 * 256 + 320;
    return prompts + states + 2 * sel_p + sel_d + 2 * (16 * c + 16 * 2051 * 4 + 4096);
}

/// Independent HIP Flash Next 125B per-stream floor (base + 8 FP32 snapshots + target/MTP caches).
fn flashNextHipStreamFloor(ctx: u32, world: u64) u64 {
    const c: u64 = ctx;
    const kvh: u64 = @max(1, 2 / world);
    const lin_all: u64 = 9 * 36 * (3 * 10240 * 4 + 48 * 128 * 128 * 4);
    const target: u64 = world * 12 * (c * (2 * kvh * 256 * 2 + 128 * 2) + (c / 4 + 1) * 128 * 2);
    const mtp_r0: u64 = c * (2 * 2 * 256 * 2 + 128 * 2) + (c / 4 + 1) * 128 * 2;
    return lin_all + target + mtp_r0;
}

test "Flash Next Metal rejects 4-bit pair and charges all 4 prompt planes on 6-bit TP2" {
    const mac_480g: rec.HardwareProfile = .{ .name = "2x Mac 512G/480G", .backend = .metal, .total_mem_bytes = 512 * GiB, .avail_mem_bytes = 480 * GiB, .bandwidth_gbps = 2400, .is_unified_memory = true, .supports_metal4 = true, .device_count = 2, .node_count = 2 };
    const list_480 = try rec.recommendDefault(t.allocator, mac_480g, .coding);
    defer t.allocator.free(list_480);
    const fn4 = findById(list_480, "qwen3.8-flash-next-4bit").?;
    try t.expect(!fn4.fits);
    try t.expectEqual(rec.FitTier.unsupported_hardware, fn4.fit);

    const mac_163g: rec.HardwareProfile = .{ .name = "2x Mac 512G/163G", .backend = .metal, .total_mem_bytes = 512 * GiB, .avail_mem_bytes = 163 * GiB, .bandwidth_gbps = 2400, .is_unified_memory = true, .supports_metal4 = true, .device_count = 2, .node_count = 2 };
    const list_163 = try rec.recommendDefault(t.allocator, mac_163g, .coding);
    defer t.allocator.free(list_163);
    const fn6_163 = findById(list_163, "qwen3.8-flash-next-6bit").?;
    try t.expect(!fn6_163.fits);
    try t.expectEqual(rec.FitTier.too_large, fn6_163.fit);
    try t.expect(fn6_163.candidate.weights_bytes + 4 * @as(u64, 4_400_765_252) > fn6_163.usable_mem_bytes);

    const mac_184g: rec.HardwareProfile = .{ .name = "2x Mac 512G/184G", .backend = .metal, .total_mem_bytes = 512 * GiB, .avail_mem_bytes = 184 * GiB, .bandwidth_gbps = 2400, .is_unified_memory = true, .supports_metal4 = true, .device_count = 2, .node_count = 2 };
    const list_184 = try rec.recommendDefault(t.allocator, mac_184g, .coding);
    defer t.allocator.free(list_184);
    const fn6_184 = findById(list_184, "qwen3.8-flash-next-6bit").?;
    try t.expect(fn6_184.fits);
    try t.expectEqual(@as(u32, 1), fn6_184.recommended_parallel);
    const pair_kv: u64 = 2 * 13 * @as(u64, fn6_184.recommended_context) * 2368;
    const pair_floor = fn6_184.candidate.weights_bytes + 2 * flashNextMetalRankFloor(fn6_184.recommended_context) + pair_kv;
    try t.expect(fn6_184.estimated_footprint_bytes >= pair_floor);
    try t.expect(pair_floor <= fn6_184.usable_mem_bytes);
}

test "Flash Next HIP charges base cache plus eight FP32 rollback snapshots at TP1 and TP2" {
    const hip_192g: rec.HardwareProfile = .{ .name = "HIP 192G/144G", .backend = .hip, .total_mem_bytes = 192 * GiB, .avail_mem_bytes = 144 * GiB, .bandwidth_gbps = 1000, .is_unified_memory = false, .device_count = 1, .node_count = 1 };
    const list_h1 = try rec.recommendDefault(t.allocator, hip_192g, .coding);
    defer t.allocator.free(list_h1);
    const h1 = findById(list_h1, "qwen3.8-flash-next-4bit").?;
    try t.expect(h1.fits);
    try t.expect(h1.recommended_parallel >= 16 and h1.recommended_parallel <= 24);
    const lb_h1 = h1.candidate.weights_bytes + @as(u64, h1.recommended_parallel) * flashNextHipStreamFloor(h1.recommended_context, 1);
    try t.expect(h1.estimated_footprint_bytes >= lb_h1);
    try t.expect(lb_h1 <= h1.usable_mem_bytes);

    const hip_tp2: rec.HardwareProfile = .{ .name = "2x HIP 384G/128G", .backend = .hip, .total_mem_bytes = 384 * GiB, .avail_mem_bytes = 128 * GiB, .bandwidth_gbps = 2000, .is_unified_memory = false, .device_count = 2, .node_count = 2 };
    const list_h2 = try rec.recommendDefault(t.allocator, hip_tp2, .coding);
    defer t.allocator.free(list_h2);
    const h2 = findById(list_h2, "qwen3.8-flash-next-4bit").?;
    try t.expect(h2.fits);
    const lb_h2 = h2.candidate.weights_bytes + @as(u64, h2.recommended_parallel) * flashNextHipStreamFloor(h2.recommended_context, 2);
    try t.expect(h2.estimated_footprint_bytes >= lb_h2);
    try t.expect(lb_h2 <= h2.usable_mem_bytes);
}
