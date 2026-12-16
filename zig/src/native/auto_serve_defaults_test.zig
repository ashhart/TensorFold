//! Real-hardware scenario matrix and boundary tests for auto_serve_defaults.
const std = @import("std");
const d = @import("auto_serve_defaults.zig");
const t = std.testing;

const GiB = d.GiB;
const MiB = d.MiB;
const KiB = d.KiB;

fn m6MacMini24() d.HardwareProfile {
    return .{ .backend = .metal, .total_mem_bytes = 24 * GiB, .avail_mem_bytes = 20 * GiB, .bandwidth_gbps = 153, .is_unified_memory = true, .supports_metal4 = true };
}

fn m5Pro64() d.HardwareProfile {
    return .{ .backend = .metal, .total_mem_bytes = 64 * GiB, .avail_mem_bytes = 54 * GiB, .bandwidth_gbps = 307, .is_unified_memory = true, .supports_metal4 = true };
}

fn m5Max128() d.HardwareProfile {
    return .{ .backend = .metal, .total_mem_bytes = 128 * GiB, .avail_mem_bytes = 112 * GiB, .bandwidth_gbps = 614, .is_unified_memory = true, .supports_metal4 = true };
}

fn m5Ultra256() d.HardwareProfile {
    return .{ .backend = .metal, .total_mem_bytes = 256 * GiB, .avail_mem_bytes = 228 * GiB, .bandwidth_gbps = 1200, .is_unified_memory = true, .supports_metal4 = true };
}

fn gb10_128(tmpfs: bool) d.HardwareProfile {
    return .{ .backend = .cuda, .total_mem_bytes = 128 * GiB, .avail_mem_bytes = 116 * GiB, .bandwidth_gbps = 273, .is_unified_memory = true, .sm_version = 121, .spill_fs_is_tmpfs = tmpfs };
}

fn rtx5090_32() d.HardwareProfile {
    return .{ .backend = .cuda, .total_mem_bytes = 32 * GiB, .avail_mem_bytes = 31 * GiB, .bandwidth_gbps = 1792, .is_unified_memory = false, .sm_version = 120 };
}

fn radeonR9700_32() d.HardwareProfile {
    return .{ .backend = .hip, .total_mem_bytes = 32 * GiB, .avail_mem_bytes = 31 * GiB, .bandwidth_gbps = 640, .is_unified_memory = false };
}

fn cluster2xGb10() d.HardwareProfile {
    return .{ .backend = .cuda, .total_mem_bytes = 256 * GiB, .avail_mem_bytes = 232 * GiB, .bandwidth_gbps = 546, .is_unified_memory = true, .sm_version = 121, .device_count = 2 };
}

const nemotron30bMtp: d.ModelProfile = .{
    .weights_bytes = 18_527_064_363,
    .kv_bytes_per_token = 16 * KiB,
    .stream_fixed_bytes = 128 * MiB,
    .supports_mtp = true,
    .default_context = 32768,
    .max_context = 131072,
};

const qwen27bDflash: d.ModelProfile = .{
    .weights_bytes = 16_054_541_349,
    .kv_bytes_per_token = 32 * KiB,
    .supports_dflash2 = true,
    .drafter_bytes = 3_848_817_896,
    .default_context = 32768,
    .max_context = 131072,
};

const qwen2bSmall: d.ModelProfile = .{
    .weights_bytes = 1_722_271_785,
    .kv_bytes_per_token = 8 * KiB,
    .default_context = 32768,
    .max_context = 131072,
};

const flashNext4Bit: d.ModelProfile = .{
    .weights_bytes = 73 * GiB,
    .kv_bytes_per_token = 32 * KiB,
    .supports_mtp = true,
    .default_context = 32768,
    .max_context = 131072,
};

const glmPairModel: d.ModelProfile = .{
    .weights_bytes = 170 * GiB,
    .kv_bytes_per_token = 32 * KiB,
    .supports_mtp = true,
    .default_context = 32768,
    .max_context = 131072,
};

test "M5 Pro 64 GB auto-enables MTP without extra flags and scales concurrency past 16" {
    const p = d.plan(m5Pro64(), nemotron30bMtp, .{});
    try t.expect(p.fits);
    try t.expectEqual(d.ExactnessMode.bit_exact, p.exactness);
    try t.expectEqualStrings("bf16", p.kv_precision);
    try t.expectEqual(d.DraftMode.mtp, p.drafts);
    try t.expectEqual(@as(u32, 4), p.draft_steps);
    try t.expectEqual(d.ReasonCode.mtp_enabled_headroom, p.drafts_reason);
    try t.expect(p.parallel > 16);
    try t.expectEqual(@as(u32, 32768), p.context);
    try t.expect(p.prefill_chunk >= 512);
    try t.expectEqual(d.SpillMode.ssd, p.spill);
    try t.expect(p.spill_warning == null);
    try t.expect(p.prompt_cache_bytes >= 4 * GiB);
}

test "M5 Pro 64 GB auto-enables DFlash2 when drafter fits in headroom" {
    const p = d.plan(m5Pro64(), qwen27bDflash, .{});
    try t.expect(p.fits);
    try t.expectEqual(d.DraftMode.dflash2, p.drafts);
    try t.expectEqual(@as(u32, 8), p.draft_steps);
    try t.expectEqual(d.ReasonCode.dflash2_enabled_headroom, p.drafts_reason);
    try t.expect(p.parallel > 16);
    try t.expectEqual(d.SpillMode.ssd, p.spill);
}

test "M6 Mac mini 24 GB fits small models with high concurrency and rejects oversized checkpoints" {
    const small = d.plan(m6MacMini24(), qwen2bSmall, .{});
    try t.expect(small.fits);
    try t.expect(small.parallel >= 16);
    try t.expectEqual(@as(u32, 32768), small.context);
    try t.expect(small.prefill_chunk >= 512);
    try t.expectEqual(d.DraftMode.off, small.drafts);
    try t.expectEqual(d.ReasonCode.drafts_unsupported, small.drafts_reason);
    try t.expectEqual(d.SpillMode.ssd, small.spill);

    const too_big = d.plan(m6MacMini24(), flashNext4Bit, .{});
    try t.expect(!too_big.fits);
    try t.expectEqual(d.SpillMode.off, too_big.spill);
    try t.expectEqual(d.ReasonCode.spill_off_unfit, too_big.spill_reason);
}

test "M5 Max 128 GB and M5 Ultra 256 GB scale past 16 streams with wide prefill chunks" {
    const max_p = d.plan(m5Max128(), nemotron30bMtp, .{});
    try t.expect(max_p.fits);
    try t.expectEqual(d.DraftMode.mtp, max_p.drafts);
    try t.expectEqual(@as(u32, 64), max_p.parallel);
    try t.expectEqual(@as(u32, 1024), max_p.prefill_chunk);

    const ultra_p = d.plan(m5Ultra256(), nemotron30bMtp, .{});
    try t.expect(ultra_p.fits);
    try t.expectEqual(d.DraftMode.mtp, ultra_p.drafts);
    try t.expectEqual(@as(u32, 128), ultra_p.parallel);
    try t.expectEqual(@as(u32, 2048), ultra_p.prefill_chunk);

    const ultra_large = d.plan(m5Ultra256(), flashNext4Bit, .{});
    try t.expect(ultra_large.fits);
    try t.expectEqual(d.DraftMode.mtp, ultra_large.drafts);
    try t.expect(ultra_large.parallel >= 64);
    try t.expectEqual(@as(u32, 2048), ultra_large.prefill_chunk);
}

test "GB10 128 GB refuses tmpfs RAM-backed spill even when explicitly requested" {
    const trapped = d.plan(gb10_128(true), nemotron30bMtp, .{});
    try t.expect(trapped.fits);
    try t.expectEqual(d.DraftMode.mtp, trapped.drafts);
    try t.expect(trapped.parallel > 16);
    try t.expectEqual(@as(u32, 1024), trapped.prefill_chunk);
    try t.expectEqual(d.SpillMode.off, trapped.spill);
    try t.expectEqual(d.SpillRisk.tmpfs_ram_backed, trapped.spill_risk);
    try t.expectEqual(d.ReasonCode.spill_refused_tmpfs, trapped.spill_reason);
    try t.expect(trapped.spill_warning != null);
    try t.expect(std.mem.indexOf(u8, trapped.spill_warning.?, "tmpfs") != null);

    const forced = d.plan(gb10_128(true), nemotron30bMtp, .{ .explicit_spill = .ssd });
    try t.expectEqual(d.SpillMode.off, forced.spill);
    try t.expectEqual(d.SpillRisk.tmpfs_ram_backed, forced.spill_risk);

    const local_ssd = d.plan(gb10_128(false), nemotron30bMtp, .{});
    try t.expectEqual(d.SpillMode.ssd, local_ssd.spill);
    try t.expectEqual(d.SpillRisk.none, local_ssd.spill_risk);
    try t.expect(local_ssd.spill_warning == null);
}

test "slow or network spill disk disables auto spill with warning and warns on override" {
    var hw = m5Max128();
    hw.spill_disk_is_slow = true;
    const auto_p = d.plan(hw, nemotron30bMtp, .{});
    try t.expectEqual(d.SpillMode.off, auto_p.spill);
    try t.expectEqual(d.SpillRisk.slow_disk, auto_p.spill_risk);
    try t.expectEqual(d.ReasonCode.spill_off_slow_disk, auto_p.spill_reason);
    try t.expect(auto_p.spill_warning != null);

    const forced = d.plan(hw, nemotron30bMtp, .{ .explicit_spill = .ssd });
    try t.expectEqual(d.SpillMode.ssd, forced.spill);
    try t.expectEqual(d.DecisionOrigin.user_override, forced.spill_origin);
    try t.expectEqual(d.SpillRisk.slow_disk, forced.spill_risk);
    try t.expect(forced.spill_warning != null);
}

test "RTX 5090 32 GB and Radeon R9700 32 GB get fast prefill chunks and concurrent streams" {
    const nv = d.plan(rtx5090_32(), nemotron30bMtp, .{});
    try t.expect(nv.fits);
    try t.expectEqual(d.DraftMode.mtp, nv.drafts);
    try t.expect(nv.parallel >= 8);
    try t.expect(nv.prefill_chunk >= 1024);
    try t.expectEqual(d.SpillMode.ssd, nv.spill);

    const nv_small = d.plan(rtx5090_32(), qwen2bSmall, .{});
    try t.expect(nv_small.fits);
    try t.expect(nv_small.parallel >= 32);
    try t.expectEqual(@as(u32, 2048), nv_small.prefill_chunk);

    const amd = d.plan(radeonR9700_32(), nemotron30bMtp, .{});
    try t.expect(amd.fits);
    try t.expectEqual(d.DraftMode.mtp, amd.drafts);
    try t.expect(amd.parallel >= 8);
    try t.expectEqual(@as(u32, 1024), amd.prefill_chunk);
    try t.expectEqual(d.SpillMode.ssd, amd.spill);
}

test "2xGB10 cluster serves large multi-node checkpoints with MTP and high concurrency" {
    const p = d.plan(cluster2xGb10(), glmPairModel, .{});
    try t.expect(p.fits);
    try t.expectEqual(d.DraftMode.mtp, p.drafts);
    try t.expect(p.parallel >= 16);
    try t.expectEqual(@as(u32, 1024), p.prefill_chunk);
    try t.expectEqual(d.SpillMode.ssd, p.spill);

    const medium = d.plan(cluster2xGb10(), nemotron30bMtp, .{});
    try t.expect(medium.fits);
    try t.expectEqual(@as(u32, 128), medium.parallel);
}

test "tight-memory fallback disables drafting cleanly and scales context to fit" {
    const tight_dflash: d.ModelProfile = .{
        .weights_bytes = 17 * GiB,
        .kv_bytes_per_token = 64 * KiB,
        .supports_dflash2 = true,
        .drafter_bytes = 4 * GiB,
        .default_context = 32768,
        .min_context = 2048,
    };
    const p = d.plan(m6MacMini24(), tight_dflash, .{});
    try t.expect(p.fits);
    try t.expectEqual(d.DraftMode.off, p.drafts);
    try t.expectEqual(d.ReasonCode.drafts_off_tight_memory, p.drafts_reason);
    try t.expect(std.mem.indexOf(u8, p.drafts_explanation, "tight") != null);
    try t.expect(p.context < 32768 and p.context >= 2048);
    try t.expectEqual(d.ReasonCode.context_scaled_to_fit, p.context_reason);
    try t.expectEqual(@as(u32, 1), p.parallel);
    try t.expectEqual(d.ExactnessMode.bit_exact, p.exactness);
    try t.expect(p.prefill_chunk >= 256);
}

test "CPU backend disables GPU drafting, keeps safe prefill chunks, and refuses disk spill" {
    const cpu_hw: d.HardwareProfile = .{ .backend = .cpu, .total_mem_bytes = 64 * GiB, .avail_mem_bytes = 48 * GiB };
    const p = d.plan(cpu_hw, qwen2bSmall, .{});
    try t.expect(p.fits);
    try t.expectEqual(d.DraftMode.off, p.drafts);
    try t.expect(p.prefill_chunk <= 256);
    try t.expectEqual(d.ReasonCode.prefill_cpu_safe, p.prefill_chunk_reason);
    try t.expectEqual(d.SpillMode.off, p.spill);
    try t.expectEqual(d.SpillRisk.unsupported_backend, p.spill_risk);
    try t.expectEqual(d.ReasonCode.spill_unsupported_backend, p.spill_reason);

    const p_mtp = d.plan(cpu_hw, nemotron30bMtp, .{});
    try t.expectEqual(d.ReasonCode.drafts_off_cpu_backend, p_mtp.drafts_reason);
    try t.expectEqual(d.SpillMode.off, p_mtp.spill);

    const forced_spill = d.plan(cpu_hw, qwen2bSmall, .{ .explicit_spill = .ssd });
    try t.expect(!forced_spill.fits);
    try t.expectEqual(d.SpillMode.off, forced_spill.spill);
    try t.expectEqual(d.SpillRisk.unsupported_backend, forced_spill.spill_risk);
    try t.expect(forced_spill.spill_warning != null);
}

test "explicit user overrides are never silently altered or shrunk" {
    const overrides: d.UserOverrides = .{
        .explicit_parallel = 1,
        .explicit_context = 65536,
        .explicit_drafts = .off,
        .explicit_prefill_chunk = 256,
        .explicit_spill = .off,
    };
    const p = d.plan(m5Max128(), nemotron30bMtp, overrides);
    try t.expect(p.fits);
    try t.expectEqual(@as(u32, 1), p.parallel);
    try t.expectEqual(@as(u32, 65536), p.context);
    try t.expectEqual(d.DraftMode.off, p.drafts);
    try t.expectEqual(@as(u32, 256), p.prefill_chunk);
    try t.expectEqual(d.SpillMode.off, p.spill);
    try t.expectEqual(d.DecisionOrigin.user_override, p.parallel_origin);
    try t.expectEqual(d.DecisionOrigin.user_override, p.context_origin);
    try t.expectEqual(d.DecisionOrigin.user_override, p.drafts_origin);
    try t.expectEqual(d.DecisionOrigin.user_override, p.prefill_chunk_origin);
    try t.expectEqual(d.DecisionOrigin.user_override, p.spill_origin);

    const trained = d.plan(m5Max128(), nemotron30bMtp, .{ .explicit_context = 0 });
    try t.expectEqual(@as(u32, 131072), trained.context);

    const over = d.plan(m6MacMini24(), qwen2bSmall, .{ .explicit_parallel = 4096 });
    try t.expect(!over.fits);
    try t.expectEqual(@as(u32, 4096), over.parallel);
    try t.expectEqual(d.DecisionOrigin.user_override, over.parallel_origin);
}

test "zero-overflow saturated arithmetic handles extreme u64 inputs and zeros safely" {
    const max = std.math.maxInt(u64);
    try t.expectEqual(max, d.mulSat(max, 2));
    try t.expectEqual(max, d.addSat(max, 1));
    try t.expect(d.pctOf(max, 70) < max and d.pctOf(max, 70) > max / 2);

    const zero_hw: d.HardwareProfile = .{ .backend = .cuda, .total_mem_bytes = 0, .avail_mem_bytes = 0, .device_count = 0 };
    const zp = d.plan(zero_hw, nemotron30bMtp, .{});
    try t.expect(!zp.fits);

    const huge_hw: d.HardwareProfile = .{ .backend = .cuda, .total_mem_bytes = max, .avail_mem_bytes = max, .device_count = 8 };
    const huge_model: d.ModelProfile = .{ .weights_bytes = max, .kv_bytes_per_token = max, .stream_fixed_bytes = max, .supports_mtp = true, .drafter_bytes = max };
    const hp = d.plan(huge_hw, huge_model, .{});
    try t.expect(!hp.fits);

    const zero_kv: d.ModelProfile = .{ .weights_bytes = 2 * GiB, .kv_bytes_per_token = 0, .stream_fixed_bytes = 0 };
    const zkv = d.plan(rtx5090_32(), zero_kv, .{});
    try t.expect(zkv.fits);
    try t.expectEqual(@as(u32, 64), zkv.parallel);
}

test "summary line, explanation, and JSON output are deterministic and parseable" {
    const p = d.plan(m5Pro64(), nemotron30bMtp, .{ .explicit_parallel = 24, .explicit_prefill_chunk = 512 });
    var sum_out: std.Io.Writer.Allocating = .init(t.allocator);
    defer sum_out.deinit();
    try d.formatSummary(p, &sum_out.writer);
    try t.expectEqualStrings("auto: parallel=24, context=32768, drafts=mtp, prefill_chunk=512, spill=ssd", sum_out.written());

    var exp_out: std.Io.Writer.Allocating = .init(t.allocator);
    defer exp_out.deinit();
    try d.formatExplain(p, &exp_out.writer);
    try t.expect(std.mem.indexOf(u8, exp_out.written(), "exactness: bit_exact (kv=bf16)") != null);
    try t.expect(std.mem.indexOf(u8, exp_out.written(), "mtp enabled") != null);

    const json_bytes = try d.toJsonAlloc(t.allocator, p);
    defer t.allocator.free(json_bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json_bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try t.expectEqual(@as(i64, 1), root.get("schema").?.integer);
    try t.expect(root.get("fits").?.bool);
    try t.expectEqualStrings("bit_exact", root.get("exactness").?.string);
    try t.expectEqualStrings("bf16", root.get("kv_precision").?.string);
    try t.expectEqualStrings(sum_out.written(), root.get("summary").?.string);
    const settings = root.get("settings").?.object;
    try t.expectEqual(@as(i64, 24), settings.get("parallel").?.integer);
    try t.expectEqual(@as(i64, 32768), settings.get("context").?.integer);
    try t.expectEqualStrings("mtp", settings.get("drafts").?.string);
    try t.expectEqual(@as(i64, 512), settings.get("prefill_chunk").?.integer);
    try t.expectEqualStrings("ssd", settings.get("spill").?.string);
}

test "MI300X 192 GB HIP and Vulkan GPU profiles choose high-throughput non-16 prefill chunks" {
    const mi300x: d.HardwareProfile = .{ .backend = .hip, .total_mem_bytes = 192 * GiB, .avail_mem_bytes = 188 * GiB, .bandwidth_gbps = 5300, .is_unified_memory = false };
    const p = d.plan(mi300x, flashNext4Bit, .{});
    try t.expect(p.fits);
    try t.expectEqual(d.DraftMode.mtp, p.drafts);
    try t.expect(p.parallel >= 64);
    try t.expectEqual(@as(u32, 2048), p.prefill_chunk);
    try t.expectEqual(d.SpillMode.ssd, p.spill);

    const vk: d.HardwareProfile = .{ .backend = .vulkan, .total_mem_bytes = 24 * GiB, .avail_mem_bytes = 22 * GiB, .bandwidth_gbps = 480, .is_unified_memory = false };
    const vp = d.plan(vk, qwen2bSmall, .{});
    try t.expect(vp.fits);
    try t.expectEqual(@as(u32, 1), vp.parallel);
    try t.expectEqual(@as(u32, 7168), vp.context);
    try t.expectEqual(@as(u32, 512), vp.prefill_chunk);
    try t.expectEqual(@as(u64, 0), vp.prompt_cache_bytes);
    try t.expectEqual(d.SpillMode.off, vp.spill);
    try t.expectEqual(d.SpillRisk.unsupported_backend, vp.spill_risk);

    const vk_over_par = d.plan(vk, qwen2bSmall, .{ .explicit_parallel = 2 });
    try t.expect(!vk_over_par.fits);
    try t.expectEqual(@as(u32, 2), vk_over_par.parallel);

    const vk_over_ctx = d.plan(vk, qwen2bSmall, .{ .explicit_context = 8192 });
    try t.expect(!vk_over_ctx.fits);
    try t.expectEqual(@as(u32, 8192), vk_over_ctx.context);

    const vk_zero_ctx = d.plan(vk, qwen2bSmall, .{ .explicit_context = 0 });
    try t.expect(vk_zero_ctx.fits);
    try t.expectEqual(@as(u32, 7168), vk_zero_ctx.context);

    const vk_draft = d.plan(vk, nemotron30bMtp, .{ .explicit_drafts = .mtp });
    try t.expect(!vk_draft.fits);
    try t.expectEqual(d.DraftMode.mtp, vk_draft.drafts);

    const vk_spill = d.plan(vk, qwen2bSmall, .{ .explicit_spill = .ssd });
    try t.expect(!vk_spill.fits);
    try t.expectEqual(d.SpillRisk.unsupported_backend, vk_spill.spill_risk);
}

test "explicit parallel budgets drafting and omitted context before failing feasibility" {
    const hw: d.HardwareProfile = .{ .backend = .cuda, .total_mem_bytes = 64 * GiB, .avail_mem_bytes = 32 * GiB, .bandwidth_gbps = 1000 };
    const model: d.ModelProfile = .{ .weights_bytes = 24 * GiB, .kv_bytes_per_token = 32 * KiB, .supports_dflash2 = true, .drafter_bytes = 3 * GiB, .default_context = 32768 };

    const p4 = d.plan(hw, model, .{ .explicit_parallel = 4 });
    try t.expect(p4.fits);
    try t.expectEqual(@as(u64, 30 * GiB), p4.usable_mem_bytes);
    try t.expectEqual(@as(u32, 4), p4.parallel);
    try t.expectEqual(@as(u32, 32768), p4.context);
    try t.expectEqual(d.DraftMode.off, p4.drafts);
    try t.expectEqual(d.ReasonCode.drafts_off_tight_memory, p4.drafts_reason);
    try t.expect(p4.estimated_footprint_bytes <= p4.usable_mem_bytes);

    const p8_auto_ctx = d.plan(hw, model, .{ .explicit_parallel = 8 });
    try t.expect(p8_auto_ctx.fits);
    try t.expectEqual(@as(u32, 8), p8_auto_ctx.parallel);
    try t.expectEqual(d.DraftMode.off, p8_auto_ctx.drafts);
    try t.expectEqual(d.ReasonCode.context_scaled_to_fit, p8_auto_ctx.context_reason);
    try t.expect(p8_auto_ctx.context >= 2048 and p8_auto_ctx.context < 32768);
    try t.expect(p8_auto_ctx.estimated_footprint_bytes <= p8_auto_ctx.usable_mem_bytes);

    const p8_fixed_ctx = d.plan(hw, model, .{ .explicit_parallel = 8, .explicit_context = 32768 });
    try t.expect(!p8_fixed_ctx.fits);
    try t.expectEqual(@as(u32, 8), p8_fixed_ctx.parallel);
    try t.expectEqual(@as(u32, 32768), p8_fixed_ctx.context);

    const p4_forced_draft = d.plan(hw, model, .{ .explicit_parallel = 4, .explicit_drafts = .dflash2 });
    try t.expect(p4_forced_draft.fits);
    try t.expectEqual(d.DraftMode.dflash2, p4_forced_draft.drafts);
    try t.expect(p4_forced_draft.context < 32768 and p4_forced_draft.context >= 2048);

    const p4_all_fixed = d.plan(hw, model, .{ .explicit_parallel = 4, .explicit_drafts = .dflash2, .explicit_context = 32768 });
    try t.expect(!p4_all_fixed.fits);
    try t.expectEqual(d.DraftMode.dflash2, p4_all_fixed.drafts);
}

test "automatic context, minimum window, and drafting respect max_context below default_context" {
    const hw: d.HardwareProfile = .{ .backend = .cuda, .total_mem_bytes = 64 * GiB, .avail_mem_bytes = 32 * GiB, .bandwidth_gbps = 1000 };
    const capped: d.ModelProfile = .{ .weights_bytes = 2 * GiB, .kv_bytes_per_token = 8 * KiB, .default_context = 32768, .max_context = 8192 };
    const p = d.plan(hw, capped, .{});
    try t.expect(p.fits);
    try t.expectEqual(@as(u32, 8192), p.context);
    try t.expectEqual(d.ReasonCode.default_context_fits, p.context_reason);

    const tiny_max: d.ModelProfile = .{ .weights_bytes = 2 * GiB, .kv_bytes_per_token = 8 * KiB, .default_context = 32768, .max_context = 1024, .min_context = 2048 };
    const pt = d.plan(hw, tiny_max, .{});
    try t.expect(pt.fits);
    try t.expectEqual(@as(u32, 1024), pt.context);

    const draft_bounded: d.ModelProfile = .{ .weights_bytes = 25 * GiB, .kv_bytes_per_token = 128 * KiB, .supports_dflash2 = true, .drafter_bytes = 3 * GiB, .default_context = 32768, .max_context = 4096 };
    const pd = d.plan(hw, draft_bounded, .{});
    try t.expect(pd.fits);
    try t.expectEqual(@as(u32, 4096), pd.context);
    try t.expectEqual(d.DraftMode.dflash2, pd.drafts);

    const over_max = d.plan(hw, capped, .{ .explicit_context = 16384 });
    try t.expect(!over_max.fits);
    try t.expectEqual(@as(u32, 16384), over_max.context);
}
