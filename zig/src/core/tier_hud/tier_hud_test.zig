//! Host unit tests for split TTFT telemetry, 3-tier residency aggregation, and JSON/HUD formatters.
const std = @import("std");
const hud = @import("root.zig");

fn isPositiveZero(v: f64) bool {
    return @as(u64, @bitCast(v)) == 0;
}

fn canonicalSnapshot() hud.HudSnapshot {
    const breakdown = hud.computeBreakdown(.{
        .queue_wait_ns = 1_500_000,
        .cache_restore_ns = 14_100_000,
        .prefill_compute_ns = 46_800_000,
        .first_decode_ns = 0,
        .cached_tokens = 255_488,
        .computed_tokens = 512,
    });
    return .{
        .tick = 42,
        .model = "qwen3.5-35b",
        .quant_format = "TFQ",
        .ttft = breakdown,
        .residency = .{
            .vram_used_bytes = 30_494_267_802,
            .vram_cap_bytes = 34_359_738_368,
            .ram_used_bytes = 12_884_901_888,
            .ram_cap_bytes = 68_719_476_736,
            .nvme_used_bytes = 0,
            .nvme_cap_bytes = 1_099_511_627_776,
            .vram_hits = 1_200,
            .ram_hits = 45,
            .nvme_hits = 0,
            .decode_tok_s = 342.1,
            .spec_accept_ratio = 0.875,
            .exactness = .bit_exact_default,
        },
    };
}

test "split TTFT breakdown math and dominant phase selection" {
    const b = hud.computeBreakdown(.{
        .queue_wait_ns = 1_500_000,
        .cache_restore_ns = 14_100_000,
        .prefill_compute_ns = 46_800_000,
        .first_decode_ns = 0,
        .cached_tokens = 255_488,
        .computed_tokens = 512,
    });
    try std.testing.expectEqual(@as(u64, 62_400_000), b.total_ttft_ns);
    try std.testing.expect(!b.total_ttft_saturated);
    try std.testing.expectEqual(@as(u64, 256_000), b.total_tokens);
    try std.testing.expectApproxEqAbs(@as(f64, 62.4), b.totalTtftMs(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), b.queueWaitMs(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 14.1), b.cacheRestoreMs(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 46.8), b.prefillComputeMs(), 1e-9);
    try std.testing.expect(isPositiveZero(b.firstDecodeMs()));
    try std.testing.expectApproxEqAbs(@as(f64, 99.8), b.cache_hit_pct, 1e-9);
    try std.testing.expectApproxEqRel(@as(f64, 256_000.0 / 0.0624), b.effective_prefill_tok_s, 1e-9);
    try std.testing.expectApproxEqRel(@as(f64, 512.0 / 0.0468), b.compute_prefill_tok_s, 1e-9);
    try std.testing.expectEqual(hud.DominantPhase.prefill_compute, b.dominant_phase);

    const nvme_restore = hud.computeBreakdown(.{
        .queue_wait_ns = 500_000,
        .cache_restore_ns = 85_000_000,
        .prefill_compute_ns = 12_000_000,
        .first_decode_ns = 2_500_000,
        .cached_tokens = 523_776,
        .computed_tokens = 512,
    });
    try std.testing.expectEqual(hud.DominantPhase.cache_restore, nvme_restore.dominant_phase);
    try std.testing.expectEqualStrings("cache_restore", nvme_restore.dominant_phase.label());

    const queue_dom = hud.computeBreakdown(.{
        .queue_wait_ns = 40_000_000,
        .cache_restore_ns = 5_000_000,
        .prefill_compute_ns = 10_000_000,
        .first_decode_ns = 1_000_000,
    });
    try std.testing.expectEqual(hud.DominantPhase.queue, queue_dom.dominant_phase);

    const decode_dom = hud.computeBreakdown(.{
        .queue_wait_ns = 100,
        .cache_restore_ns = 200,
        .prefill_compute_ns = 300,
        .first_decode_ns = 400,
    });
    try std.testing.expectEqual(hud.DominantPhase.first_decode, decode_dom.dominant_phase);

    const tied = hud.computeBreakdown(.{
        .queue_wait_ns = 1_000,
        .cache_restore_ns = 1_000,
        .prefill_compute_ns = 1_000,
        .first_decode_ns = 1_000,
    });
    try std.testing.expectEqual(hud.DominantPhase.queue, tied.dominant_phase);
}

test "overflow-safe u64 arithmetic and zero-duration NaN/Inf immunity" {
    const empty = hud.computeBreakdown(.{});
    try std.testing.expectEqual(@as(u64, 0), empty.total_ttft_ns);
    try std.testing.expect(!empty.total_ttft_saturated);
    try std.testing.expect(isPositiveZero(empty.totalTtftMs()));
    try std.testing.expect(isPositiveZero(empty.cache_hit_pct));
    try std.testing.expect(isPositiveZero(empty.effective_prefill_tok_s));
    try std.testing.expect(isPositiveZero(empty.compute_prefill_tok_s));

    const zero_dur_nonzero_toks = hud.computeBreakdown(.{
        .cached_tokens = 100_000,
        .computed_tokens = 256,
    });
    try std.testing.expect(std.math.isFinite(zero_dur_nonzero_toks.effective_prefill_tok_s));
    try std.testing.expect(isPositiveZero(zero_dur_nonzero_toks.effective_prefill_tok_s));
    try std.testing.expect(isPositiveZero(zero_dur_nonzero_toks.compute_prefill_tok_s));

    const max_u64 = std.math.maxInt(u64);
    const sat = hud.computeBreakdown(.{
        .queue_wait_ns = max_u64,
        .cache_restore_ns = max_u64,
        .prefill_compute_ns = max_u64,
        .first_decode_ns = max_u64,
        .cached_tokens = max_u64,
        .computed_tokens = max_u64,
    });
    try std.testing.expectEqual(4 * @as(u128, max_u64), sat.total_ttft_ns);
    try std.testing.expect(!sat.total_ttft_saturated);
    try std.testing.expectEqual(max_u64, sat.total_tokens);
    try std.testing.expect(sat.total_tokens_saturated);
    try std.testing.expect(std.math.isFinite(sat.totalTtftMs()));
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), sat.cache_hit_pct, 1e-9);
    try std.testing.expectApproxEqRel(@as(f64, 500_000_000.0), sat.effective_prefill_tok_s, 1e-6);
    try std.testing.expectApproxEqRel(@as(f64, 1_000_000_000.0), sat.compute_prefill_tok_s, 1e-6);

    const extreme_rate = hud.computeBreakdown(.{
        .prefill_compute_ns = 1,
        .cached_tokens = max_u64,
        .computed_tokens = 1,
    });
    try std.testing.expect(std.math.isFinite(extreme_rate.effective_prefill_tok_s));
    try std.testing.expect(extreme_rate.effective_prefill_tok_s > 0.0);

    try std.testing.expect(isPositiveZero(hud.sanitizeFiniteNonNeg(-0.0)));
    try std.testing.expect(isPositiveZero(hud.sanitizeFiniteNonNeg(-42.5)));
    try std.testing.expect(isPositiveZero(hud.sanitizeFiniteNonNeg(std.math.nan(f64))));
    try std.testing.expect(isPositiveZero(hud.sanitizeFiniteNonNeg(std.math.inf(f64))));
    try std.testing.expect(isPositiveZero(hud.sanitizeFiniteNonNeg(-std.math.inf(f64))));

    var acc = hud.TtftAccumulator{};
    try std.testing.expect(isPositiveZero(acc.meanTotalTtftMs()));
    try std.testing.expect(isPositiveZero(acc.cumulativeCacheHitPct()));
    _ = acc.record(.{ .cache_restore_ns = 10_000_000, .cached_tokens = 900, .computed_tokens = 100 });
    _ = acc.record(.{ .prefill_compute_ns = 30_000_000, .cached_tokens = 100, .computed_tokens = 900 });
    try std.testing.expectEqual(@as(u64, 2), acc.sample_count);
    try std.testing.expectEqual(@as(u64, 10_000_000), acc.min_total_ttft_ns);
    try std.testing.expectEqual(@as(u64, 30_000_000), acc.max_total_ttft_ns);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), acc.meanTotalTtftMs(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), acc.cumulativeCacheHitPct(), 1e-9);
    try std.testing.expectEqual(@as(u64, 1), acc.dominantCount(.cache_restore));
    try std.testing.expectEqual(@as(u64, 1), acc.dominantCount(.prefill_compute));
}

test "3-tier residency calculations, ratio sanitization, and exactness prefix validation" {
    const empty_res = hud.ResidencySnapshot{};
    try std.testing.expect(isPositiveZero(empty_res.vramUsagePct()));
    try std.testing.expect(isPositiveZero(empty_res.ramUsagePct()));
    try std.testing.expect(isPositiveZero(empty_res.nvmeUsagePct()));
    try std.testing.expect(isPositiveZero(empty_res.vramHitPct()));
    try std.testing.expect(isPositiveZero(empty_res.ramHitPct()));
    try std.testing.expect(isPositiveZero(empty_res.nvmeHitPct()));

    const max_u64 = std.math.maxInt(u64);
    const extreme = (hud.ResidencySnapshot{
        .vram_used_bytes = 40_000_000_000,
        .vram_cap_bytes = 32_000_000_000,
        .vram_hits = max_u64,
        .ram_hits = max_u64,
        .nvme_hits = max_u64,
        .decode_tok_s = std.math.nan(f64),
        .spec_accept_ratio = 2.5,
        .exactness = try hud.ExactnessStatus.optInGuarded("DeAdBeEf"),
    }).sanitized();
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), extreme.vramUsagePct(), 1e-9);
    try std.testing.expectApproxEqRel(@as(f64, 100.0 / 3.0), extreme.vramHitPct(), 1e-9);
    try std.testing.expectApproxEqRel(@as(f64, 100.0 / 3.0), extreme.ramHitPct(), 1e-9);
    try std.testing.expectApproxEqRel(@as(f64, 100.0 / 3.0), extreme.nvmeHitPct(), 1e-9);
    try std.testing.expect(isPositiveZero(extreme.decode_tok_s));
    try std.testing.expectEqual(@as(f64, 1.0), extreme.spec_accept_ratio);
    try std.testing.expectEqualStrings("deadbeef", extreme.exactness.profilePrefixSlice().?);

    try std.testing.expect(isPositiveZero(hud.specAcceptRatioFromCounts(0, 0)));
    try std.testing.expect(isPositiveZero(hud.specAcceptRatioFromCounts(0, 16)));
    try std.testing.expectEqual(@as(f64, 1.0), hud.specAcceptRatioFromCounts(9, 8));
    try std.testing.expectApproxEqAbs(@as(f64, 0.875), hud.specAcceptRatioFromCounts(7, 8), 1e-9);

    const opt_null = try hud.ExactnessStatus.optInGuarded(null);
    try std.testing.expectEqual(@as(?[]const u8, null), opt_null.profilePrefixSlice());
    try std.testing.expectEqualStrings("opt_in_guarded", opt_null.statusLabel());
    try std.testing.expect(opt_null.hasValidProfilePrefix());

    try std.testing.expectError(error.InvalidProfilePrefix, hud.parseProfilePrefix(""));
    try std.testing.expectError(error.InvalidProfilePrefix, hud.parseProfilePrefix("1234567"));
    try std.testing.expectError(error.InvalidProfilePrefix, hud.parseProfilePrefix("123456789"));
    try std.testing.expectError(error.InvalidProfilePrefix, hud.parseProfilePrefix("1234567g"));
    try std.testing.expectError(error.InvalidProfilePrefix, hud.parseProfilePrefix("a1b2\n3d4"));
}

test "zero-allocation per-tick telemetry aggregator steady-state loop" {
    var agg = hud.HudAggregator.init(.bit_exact_default);
    agg.setModel("qwen3.5-35b-tfq4");
    agg.setQuantFormat("TFQ");

    var json_buf: [2048]u8 = undefined;
    var term_buf: [256]u8 = undefined;
    var tick: u64 = 0;
    while (tick < 10_000) : (tick += 1) {
        _ = agg.recordTtft(.{
            .queue_wait_ns = 1_000_000 + (tick % 500_000),
            .cache_restore_ns = 10_000_000,
            .prefill_compute_ns = 40_000_000,
            .first_decode_ns = 0,
            .cached_tokens = 255_000,
            .computed_tokens = 1_000,
        });
        agg.recordResidencyTick(.{
            .vram_used_bytes = 24 * 1024 * 1024 * 1024,
            .vram_cap_bytes = 32 * 1024 * 1024 * 1024,
            .ram_used_bytes = 8 * 1024 * 1024 * 1024,
            .ram_cap_bytes = 64 * 1024 * 1024 * 1024,
            .nvme_used_bytes = 0,
            .nvme_cap_bytes = 512 * 1024 * 1024 * 1024,
            .decode_tok_s = 300.0 + @as(f64, @floatFromInt(tick % 50)),
            .spec_accept_ratio = 0.8,
            .exactness = .bit_exact_default,
        });
        agg.recordTierHits(10, 2, 0);
        const snap = agg.snapshot();
        const json = try hud.formatJsonBuf(&json_buf, snap);
        const strip = try hud.formatTerminalBuf(&term_buf, snap);
        try std.testing.expect(json.len > 100);
        try std.testing.expect(strip.len > 40);
    }
    try std.testing.expectEqual(@as(u64, 10_000), agg.ticks);
    try std.testing.expectEqual(@as(u64, 10_000), agg.ttft_acc.sample_count);

    var long_model: [200]u8 = undefined;
    @memset(&long_model, 'm');
    agg.setModel(&long_model);
    try std.testing.expectEqual(hud.residency.max_model_bytes, agg.modelSlice().len);
    agg.setQuantFormat("TFQ-LONG-FORMAT-EXCEEDS-LIMIT");
    try std.testing.expectEqual(hud.residency.max_quant_format_bytes, agg.quantFormatSlice().len);
}

test "compact single-line terminal status strip matches canonical contract" {
    var buf: [256]u8 = undefined;
    const snap = canonicalSnapshot();
    const line = try hud.formatTerminalBuf(&buf, snap);
    try std.testing.expectEqualStrings(
        "TTFT 62.4ms (restore 14.1ms / attn 46.8ms / q 1.5ms) | 99.8% hit | 342.1 tok/s | VRAM 28.4G RAM 12.0G NVMe 0.0G | exact",
        line,
    );
    try std.testing.expectEqual(@as(?usize, null), std.mem.indexOfAny(u8, line, "\r\n"));

    var with_dec = snap;
    with_dec.ttft = hud.computeBreakdown(.{
        .queue_wait_ns = 1_500_000,
        .cache_restore_ns = 14_100_000,
        .prefill_compute_ns = 46_800_000,
        .first_decode_ns = 2_500_000,
        .cached_tokens = 255_488,
        .computed_tokens = 512,
    });
    with_dec.residency.exactness = try hud.ExactnessStatus.optInGuarded("a1b2c3d4");
    const line_dec = try hud.formatTerminalBufOpts(&buf, with_dec, .{
        .include_first_decode_when_nonzero = true,
        .include_spec_ratio = true,
    });
    try std.testing.expectEqualStrings(
        "TTFT 64.9ms (restore 14.1ms / attn 46.8ms / q 1.5ms / dec 2.5ms) | 99.8% hit | 342.1 tok/s | spec 87.5% | VRAM 28.4G RAM 12.0G NVMe 0.0G | opt-in:a1b2c3d4",
        line_dec,
    );

    var opt_no_prefix = snap;
    opt_no_prefix.residency.exactness = .{ .opt_in_guarded = null };
    const line_opt = try hud.formatTerminalBuf(&buf, opt_no_prefix);
    try std.testing.expect(std.mem.endsWith(u8, line_opt, " | opt-in"));

    var bad_raw_prefix = snap;
    bad_raw_prefix.residency.exactness = .{ .opt_in_guarded = .{ '\n', '\r', '"', '\\', 0, 1, 2, 3 } };
    const line_safe = try hud.formatTerminalBuf(&buf, bad_raw_prefix);
    try std.testing.expect(std.mem.endsWith(u8, line_safe, " | opt-in"));
    try std.testing.expectEqual(@as(?usize, null), std.mem.indexOfAny(u8, line_safe, "\r\n"));
}

test "deterministic JSON key order, RFC 8259 escaping, and std.json round-trip" {
    const a = std.testing.allocator;
    const snap = canonicalSnapshot();
    const json1 = try hud.formatJsonAlloc(a, snap);
    defer a.free(json1);
    const json2 = try hud.formatJsonAlloc(a, snap);
    defer a.free(json2);
    try std.testing.expectEqualStrings(json1, json2);

    const k_schema = std.mem.indexOf(u8, json1, "\"schema_version\":").?;
    const k_tick = std.mem.indexOf(u8, json1, "\"tick\":").?;
    const k_model = std.mem.indexOf(u8, json1, "\"model\":").?;
    const k_quant = std.mem.indexOf(u8, json1, "\"quant_format\":").?;
    const k_ttft = std.mem.indexOf(u8, json1, "\"ttft\":").?;
    const k_res = std.mem.indexOf(u8, json1, "\"residency\":").?;
    const k_dec = std.mem.indexOf(u8, json1, "\"decode\":").?;
    const k_exact = std.mem.indexOf(u8, json1, "\"exactness\":").?;
    try std.testing.expect(k_schema < k_tick and k_tick < k_model and k_model < k_quant);
    try std.testing.expect(k_quant < k_ttft and k_ttft < k_res and k_res < k_dec and k_dec < k_exact);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, json1, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 1), root.get("schema_version").?.integer);
    try std.testing.expectEqual(@as(i64, 42), root.get("tick").?.integer);
    try std.testing.expectEqualStrings("qwen3.5-35b", root.get("model").?.string);
    try std.testing.expectEqualStrings("TFQ", root.get("quant_format").?.string);

    const ttft_obj = root.get("ttft").?.object;
    try std.testing.expectEqual(@as(i64, 62_400_000), ttft_obj.get("total_ttft_ns").?.integer);
    try std.testing.expect(!ttft_obj.get("total_ttft_saturated").?.bool);
    try std.testing.expectEqualStrings("prefill_compute", ttft_obj.get("dominant_phase").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 99.8), ttft_obj.get("cache_hit_pct").?.float, 1e-6);

    const res_obj = root.get("residency").?.object;
    try std.testing.expectEqual(@as(i64, 1_200), res_obj.get("vram_hits").?.integer);
    try std.testing.expectEqual(@as(i64, 45), res_obj.get("ram_hits").?.integer);
    try std.testing.expectEqual(@as(i64, 0), res_obj.get("nvme_hits").?.integer);

    const exact_obj = root.get("exactness").?.object;
    try std.testing.expectEqualStrings("bit_exact_default", exact_obj.get("status").?.string);
    try std.testing.expect(exact_obj.get("profile_prefix").? == .null);

    var hostile = snap;
    const nasty_model = "bad\"model\\path\x08\x0c\n\r\t\x00\x1f-utf8-\xc3\xa9";
    hostile.model = nasty_model;
    hostile.ttft.effective_prefill_tok_s = std.math.nan(f64);
    hostile.ttft.compute_prefill_tok_s = std.math.inf(f64);
    hostile.residency.decode_tok_s = -std.math.inf(f64);
    hostile.residency.spec_accept_ratio = std.math.nan(f64);
    hostile.residency.exactness = try hud.ExactnessStatus.optInGuarded("00ffaa99");

    const hostile_json = try hud.formatJsonAlloc(a, hostile);
    defer a.free(hostile_json);
    const parsed_hostile = try std.json.parseFromSlice(std.json.Value, a, hostile_json, .{});
    defer parsed_hostile.deinit();
    const hroot = parsed_hostile.value.object;
    try std.testing.expectEqualStrings(nasty_model, hroot.get("model").?.string);
    try std.testing.expectEqual(@as(f64, 0.0), hroot.get("decode").?.object.get("tok_s").?.float);
    try std.testing.expectEqual(@as(f64, 0.0), hroot.get("decode").?.object.get("spec_accept_ratio").?.float);
    try std.testing.expectEqualStrings("opt_in_guarded", hroot.get("exactness").?.object.get("status").?.string);
    try std.testing.expectEqualStrings("00ffaa99", hroot.get("exactness").?.object.get("profile_prefix").?.string);
}

fn allocFormatTrial(gpa: std.mem.Allocator, snap: hud.HudSnapshot) !void {
    const json = try hud.formatJsonAlloc(gpa, snap);
    defer gpa.free(json);
    const strip = try hud.formatTerminalAllocOpts(gpa, snap, .{
        .include_first_decode_when_nonzero = true,
        .include_spec_ratio = true,
    });
    defer gpa.free(strip);
}

test "bounded fixed-buffer NoSpaceLeft sweep and allocator OOM zero-leak checks" {
    const a = std.testing.allocator;
    var snap = canonicalSnapshot();
    snap.model = "model\"with\\escapes\n\t\x01";
    snap.residency.exactness = try hud.ExactnessStatus.optInGuarded("cafe1234");

    const expected_json = try hud.formatJsonAlloc(a, snap);
    defer a.free(expected_json);
    const expected_strip = try hud.formatTerminalAlloc(a, snap);
    defer a.free(expected_strip);

    var json_buf: [2048]u8 = undefined;
    try std.testing.expect(expected_json.len <= json_buf.len);
    for (0..expected_json.len) |cap| {
        try std.testing.expectError(error.NoSpaceLeft, hud.formatJsonBuf(json_buf[0..cap], snap));
    }
    const exact_json = try hud.formatJsonBuf(json_buf[0..expected_json.len], snap);
    try std.testing.expectEqualStrings(expected_json, exact_json);

    var strip_buf: [256]u8 = undefined;
    try std.testing.expect(expected_strip.len <= strip_buf.len);
    for (0..expected_strip.len) |cap| {
        try std.testing.expectError(error.NoSpaceLeft, hud.formatTerminalBuf(strip_buf[0..cap], snap));
    }
    const exact_strip = try hud.formatTerminalBuf(strip_buf[0..expected_strip.len], snap);
    try std.testing.expectEqualStrings(expected_strip, exact_strip);

    try std.testing.checkAllAllocationFailures(a, allocFormatTrial, .{snap});
}
