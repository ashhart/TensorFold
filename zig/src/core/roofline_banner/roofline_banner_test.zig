//! Unit tests for silicon-ceiling roofline math, auto-tune seal verification, and HUD/JSON banners.
const std = @import("std");
const rb = @import("root.zig");

fn sampleBaselineDigest() [32]u8 {
    var digest: [32]u8 = undefined;
    for (&digest, 0..) |*b, idx| {
        b.* = @intCast((idx * 17 + 0x3b) & 0xff);
    }
    return digest;
}

fn canonicalM5MaxResult() !rb.RooflineResult {
    const hw = rb.HardwareSpec.fromPreset(.m5_max);
    const model = rb.ModelSpec{
        .dense_projection_params = 2_229_544_132,
        .avg_bpw_milli = 4_000,
    };
    return rb.computeRoofline(hw, model, 0, 412_400);
}

test "all silicon presets, vendor tags, and name lookup" {
    const presets = rb.allPresets();
    const expected_count = @typeInfo(rb.SiliconPreset).@"enum".field_names.len;
    try std.testing.expectEqual(expected_count, presets.len);

    var apple_count: usize = 0;
    var nvidia_count: usize = 0;
    var amd_count: usize = 0;
    for (presets) |spec| {
        try spec.validate();
        try std.testing.expect(spec.preset != null);
        try std.testing.expect(spec.label.len > 0);
        try std.testing.expect(spec.mem_bw_bytes_per_sec > 0);
        try std.testing.expect(!spec.custom_bw_override);
        try std.testing.expectEqual(spec.preset.?, rb.presetFromName(spec.label).?);
        try std.testing.expectEqual(spec.preset.?, rb.presetFromName(spec.preset.?.slug()).?);
        switch (spec.vendor) {
            .apple => apple_count += 1,
            .nvidia => nvidia_count += 1,
            .amd => amd_count += 1,
            .custom => return error.TestUnexpectedResult,
        }
    }
    try std.testing.expectEqual(@as(usize, 20), apple_count);
    try std.testing.expectEqual(@as(usize, 8), nvidia_count);
    try std.testing.expectEqual(@as(usize, 3), amd_count);

    try std.testing.expectEqual(@as(u64, 68_250_000_000), rb.SiliconPreset.m1.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 546_000_000_000), rb.SiliconPreset.m5_max.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 1_092_000_000_000), rb.SiliconPreset.m5_ultra.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 1_008_000_000_000), rb.SiliconPreset.rtx_4090.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 1_792_000_000_000), rb.SiliconPreset.rtx_5090.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 273_000_000_000), rb.SiliconPreset.gb10.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 8_000_000_000_000), rb.SiliconPreset.gb300.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 1_792_000_000_000), rb.SiliconPreset.rtx_pro_6000.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 3_350_000_000_000), rb.SiliconPreset.h100.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 4_800_000_000_000), rb.SiliconPreset.h200.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 8_000_000_000_000), rb.SiliconPreset.b200.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 5_300_000_000_000), rb.SiliconPreset.mi300x.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 640_000_000_000), rb.SiliconPreset.r9700.spec().mem_bw_bytes_per_sec);
    try std.testing.expectEqual(@as(u64, 256_000_000_000), rb.SiliconPreset.strix_halo.spec().mem_bw_bytes_per_sec);

    try std.testing.expectEqual(rb.SiliconPreset.gb10, rb.presetFromName("DGX Spark").?);
    try std.testing.expectEqual(rb.SiliconPreset.gb10, rb.presetFromName("  gb10-dgx-spark ").?);
    try std.testing.expectEqual(rb.SiliconPreset.m5_max, rb.presetFromName("m5-max").?);
    try std.testing.expectEqual(rb.SiliconPreset.rtx_pro_6000, rb.presetFromName("rtx_pro_6000").?);
    try std.testing.expectEqual(rb.SiliconPreset.strix_halo, rb.presetFromName("strix-halo").?);
    try std.testing.expectEqual(@as(?rb.SiliconPreset, null), rb.presetFromName(""));
    try std.testing.expectEqual(@as(?rb.SiliconPreset, null), rb.presetFromName("unknown-gpu"));
}

test "custom mem_bw_gbps override and bandwidth validation" {
    const overridden = try rb.HardwareSpec.fromPresetWithOverride(.m5_max, 612);
    try std.testing.expectEqual(@as(?rb.SiliconPreset, .m5_max), overridden.preset);
    try std.testing.expectEqual(rb.Vendor.apple, overridden.vendor);
    try std.testing.expectEqualStrings("M5 Max", overridden.label);
    try std.testing.expectEqual(@as(u64, 612_000_000_000), overridden.mem_bw_bytes_per_sec);
    try std.testing.expect(overridden.custom_bw_override);

    const custom_hw = try rb.HardwareSpec.custom("Lab Accelerator", 920);
    try std.testing.expectEqual(@as(?rb.SiliconPreset, null), custom_hw.preset);
    try std.testing.expectEqual(rb.Vendor.custom, custom_hw.vendor);
    try std.testing.expectEqualStrings("Lab Accelerator", custom_hw.label);
    try std.testing.expectEqual(@as(u64, 920_000_000_000), custom_hw.mem_bw_bytes_per_sec);
    try std.testing.expect(custom_hw.custom_bw_override);

    const empty_label_hw = try rb.HardwareSpec.custom("", 300);
    try std.testing.expectEqualStrings("Custom", empty_label_hw.label);

    const fine_bw = try rb.HardwareSpec.customBytesPerSec("Fine", 123_450_000_000);
    try std.testing.expectEqual(@as(u64, 123_450_000_000), fine_bw.mem_bw_bytes_per_sec);

    try std.testing.expectError(error.InvalidBandwidth, rb.HardwareSpec.fromPresetWithOverride(.h100, 0));
    try std.testing.expectError(error.InvalidBandwidth, rb.HardwareSpec.custom("Zero", 0));
    try std.testing.expectError(error.InvalidBandwidth, rb.HardwareSpec.customBytesPerSec("Zero", 0));
    try std.testing.expectError(error.Overflow, rb.gbpsToBytesPerSec(std.math.maxInt(u64)));
}

test "dense vs MoE active bytes at L=0, L=32768, and L=1_000_000" {
    const kv = rb.KvCacheSpec{
        .num_kv_layers = 32,
        .num_kv_heads = 8,
        .head_dim = 128,
        .kv_bits_per_elem = 16,
        .tensors_per_token = 2,
    };
    try std.testing.expectEqual(@as(u64, 131_072), try kv.bytesPerToken());

    const dense_model = rb.ModelSpec{
        .dense_projection_params = 8_000_000_000,
        .avg_bpw_milli = 4_500,
        .kv_cache = kv,
    };
    const d0 = try rb.computeActiveBytes(dense_model, 0);
    const d32k = try rb.computeActiveBytes(dense_model, 32_768);
    const d1m = try rb.computeActiveBytes(dense_model, 1_000_000);

    try std.testing.expectEqual(rb.ModelKind.dense, d0.model_kind);
    try std.testing.expectEqual(@as(u64, 4_500_000_000), d0.dense_bytes);
    try std.testing.expectEqual(@as(u64, 0), d0.routed_expert_bytes);
    try std.testing.expectEqual(@as(u64, 0), d0.shared_expert_bytes);
    try std.testing.expectEqual(@as(u64, 0), d0.kv_read_bytes);
    try std.testing.expectEqual(@as(u64, 4_500_000_000), d0.total_active_bytes);

    try std.testing.expectEqual(@as(u64, 4_294_967_296), d32k.kv_read_bytes);
    try std.testing.expectEqual(@as(u64, 8_794_967_296), d32k.total_active_bytes);

    try std.testing.expectEqual(@as(u64, 131_072_000_000), d1m.kv_read_bytes);
    try std.testing.expectEqual(@as(u64, 135_572_000_000), d1m.total_active_bytes);

    const moe_model = rb.ModelSpec{
        .dense_projection_params = 1_200_000_000,
        .avg_bpw_milli = 5_000,
        .moe = .{
            .num_moe_layers = 40,
            .total_routed_experts = 128,
            .active_routed_experts = 8,
            .params_per_routed_expert = 10_000_000,
            .shared_expert_params = 800_000_000,
            .expert_bpw_milli = 3_500,
        },
        .kv_cache = kv,
        .overhead_bytes = 64_000_000,
    };
    const m0 = try rb.computeActiveBytes(moe_model, 0);
    const m32k = try rb.computeActiveBytes(moe_model, 32_768);
    const m1m = try rb.computeActiveBytes(moe_model, 1_000_000);

    try std.testing.expectEqual(rb.ModelKind.moe, m0.model_kind);
    try std.testing.expectEqual(@as(u64, 750_000_000), m0.dense_bytes);
    try std.testing.expectEqual(@as(u64, 1_400_000_000), m0.routed_expert_bytes);
    try std.testing.expectEqual(@as(u64, 500_000_000), m0.shared_expert_bytes);
    try std.testing.expectEqual(@as(u64, 0), m0.kv_read_bytes);
    try std.testing.expectEqual(@as(u64, 2_714_000_000), m0.total_active_bytes);
    try std.testing.expectEqual(@as(u64, 2_714_000_000 + 4_294_967_296), m32k.total_active_bytes);
    try std.testing.expectEqual(@as(u64, 2_714_000_000 + 131_072_000_000), m1m.total_active_bytes);

    const hw = rb.HardwareSpec.fromPreset(.m5_max);
    const r0 = try rb.computeRoofline(hw, moe_model, 0, 150_000);
    const r32k = try rb.computeRoofline(hw, moe_model, 32_768, 60_000);
    const r1m = try rb.computeRoofline(hw, moe_model, 1_000_000, 3_200);

    try std.testing.expect(r0.roofline_tok_s_milli > r32k.roofline_tok_s_milli);
    try std.testing.expect(r32k.roofline_tok_s_milli > r1m.roofline_tok_s_milli);
    try std.testing.expectEqual(@as(u64, 201_179), r0.roofline_tok_s_milli);
    try std.testing.expectEqual(@as(u64, 77_900), r32k.roofline_tok_s_milli);
    try std.testing.expectEqual(@as(u64, 4_081), r1m.roofline_tok_s_milli);
    try std.testing.expectEqual(@as(u32, 7_456), r0.efficiency_bps);
    try std.testing.expectEqual(@as(u32, 7_702), r32k.efficiency_bps);
    try std.testing.expectEqual(@as(u32, 7_841), r1m.efficiency_bps);

    const obs = try rb.observedTokSMilliFromTiming(4124, 10_000_000_000);
    try std.testing.expectEqual(@as(u64, 412_400), obs);
}

test "u64 and u128 overflow boundaries, capping, and zero-division refusal" {
    const valid_hw = rb.HardwareSpec.fromPreset(.rtx_5090);
    const zero_hw = rb.HardwareSpec{
        .preset = null,
        .vendor = .custom,
        .label = "Zero",
        .mem_bw_bytes_per_sec = 0,
    };
    const tiny_model = rb.ModelSpec{
        .dense_projection_params = 8_000,
        .avg_bpw_milli = 8_000,
    };

    try std.testing.expectError(error.InvalidBandwidth, rb.computeRoofline(zero_hw, tiny_model, 0, 1000));
    try std.testing.expectError(error.InvalidBpw, rb.computeActiveBytes(.{
        .dense_projection_params = 1_000,
        .avg_bpw_milli = 0,
    }, 0));
    try std.testing.expectError(error.ZeroActiveBytes, rb.computeActiveBytes(.{
        .dense_projection_params = 0,
        .avg_bpw_milli = 4_000,
    }, 0));
    try std.testing.expectError(error.ZeroDuration, rb.observedTokSMilliFromTiming(100, 0));

    try std.testing.expectError(error.InvalidModelGeometry, rb.computeActiveBytes(.{
        .dense_projection_params = 1_000,
        .avg_bpw_milli = 4_000,
        .moe = .{
            .num_moe_layers = 8,
            .total_routed_experts = 4,
            .active_routed_experts = 5,
            .params_per_routed_expert = 1_000,
        },
    }, 0));
    try std.testing.expectError(error.InvalidModelGeometry, rb.computeActiveBytes(.{
        .dense_projection_params = 1_000,
        .avg_bpw_milli = 4_000,
        .moe = .{
            .num_moe_layers = 8,
            .total_routed_experts = 8,
            .active_routed_experts = 0,
            .params_per_routed_expert = 1_000,
        },
    }, 0));
    try std.testing.expectError(error.InvalidBpw, rb.computeActiveBytes(.{
        .dense_projection_params = 1_000,
        .avg_bpw_milli = 4_000,
        .moe = .{
            .num_moe_layers = 1,
            .total_routed_experts = 2,
            .active_routed_experts = 1,
            .params_per_routed_expert = 1_000,
            .expert_bpw_milli = 0,
        },
    }, 0));

    try std.testing.expectError(error.Overflow, rb.computeActiveBytes(.{
        .dense_projection_params = std.math.maxInt(u64),
        .avg_bpw_milli = 16_000,
    }, 0));
    try std.testing.expectError(error.Overflow, rb.computeActiveBytes(.{
        .dense_projection_params = 1_000,
        .avg_bpw_milli = 4_000,
        .kv_cache = .{
            .num_kv_layers = 128,
            .num_kv_heads = 128,
            .head_dim = 256,
            .kv_bits_per_elem = 16,
        },
    }, std.math.maxInt(u64)));
    try std.testing.expectError(error.Overflow, rb.observedTokSMilliFromTiming(std.math.maxInt(u64), 1));

    const max_bw_hw = try rb.HardwareSpec.customBytesPerSec("MaxBW", std.math.maxInt(u64));
    const one_byte_model = rb.ModelSpec{
        .dense_projection_params = 0,
        .avg_bpw_milli = 8_000,
        .overhead_bytes = 1,
    };
    try std.testing.expectError(error.Overflow, rb.computeRoofline(max_bw_hw, one_byte_model, 0, 1));

    const huge_active_model = rb.ModelSpec{
        .dense_projection_params = 0,
        .avg_bpw_milli = 8_000,
        .overhead_bytes = std.math.maxInt(u64),
    };
    const capped_u128 = try rb.computeRoofline(valid_hw, huge_active_model, 0, std.math.maxInt(u64));
    try std.testing.expectEqual(rb.max_efficiency_bps, capped_u128.efficiency_bps);
    try std.testing.expect(capped_u128.efficiency_capped);

    const over_ceiling = try rb.computeRoofline(valid_hw, tiny_model, 0, 900_000_000_000);
    try std.testing.expectEqual(rb.max_efficiency_bps, over_ceiling.efficiency_bps);
    try std.testing.expect(over_ceiling.efficiency_capped);

    const zero_obs = try rb.computeRoofline(valid_hw, tiny_model, 0, 0);
    try std.testing.expectEqual(@as(u32, 0), zero_obs.efficiency_bps);
    try std.testing.expect(!zero_obs.efficiency_capped);
}

test "single-line banner formatting and verified auto-tune seal enforcement" {
    const res = try canonicalM5MaxResult();
    var buf: [256]u8 = undefined;

    const plain = try rb.formatSingleLineBuf(&buf, .{ .result = res });
    try std.testing.expectEqualStrings("412.4 tok/s (84.2% of M5 Max 546 GB/s ceiling)", plain);

    const base_digest = sampleBaselineDigest();
    const sealed = try rb.AutoTuneClaim.sealExact("m5max-tfq4-exact", 2_430, 3_180, base_digest);
    const with_tune = try rb.formatSingleLineBuf(&buf, .{
        .result = res,
        .auto_tune = sealed,
        .expected_baseline_sha256 = base_digest,
    });
    try std.testing.expectEqualStrings(
        "412.4 tok/s (84.2% of M5 Max 546 GB/s ceiling) | Auto-tuned +24.3% decode, +31.8% prefill | SHA-256 exact",
        with_tune,
    );

    const neg_sealed = try rb.AutoTuneClaim.sealExact("neg-check", -120, -4, base_digest);
    const with_neg = try rb.formatSingleLineBuf(&buf, .{
        .model_name = "qwen3.5-35b",
        .result = res,
        .auto_tune = neg_sealed,
    });
    try std.testing.expectEqualStrings(
        "qwen3.5-35b | 412.4 tok/s (84.2% of M5 Max 546 GB/s ceiling) | Auto-tuned -1.2% decode, +0.0% prefill | SHA-256 exact",
        with_neg,
    );

    const m1_res = try rb.computeRoofline(
        rb.HardwareSpec.fromPreset(.m1),
        .{ .dense_projection_params = 1_000_000_000, .avg_bpw_milli = 4_000 },
        0,
        100_000,
    );
    const m1_line = try rb.formatSingleLineBuf(&buf, .{ .result = m1_res });
    try std.testing.expect(std.mem.indexOf(u8, m1_line, "of M1 68.3 GB/s ceiling)") != null);

    var unverified = sealed;
    unverified.exact_verified = false;
    try std.testing.expectError(error.UnverifiedAutoTune, rb.verifyAutoTuneReceipt(unverified, base_digest));
    try std.testing.expectError(error.UnverifiedAutoTune, rb.formatSingleLineBuf(&buf, .{
        .result = res,
        .auto_tune = unverified,
    }));

    var zero_seal = sealed;
    zero_seal.receipt_seal_sha256 = @splat(0);
    try std.testing.expectError(error.UnsealedAutoTune, rb.verifyAutoTuneReceipt(zero_seal, base_digest));
    try std.testing.expectError(error.UnsealedAutoTune, rb.formatJsonBuf(&buf, .{
        .result = res,
        .auto_tune = zero_seal,
    }));

    var zero_base = sealed;
    zero_base.baseline_sha256 = @splat(0);
    zero_base.tuned_sha256 = @splat(0);
    try std.testing.expectError(error.UnsealedAutoTune, rb.verifyAutoTuneReceipt(zero_base, null));
    try std.testing.expectError(error.UnsealedAutoTune, rb.AutoTuneClaim.sealExact("p", 100, 100, @splat(0)));

    var diverged = sealed;
    diverged.tuned_sha256[0] ^= 0x01;
    diverged.receipt_seal_sha256 = rb.computeAutoTuneSeal(
        diverged.profile_id,
        diverged.decode_delta_bps,
        diverged.prefill_delta_bps,
        diverged.baseline_sha256,
        diverged.tuned_sha256,
        true,
    );
    try std.testing.expectError(error.ExactnessDigestMismatch, rb.verifyAutoTuneReceipt(diverged, base_digest));
    try std.testing.expectError(error.ExactnessDigestMismatch, rb.formatSingleLineBuf(&buf, .{
        .result = res,
        .auto_tune = diverged,
    }));

    var other_expected = base_digest;
    other_expected[31] ^= 0xff;
    try std.testing.expectError(error.ExactnessDigestMismatch, rb.formatSingleLineBuf(&buf, .{
        .result = res,
        .auto_tune = sealed,
        .expected_baseline_sha256 = other_expected,
    }));

    var tampered_delta = sealed;
    tampered_delta.decode_delta_bps = 9_999;
    try std.testing.expectError(error.InvalidReceiptSeal, rb.verifyAutoTuneReceipt(tampered_delta, base_digest));
    try std.testing.expectError(error.InvalidReceiptSeal, rb.formatJsonBuf(&buf, .{
        .result = res,
        .auto_tune = tampered_delta,
    }));

    try std.testing.expectError(error.InvalidAutoTuneReceipt, rb.AutoTuneClaim.sealExact("", 100, 100, base_digest));
    try std.testing.expectError(
        error.InvalidAutoTuneReceipt,
        rb.AutoTuneClaim.sealExact("bad\nprofile", 100, 100, base_digest),
    );
}

test "deterministic JSON escaping, UTF-8 handling, and std.json round-trip" {
    const a = std.testing.allocator;
    const base_digest = sampleBaselineDigest();
    const res = try canonicalM5MaxResult();
    const sealed = try rb.AutoTuneClaim.sealExact("m5max-exact-v1", 2_430, 3_180, base_digest);

    const input = rb.BannerInput{
        .model_name = "qwen3.5-35b-tfq4",
        .result = res,
        .auto_tune = sealed,
        .expected_baseline_sha256 = base_digest,
    };
    const json1 = try rb.formatJsonAlloc(a, input);
    defer a.free(json1);
    const json2 = try rb.formatJsonAlloc(a, input);
    defer a.free(json2);
    try std.testing.expectEqualStrings(json1, json2);

    const single = try rb.formatSingleLineAlloc(a, input);
    defer a.free(single);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, json1, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 2), root.get("schema_version").?.integer);
    try std.testing.expectEqualStrings("qwen3.5-35b-tfq4", root.get("model").?.string);
    try std.testing.expectEqualStrings(single, root.get("banner").?.string);

    const hw_obj = root.get("hardware").?.object;
    try std.testing.expectEqualStrings("m5_max", hw_obj.get("preset").?.string);
    try std.testing.expectEqualStrings("apple", hw_obj.get("vendor").?.string);
    try std.testing.expectEqualStrings("M5 Max", hw_obj.get("label").?.string);
    try std.testing.expectEqual(@as(i64, 546_000_000_000), hw_obj.get("mem_bw_bytes_per_sec").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 546.0), hw_obj.get("mem_bw_gbps").?.float, 1e-9);
    try std.testing.expect(!hw_obj.get("custom_bw_override").?.bool);

    const roof_obj = root.get("roofline").?.object;
    try std.testing.expectEqual(@as(i64, 412_400), roof_obj.get("observed_tok_s_milli").?.integer);
    try std.testing.expectEqual(@as(i64, 8_420), roof_obj.get("efficiency_bps").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 84.2), roof_obj.get("efficiency_pct").?.float, 1e-9);
    try std.testing.expect(!roof_obj.get("efficiency_capped").?.bool);

    const at_obj = root.get("auto_tune").?.object;
    try std.testing.expect(at_obj.get("verified").?.bool);
    try std.testing.expectEqualStrings("SHA-256 exact", at_obj.get("exactness_tag").?.string);
    try std.testing.expectEqual(@as(i64, 2_430), at_obj.get("decode_delta_bps").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 24.3), at_obj.get("decode_delta_pct").?.float, 1e-9);
    try std.testing.expectEqual(@as(i64, 3_180), at_obj.get("prefill_delta_bps").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 31.8), at_obj.get("prefill_delta_pct").?.float, 1e-9);

    const hostile_model = "bad\"model\\ctrl\x08\x0c\n\r\t\x00\x1f-utf8-\xc3\xa9-\xf0\x9f\x9a\x80";
    var hostile_hw = try rb.HardwareSpec.custom("lab\"hw\\\t\n\xff\xc3\xa9", 777);
    const hostile_res = try rb.computeRoofline(
        hostile_hw,
        .{ .dense_projection_params = 1_000_000_000, .avg_bpw_milli = 4_000 },
        0,
        200_000,
    );
    _ = &hostile_hw;
    const hostile_input = rb.BannerInput{
        .model_name = hostile_model,
        .result = hostile_res,
        .auto_tune = null,
    };
    const hostile_json = try rb.formatJsonAlloc(a, hostile_input);
    defer a.free(hostile_json);
    const hostile_parsed = try std.json.parseFromSlice(std.json.Value, a, hostile_json, .{});
    defer hostile_parsed.deinit();

    const hroot = hostile_parsed.value.object;
    try std.testing.expectEqualStrings(hostile_model, hroot.get("model").?.string);
    try std.testing.expect(hroot.get("auto_tune").? == .null);
    const hlabel = hroot.get("hardware").?.object.get("label").?.string;
    try std.testing.expect(std.mem.indexOf(u8, hlabel, "\xef\xbf\xbd") != null);
    try std.testing.expect(std.mem.indexOf(u8, hlabel, "\xc3\xa9") != null);

    const hostile_line = try rb.formatSingleLineAlloc(a, hostile_input);
    defer a.free(hostile_line);
    try std.testing.expectEqual(@as(?usize, null), std.mem.indexOfAny(u8, hostile_line, "\r\n\x00\x1f"));
    try std.testing.expectEqualStrings(hostile_line, hroot.get("banner").?.string);
}

test "bounded buffer NoSpaceLeft sweep and checkAllAllocationFailures" {
    const a = std.testing.allocator;
    const base_digest = sampleBaselineDigest();
    const res = try canonicalM5MaxResult();
    const sealed = try rb.AutoTuneClaim.sealExact("m5max-alloc-test", 2_430, 3_180, base_digest);
    const input = rb.BannerInput{
        .model_name = "qwen3.5-35b-tfq4-\xc3\xa9",
        .result = res,
        .auto_tune = sealed,
        .expected_baseline_sha256 = base_digest,
    };

    const alloc_line = try rb.formatSingleLineAlloc(a, input);
    defer a.free(alloc_line);
    const alloc_json = try rb.formatJsonAlloc(a, input);
    defer a.free(alloc_json);

    var line_buf: [512]u8 = undefined;
    try std.testing.expect(alloc_line.len < line_buf.len);
    for (0..alloc_line.len) |cap| {
        try std.testing.expectError(error.NoSpaceLeft, rb.formatSingleLineBuf(line_buf[0..cap], input));
    }
    const exact_line = try rb.formatSingleLineBuf(line_buf[0..alloc_line.len], input);
    try std.testing.expectEqualStrings(alloc_line, exact_line);

    var json_buf: [2048]u8 = undefined;
    try std.testing.expect(alloc_json.len < json_buf.len);
    for (0..alloc_json.len) |cap| {
        try std.testing.expectError(error.NoSpaceLeft, rb.formatJsonBuf(json_buf[0..cap], input));
    }
    const exact_json = try rb.formatJsonBuf(json_buf[0..alloc_json.len], input);
    try std.testing.expectEqualStrings(alloc_json, exact_json);

    const OomCtx = struct {
        fn run(alloc: std.mem.Allocator, in: rb.BannerInput) !void {
            const l = try rb.formatSingleLineAlloc(alloc, in);
            defer alloc.free(l);
            const j = try rb.formatJsonAlloc(alloc, in);
            defer alloc.free(j);
            try std.testing.expect(l.len > 0 and j.len > 0);
        }
    };
    try std.testing.checkAllAllocationFailures(a, OomCtx.run, .{input});
}
