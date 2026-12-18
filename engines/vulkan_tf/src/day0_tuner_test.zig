//! Host tests for Day-0 0-ULP verification, atomic chip cache, cross-model transfer, tuner, RoPE, and telemetry.
const std = @import("std");
const admit = @import("day0_admit.zig");
const cache_mod = @import("day0_cache.zig");
const cg = @import("day0_codegen.zig");
const dm = @import("day0_model.zig");
const dmh = @import("day0_model_helpers.zig");
const dserver = @import("day0_server.zig");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const tuner_mod = @import("day0_tuner.zig");
const verify_mod = @import("day0_verify.zig");

const rdna_caps: cg.SubgroupCaps = .{
    .vendor_id = 0x1002,
    .device_id = 0x1586,
    .min_sg = 32,
    .max_sg = 64,
    .default_sg = 32,
    .has_sg_ctrl = true,
    .has_full_subgroups = true,
};

test "day0 verify: 0-ULP pass, planted 1-ULP fault rejection, NaN rejection, and tail sentinel" {
    var ref: [64]u8 = undefined;
    var cand: [64]u8 = undefined;
    var tail: [64]u8 = @splat(verify_mod.tail_sentinel_byte);
    verify_mod.fillDeterministicFloat(&ref, .bf16, 0x12345678);
    @memcpy(&cand, &ref);

    const ok = verify_mod.verifyOutputBuffers(&ref, &cand, .bf16, &tail);
    try std.testing.expect(ok.passed_exact);
    try std.testing.expect(ok.bit_exact);
    try std.testing.expect(ok.sentinel_intact);
    try std.testing.expectEqual(@as(u32, 0), ok.max_ulp_err);

    const planted = std.mem.readInt(u16, cand[10..12], .little);
    std.mem.writeInt(u16, cand[10..12], planted +% 1, .little);
    const bad1 = verify_mod.verifyOutputBuffers(&ref, &cand, .bf16, &tail);
    try std.testing.expect(!bad1.passed_exact);
    try std.testing.expect(!bad1.bit_exact);
    try std.testing.expectEqual(@as(u32, 1), bad1.max_ulp_err);

    var ref16: [32]u8 = undefined;
    var cand16: [32]u8 = undefined;
    verify_mod.fillDeterministicFloat(&ref16, .f16, 0x87654321);
    @memcpy(&cand16, &ref16);
    const p16 = std.mem.readInt(u16, cand16[4..6], .little);
    std.mem.writeInt(u16, cand16[4..6], p16 +% 1, .little);
    const bad16 = verify_mod.verifyOutputBuffers(&ref16, &cand16, .f16, &tail);
    try std.testing.expect(!bad16.passed_exact);
    try std.testing.expectEqual(@as(u32, 1), bad16.max_ulp_err);

    @memcpy(&cand, &ref);
    std.mem.writeInt(u16, ref[0..2], 0x7FC0, .little);
    std.mem.writeInt(u16, cand[0..2], 0x7FC0, .little);
    const bad_nan = verify_mod.verifyOutputBuffers(&ref, &cand, .bf16, &tail);
    try std.testing.expect(!bad_nan.passed_exact);

    verify_mod.fillDeterministicFloat(&ref, .bf16, 0x9999);
    @memcpy(&cand, &ref);
    tail[31] = 0x00;
    const bad_tail = verify_mod.verifyOutputBuffers(&ref, &cand, .bf16, &tail);
    try std.testing.expect(!bad_tail.passed_exact);
    try std.testing.expect(!bad_tail.sentinel_intact);
}

test "day0 verify: <= 4 MiB scratch budget, A-B-B-A drift cancellation, softcap, and CPU GEMV" {
    const capped = verify_mod.capRowsForBudget(128256, 8192, 65536);
    const used = @as(usize, capped) * 8192 + 65536;
    try std.testing.expect(used <= verify_mod.max_verify_scratch_bytes);
    try std.testing.expect(capped >= 16);

    const good = verify_mod.abbaAnalyze(100.0, 82.0, 86.0, 108.0);
    try std.testing.expect(!good.noisy);
    try std.testing.expectApproxEqAbs(@as(f64, 19.2307), good.gain_pct, 0.05);

    const noisy = verify_mod.abbaAnalyze(100.0, 80.0, 80.0, 150.0);
    try std.testing.expect(noisy.noisy);

    const hi = verify_mod.cpuRefSoftcap(1.0e6, 30.0);
    const lo = verify_mod.cpuRefSoftcap(-1.0e6, 30.0);
    try std.testing.expect(std.math.isFinite(hi) and std.math.isFinite(lo));
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), hi, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -30.0), lo, 1e-4);

    var x: [8]u8 = undefined;
    var w: [16]u8 = undefined;
    var out: [4]u8 = undefined;
    for (0..4) |j| {
        std.mem.writeInt(u16, x[j * 2 ..][0..2], verify_mod.f32ToBf16(1.0), .little);
        std.mem.writeInt(u16, w[j * 2 ..][0..2], verify_mod.f32ToBf16(2.0), .little);
        std.mem.writeInt(u16, w[(4 + j) * 2 ..][0..2], verify_mod.f32ToBf16(-3.0), .little);
    }
    verify_mod.cpuRefGemvBf16(&x, &w, null, &out, 2, 4);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), verify_mod.bf16ToF32(std.mem.readInt(u16, out[0..2], .little)), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -12.0), verify_mod.bf16ToF32(std.mem.readInt(u16, out[2..4], .little)), 1e-5);
}

test "day0 cache: hardware path, atomic save/reload round-trip, and cross-model transfer" {
    const a = std.testing.allocator;
    const hpath = try cache_mod.hardwareCachePath(a, "/var/cache/tf", 0x1002, 0x1586);
    defer a.free(hpath);
    try std.testing.expectEqualStrings("/var/cache/tf/day0-vulkan-1002-1586.myelin", hpath);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(tmp_dir);
    const cpath = try cache_mod.hardwareCachePath(a, tmp_dir, 0x1002, 0x1586);
    defer a.free(cpath);

    var c1 = cache_mod.Day0Cache.init(a, cpath);
    defer c1.deinit(a);
    const k_near: cg.KernelKey = .{ .kind = .day0_gemv, .k = 4096, .n = 4096, .dtype = .bf16 };
    const k_far: cg.KernelKey = .{ .kind = .day0_gemv, .k = 512, .n = 512, .dtype = .bf16 };
    const g_near: cg.Day0Genome = .{ .subgroup_size = 64, .local_size_x = 256, .rows_per_wg = 8, .k_unroll = 2, .vec4_loads = true, .lds_tile = 4096 };
    const g_far: cg.Day0Genome = .{ .subgroup_size = 32, .local_size_x = 128, .rows_per_wg = 4, .k_unroll = 4, .vec4_loads = false, .lds_tile = 0 };
    c1.upsert(.{ .key = k_near, .genome = g_near, .base_us = 120.0, .best_us = 90.0, .gain_pct = 25.0, .bit_exact = true });
    c1.upsert(.{ .key = k_far, .genome = g_far, .base_us = 40.0, .best_us = 32.0, .gain_pct = 20.0, .bit_exact = true });
    c1.upsert(.{ .key = k_far, .genome = g_far, .base_us = 40.0, .best_us = 10.0, .gain_pct = 75.0, .bit_exact = false });
    try c1.saveAtomic(a);

    var c2 = cache_mod.Day0Cache.init(a, cpath);
    defer c2.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), c2.count);
    const hit = c2.findExact(k_near) orelse return error.MissingCacheHit;
    try std.testing.expect(hit.genome.eql(g_near));

    const k_new_model: cg.KernelKey = .{ .kind = .day0_gemv, .k = 3584, .n = 4096, .dtype = .bf16 };
    var xfers: [3]cg.Day0Genome = undefined;
    const nx = c2.findNearestTransfers(k_new_model, rdna_caps, &xfers);
    try std.testing.expectEqual(@as(usize, 2), nx);
    try std.testing.expect(xfers[0].eql(g_near));
    try std.testing.expect(xfers[1].eql(g_far));

    try std.testing.expect(cache_mod.parseCacheLine("garbage line") == null);
}

test "day0 tuner: Wave32/64 sweep, 1-ULP rejection, 0-ULP promotion, and /v1/myelin/status JSON" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(tmp_dir);
    const cpath = try cache_mod.hardwareCachePath(a, tmp_dir, 0x1002, 0x1586);
    defer a.free(cpath);

    var tuner = tuner_mod.Day0Tuner.init(a, rdna_caps, cpath);
    defer tuner.deinit(a, null);

    const k: cg.KernelKey = .{ .kind = .day0_gemv, .k = 2048, .n = 4096, .dtype = .bf16 };
    const ti = tuner.registerTarget(k, null) orelse return error.TargetRegFailed;
    tuner.recordCall(ti);

    var cands: [32]tuner_mod.SuggestedCandidate = undefined;
    const nc = tuner.suggestCandidates(k, null, false, &cands);
    try std.testing.expect(nc >= 6);
    var saw_w32 = false;
    var saw_w64 = false;
    for (cands[0..nc]) |c| {
        if (c.genome.subgroup_size == 32) saw_w32 = true;
        if (c.genome.subgroup_size == 64) saw_w64 = true;
    }
    try std.testing.expect(saw_w32 and saw_w64);

    try std.testing.expect(tuner.pickNextCandidate(100_000_000, 1_000_000, false) == null);
    const job = tuner.pickNextCandidate(500_000_000, 1_000_000, false) orelse return error.MissingJob;
    try std.testing.expectEqual(ti, job.target_idx);

    const fail_res = tuner.applyOutcome(a, ti, job.genome, job.origin, .{
        .passed_exact = false,
        .bit_exact = false,
        .max_ulp_err = 1,
        .base_us = 100.0,
        .cand_us = 60.0,
        .gain_pct = 40.0,
    }, null, null);
    try std.testing.expect(!fail_res);
    try std.testing.expectEqual(@as(u64, 1), tuner.total_rejected);
    try std.testing.expectEqual(@as(u32, 0), tuner.targets[ti].promotions);

    const win_g: cg.Day0Genome = .{ .subgroup_size = 64, .local_size_x = 256, .rows_per_wg = 8, .k_unroll = 2, .vec4_loads = true, .lds_tile = 2048 };
    const win_res = tuner.applyOutcome(a, ti, win_g, .sweep, .{
        .passed_exact = true,
        .bit_exact = true,
        .base_us = 100.0,
        .cand_us = 75.0,
        .gain_pct = 25.0,
    }, null, null);
    try std.testing.expect(win_res);
    tuner.recordCall(ti);

    const slow_g: cg.Day0Genome = .{ .subgroup_size = 32, .local_size_x = 128, .rows_per_wg = 8, .k_unroll = 1, .vec4_loads = true, .lds_tile = 0 };
    const demote_res = tuner.applyOutcome(a, ti, slow_g, .sweep, .{
        .passed_exact = true,
        .bit_exact = true,
        .base_us = 100.0,
        .cand_us = 98.0,
        .gain_pct = 2.0,
    }, null, null);
    try std.testing.expect(!demote_res);
    try std.testing.expect(tuner.activeGenome(ti).eql(win_g));
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), tuner.targets[ti].gain_pct, 0.05);
    var reloaded = cache_mod.Day0Cache.init(a, cpath);
    defer reloaded.deinit(a);
    const cached_champ = reloaded.findExact(k) orelse return error.MissingCacheHit;
    try std.testing.expect(cached_champ.genome.eql(win_g));

    const better_g: cg.Day0Genome = .{ .subgroup_size = 64, .local_size_x = 256, .rows_per_wg = 16, .k_unroll = 2, .vec4_loads = true, .lds_tile = 2048 };
    const promo2 = tuner.applyOutcome(a, ti, better_g, .mutate, .{
        .passed_exact = true,
        .bit_exact = true,
        .base_us = 100.0,
        .cand_us = 65.0,
        .gain_pct = 35.0,
    }, null, null);
    try std.testing.expect(promo2);
    try std.testing.expect(tuner.activeGenome(ti).eql(better_g));

    const sum = tuner.summary();
    try std.testing.expectEqual(@as(usize, 1), sum.shapes);
    try std.testing.expectEqual(@as(u32, 1), sum.evolved);
    try std.testing.expectEqual(@as(u32, 1), sum.proven);
    try std.testing.expectApproxEqAbs(@as(f64, 35.0), sum.overall_gain_pct, 0.05);

    const status_json = try tuner.renderStatusJson(a, "AMD Radeon 8060S", "muse_glimmer");
    defer a.free(status_json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, status_json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("myelin", root.get("mode").?.string);
    const sm = root.get("summary").?.object;
    try std.testing.expectEqual(@as(i64, 1), sm.get("shapes").?.integer);
    try std.testing.expectEqual(@as(i64, 1), sm.get("evolved").?.integer);
    try std.testing.expectEqual(@as(i64, 1), sm.get("proven").?.integer);
    try std.testing.expectEqual(@as(i64, 0), sm.get("cache_hits").?.integer);
    try std.testing.expect(sm.get("overall_gain_pct").?.float > 34.0);
}

test "day0 model: norm layout detection, all 5 RoPE schedules, and Muse Glimmer scaling" {
    try std.testing.expectEqual(dm.NormLayout.pre_norm, dm.detectNormLayout(true, false, false));
    try std.testing.expectEqual(dm.NormLayout.sandwich, dm.detectNormLayout(true, true, true));
    try std.testing.expectEqual(dm.NormLayout.post_only, dm.detectNormLayout(false, false, true));

    var inv: [32]f32 = undefined;
    var ac: admit.Config = .{
        .hidden = 1024,
        .intermediate = 4096,
        .layers = 4,
        .heads = 16,
        .kv_heads = 4,
        .head_dim = 64,
        .vocab = 32000,
        .max_pos = 16384,
        .eps = 1e-5,
        .rope_theta = 10000.0,
        .act = .silu,
    };

    const m_def = dm.computeRopeInvFreq(ac, 64, &inv);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), m_def, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), inv[0], 1e-6);

    ac.rope = .{ .kind = .linear, .factor = 4.0 };
    _ = dm.computeRopeInvFreq(ac, 64, &inv);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), inv[0], 1e-6);

    ac.rope = .{ .kind = .llama3, .factor = 8.0, .orig_max_pos = 8192, .low_freq = 1.0, .high_freq = 4.0 };
    _ = dm.computeRopeInvFreq(ac, 64, &inv);
    try std.testing.expect(inv[31] > 0.0 and inv[31] < inv[0]);

    ac.rope = .{ .kind = .yarn, .factor = 4.0, .orig_max_pos = 4096 };
    const m_yarn = dm.computeRopeInvFreq(ac, 64, &inv);
    try std.testing.expect(m_yarn > 1.0);

    const factors: [32]f32 = @splat(2.0);
    ac.rope = .{ .kind = .longrope, .orig_max_pos = 4096, .short_factor = &factors, .long_factor = &factors };
    const m_lr = dm.computeRopeInvFreq(ac, 64, &inv);
    try std.testing.expect(m_lr > 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), inv[0], 1e-6);

    const cfg: dm.Day0Config = .{
        .hidden = 4096,
        .intermediate = 14336,
        .layers = 28,
        .heads = 32,
        .kv_heads = 8,
        .head_dim = 128,
        .vocab = 128000,
        .max_pos = 65536,
        .eps = 1e-6,
        .rope_theta = 1000000.0,
        .qk_scale_factor = 1.25,
        .output_multiplier = 0.5,
        .logits_scaling = 2.0,
    };
    try std.testing.expectApproxEqAbs(@as(f32, 1.25 / @sqrt(128.0)), cfg.effectiveAttnScale(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), cfg.effectiveLogitScale(), 1e-6);
}

test "day0 server: automatic fallback detection for Day-0 muse_glimmer checkpoint" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(tmp_dir);
    const cfg_path = try std.fs.path.join(a, &.{ tmp_dir, "config.json" });
    defer a.free(cfg_path);

    const muse_cfg =
        \\{"model_type":"muse_glimmer","hidden_size":1024,"intermediate_size":4096,
        \\"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,
        \\"vocab_size":32000,"max_position_embeddings":8192,"rms_norm_eps":1e-6,
        \\"rope_theta":100000.0,"hidden_act":"silu","qk_scale_factor":1.2,"output_multiplier":0.8}
    ;
    try os.writeFile(a, cfg_path, muse_cfg);
    try std.testing.expect(dserver.shouldFallbackDay0(a, tmp_dir));

    const bad_cfg =
        \\{"model_type":"bad_enc","is_encoder_decoder":true,"hidden_size":1024,"intermediate_size":4096,
        \\"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,
        \\"vocab_size":32000,"max_position_embeddings":8192,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hidden_act":"silu"}
    ;
    try os.writeFile(a, cfg_path, bad_cfg);
    try std.testing.expect(!dserver.shouldFallbackDay0(a, tmp_dir));

    const moe_cfg =
        \\{"model_type":"mixtral","hidden_size":1024,"intermediate_size":4096,
        \\"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,
        \\"vocab_size":32000,"max_position_embeddings":8192,"rms_norm_eps":1e-5,
        \\"rope_theta":1000000.0,"hidden_act":"silu","num_local_experts":8,"num_experts_per_tok":2}
    ;
    try os.writeFile(a, cfg_path, moe_cfg);
    try std.testing.expect(!dserver.shouldFallbackDay0(a, tmp_dir));
}

test "day0 model: B4 native FP16 preservation, QK-norm full, fused biases, quant dispatch, and fail-closed checks" {
    const a = std.testing.allocator;
    try std.testing.expect(dm.detectQkNormFull(4096, 4096, 128));
    try std.testing.expect(!dm.detectQkNormFull(128, 4096, 128));
    try std.testing.expectEqual(cg.FloatDType.f16, dm.detectCheckpointFloatDType(.f16, false, false));
    try std.testing.expectEqual(cg.FloatDType.f16, dm.detectCheckpointFloatDType(.bf16, true, false));
    try std.testing.expectEqual(cg.FloatDType.bf16, dm.detectCheckpointFloatDType(.bf16, false, true));

    const fp16_vals = [_]u16{ 0x3C01, 0x3C03, 0x0001, 0xBC05 };
    var src_b: [8]u8 = undefined;
    var dst_b: [8]u8 = undefined;
    for (fp16_vals, 0..) |v, i| std.mem.writeInt(u16, src_b[i * 2 ..][0..2], v, .little);
    dmh.copyTensorBytes(&dst_b, &src_b, .f16, false, .f16);
    try std.testing.expectEqualSlices(u8, &src_b, &dst_b);

    var pipes: dm.Day0Pipelines = .{};
    pipes.linear_specs[0] = .{ .is_quant = true, .format = .mlx_affine, .bits = 4, .group = 64, .k = 2048, .n = 2048, .target_idx = 0 };
    pipes.linear_specs[1] = .{ .is_quant = true, .format = .mlx_affine, .bits = 8, .group = 64, .k = 2048, .n = 32000, .target_idx = 1 };
    pipes.linear_count = 2;
    try std.testing.expectEqual(@as(?usize, 0), pipes.findQuantTarget(.mlx_affine, 4, 64, 2048, 2048));
    try std.testing.expectEqual(@as(?usize, 1), pipes.findQuantTarget(.mlx_affine, 8, 64, 2048, 32000));
    try std.testing.expectEqual(@as(?usize, null), pipes.findQuantTarget(.mlx_affine, 2, 64, 2048, 2048));

    var refs: std.StringHashMapUnmanaged(dmh.UploadedTensor) = .empty;
    defer refs.deinit(a);
    const dummy = gpu.BufferRef{ .gpu_addr = 0x10000 };
    try refs.put(a, "layers.0.input_layernorm.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 1, .shape = .{ 128, 0, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.post_attention_layernorm.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 1, .shape = .{ 128, 0, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.self_attn.qkv_proj.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 2, .shape = .{ 256, 128, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.self_attn.qkv_proj.bias", .{ .ref = .{ .gpu_addr = 0x20000 }, .dtype = .bf16, .rank = 1, .shape = .{ 256, 0, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.self_attn.o_proj.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 2, .shape = .{ 128, 128, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.self_attn.q_norm.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 1, .shape = .{ 128, 0, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.self_attn.k_norm.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 1, .shape = .{ 64, 0, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.mlp.gate_up_proj.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 2, .shape = .{ 512, 128, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.mlp.gate_up_proj.bias", .{ .ref = .{ .gpu_addr = 0x30000 }, .dtype = .bf16, .rank = 1, .shape = .{ 512, 0, 0, 0, 0, 0 } });
    try refs.put(a, "layers.0.mlp.down_proj.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 2, .shape = .{ 128, 256, 0, 0, 0, 0 } });

    const ac: admit.Config = .{
        .hidden = 128,
        .intermediate = 256,
        .layers = 1,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 32,
        .vocab = 1024,
        .max_pos = 2048,
        .eps = 1e-6,
        .rope_theta = 10000.0,
        .act = .silu,
    };
    var cfg = dmh.configFromAdmit(ac);
    var why: []const u8 = "";
    const layers = try dmh.wireLayers(a, ac, &cfg, &refs, &why);
    defer a.free(layers);
    try std.testing.expect(cfg.q_norm_full);
    try std.testing.expectEqual(@as(u64, 0x20000), layers[0].q_b.?.gpu_addr);
    try std.testing.expectEqual(@as(u64, 0x20000 + 128 * 2), layers[0].k_b.?.gpu_addr);
    try std.testing.expectEqual(@as(u64, 0x20000 + 192 * 2), layers[0].v_b.?.gpu_addr);
    try std.testing.expectEqual(@as(u64, 0x30000), layers[0].gate_b.?.gpu_addr);
    try std.testing.expectEqual(@as(u64, 0x30000 + 256 * 2), layers[0].up_b.?.gpu_addr);

    try refs.put(a, "layers.0.self_attn.q_proj.weight", .{ .ref = dummy, .dtype = .bf16, .rank = 2, .shape = .{ 256, 128, 0, 0, 0, 0 } });
    try std.testing.expectError(error.UnsupportedDay0Model, dmh.wireLayers(a, ac, &cfg, &refs, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, "doubled q_proj") != null);
}
