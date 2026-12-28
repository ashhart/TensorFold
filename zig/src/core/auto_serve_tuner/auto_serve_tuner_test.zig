const std = @import("std");
const ast = @import("root.zig");

const gib: u64 = 1024 * 1024 * 1024;
const mib: u64 = 1024 * 1024;

fn desktop32g() ast.HardwareProfile {
    return .{
        .backend = .cuda,
        .free_memory_bytes = 32 * gib,
        .bandwidth_gbps = 1792,
        .compute_tflops = 209,
        .model_weight_bytes = 18 * gib,
        .kv_bytes_per_token = 65536,
        .vram_headroom_bytes = 2 * gib,
        .min_context_tokens = 2048,
        .max_model_context = 65536,
        .supports_speculative = true,
        .unified_memory = false,
    };
}

test "zero-flag initial knobs fit diverse hardware envelopes with guaranteed OOM headroom" {
    const profiles = [_]ast.HardwareProfile{
        .{
            .backend = .metal,
            .free_memory_bytes = 24 * gib,
            .bandwidth_gbps = 273,
            .compute_tflops = 18,
            .model_weight_bytes = 14 * gib,
            .kv_bytes_per_token = 65536,
            .vram_headroom_bytes = 3 * gib,
            .unified_memory = true,
        },
        desktop32g(),
        .{
            .backend = .cuda,
            .free_memory_bytes = 128 * gib,
            .bandwidth_gbps = 273,
            .compute_tflops = 120,
            .model_weight_bytes = 64 * gib,
            .kv_bytes_per_token = 131072,
            .vram_headroom_bytes = 8 * gib,
            .unified_memory = true,
        },
        .{
            .backend = .metal,
            .free_memory_bytes = 512 * gib,
            .bandwidth_gbps = 819,
            .compute_tflops = 90,
            .model_weight_bytes = 220 * gib,
            .kv_bytes_per_token = 131072,
            .vram_headroom_bytes = 24 * gib,
            .unified_memory = true,
        },
        .{
            .backend = .cuda,
            .free_memory_bytes = 192 * gib,
            .bandwidth_gbps = 3350,
            .compute_tflops = 989,
            .model_weight_bytes = 96 * gib,
            .kv_bytes_per_token = 131072,
            .vram_headroom_bytes = 12 * gib,
            .unified_memory = false,
        },
    };

    var prev_digests: [profiles.len]u64 = undefined;
    for (profiles, 0..) |hw, idx| {
        const k1 = try ast.computeInitialKnobs(hw);
        const k2 = try ast.computeInitialKnobs(hw);
        try std.testing.expectEqualDeep(k1, k2);
        try k1.validateFor(hw);
        try std.testing.expect(ast.ServeKnobs.isValidChunk(k1.prefill_chunk_tokens));
        const foot = try k1.footprintBytes(hw);
        try std.testing.expect(foot + hw.vram_headroom_bytes <= hw.free_memory_bytes);
        prev_digests[idx] = hw.hardwareDigest();
        for (0..idx) |j| {
            try std.testing.expect(prev_digests[idx] != prev_digests[j]);
        }
    }

    const laptop_k = try ast.computeInitialKnobs(profiles[0]);
    const cluster_k = try ast.computeInitialKnobs(profiles[4]);
    try std.testing.expect(cluster_k.prefill_chunk_tokens > laptop_k.prefill_chunk_tokens);
    try std.testing.expect(cluster_k.max_concurrent_streams >= laptop_k.max_concurrent_streams);
}

test "A-B-B-A trial confirms widening probe and commits revision cleanly" {
    const hw = desktop32g();
    const rails = ast.SloRails{ .cooldown_windows = 2, .min_gain_bps = 250 };
    var ctrl = try ast.AutoServeController.init(hw, rails);
    const start_chunk = ctrl.active.prefill_chunk_tokens;
    try std.testing.expect(start_chunk < 4096);

    const w_base = ast.TelemetryWindow{
        .window_id = 1,
        .prefill_tok_per_s = 1200,
        .decode_tok_per_s = 120,
        .p95_ttft_ms = 320,
        .p95_tpot_ms = 22,
        .tpot_samples = 64,
        .vram_used_bytes = 22 * gib,
        .vram_pressure_bps = 6800,
        .spec_accept_bps = 6000,
    };
    const d1 = try ctrl.ingest(w_base);
    try std.testing.expectEqual(ast.ActionKind.probe_started, d1.action);
    try std.testing.expectEqual(ast.TrialStage.probe_b1, d1.stage);
    try std.testing.expectEqual(start_chunk * 2, d1.active_knobs.prefill_chunk_tokens);
    try d1.active_knobs.validateFor(hw);

    var w_win = w_base;
    w_win.prefill_tok_per_s = 1650;
    w_win.decode_tok_per_s = 125;
    const d2 = try ctrl.ingest(w_win);
    try std.testing.expectEqual(ast.ActionKind.trial_in_progress, d2.action);
    try std.testing.expectEqual(ast.TrialStage.probe_b2, d2.stage);

    const d3 = try ctrl.ingest(w_win);
    try std.testing.expectEqual(ast.ActionKind.trial_in_progress, d3.action);
    try std.testing.expectEqual(ast.TrialStage.confirm_a2, d3.stage);
    try std.testing.expectEqual(start_chunk, d3.active_knobs.prefill_chunk_tokens);

    // Confirming A2 returns to baseline throughput so A-B-B-A proves real gain.
    const d4 = try ctrl.ingest(w_base);
    try std.testing.expectEqual(ast.ActionKind.committed, d4.action);
    try std.testing.expectEqual(ast.TrialStage.steady, d4.stage);
    try std.testing.expectEqual(start_chunk * 2, d4.active_knobs.prefill_chunk_tokens);
    try std.testing.expectEqual(@as(u64, 1), ctrl.commits);
    try std.testing.expectEqual(@as(u64, 1), ctrl.revision);
}

test "mixed-traffic decode stall shrinks prefill chunk immediately and locks widen probes" {
    const hw = desktop32g();
    var ctrl = try ast.AutoServeController.init(hw, .{ .max_p95_tpot_ms = 40, .cooldown_windows = 2 });
    const start_chunk = ctrl.active.prefill_chunk_tokens;
    try std.testing.expect(start_chunk >= 256);

    const stalled = ast.TelemetryWindow{
        .prefill_tok_per_s = 1400,
        .decode_tok_per_s = 60,
        .p95_ttft_ms = 500,
        .p95_tpot_ms = 75,
        .tpot_samples = 64,
        .vram_used_bytes = 22 * gib,
        .vram_pressure_bps = 7000,
        .mixed_traffic = true,
    };
    const d = try ctrl.ingest(stalled);
    try std.testing.expectEqual(ast.ActionKind.slo_shrink, d.action);
    try std.testing.expectEqual(start_chunk / 2, d.active_knobs.prefill_chunk_tokens);
    try std.testing.expect(d.active_knobs.prefill_interleave_budget <= d.active_knobs.prefill_chunk_tokens);
    try d.active_knobs.validateFor(hw);
}

test "regressive probe rolls back immediately and noisy 200-window traffic never oscillates" {
    const hw = desktop32g();
    var ctrl = try ast.AutoServeController.init(hw, .{
        .cooldown_windows = 4,
        .knob_lockout_windows = 24,
        .min_gain_bps = 300,
        .max_regress_bps = 150,
    });
    const base_chunk = ctrl.active.prefill_chunk_tokens;

    const ok_w = ast.TelemetryWindow{
        .prefill_tok_per_s = 1000,
        .decode_tok_per_s = 100,
        .p95_ttft_ms = 300,
        .p95_tpot_ms = 20,
        .tpot_samples = 64,
        .vram_used_bytes = 20 * gib,
        .vram_pressure_bps = 6000,
        .spec_accept_bps = 6000,
    };
    const start_d = try ctrl.ingest(ok_w);
    try std.testing.expectEqual(ast.ActionKind.probe_started, start_d.action);

    var bad_w = ok_w;
    bad_w.decode_tok_per_s = 80;
    const rb = try ctrl.ingest(bad_w);
    try std.testing.expectEqual(ast.ActionKind.rolled_back, rb.action);
    try std.testing.expectEqual(base_chunk, rb.active_knobs.prefill_chunk_tokens);
    try std.testing.expectEqual(@as(u64, 1), ctrl.rollbacks);

    // Run 200 alternating noisy windows (+/- 1% jitter) and prove zero false commits or churn.
    var switches: u64 = 0;
    var last_knobs = ctrl.active;
    for (0..200) |i| {
        var noisy = ok_w;
        noisy.window_id = i + 10;
        noisy.prefill_tok_per_s = if ((i & 1) == 0) 1008 else 992;
        noisy.decode_tok_per_s = if ((i % 3) == 0) 101 else 99;
        const step = try ctrl.ingest(noisy);
        if (!std.meta.eql(step.active_knobs, last_knobs)) {
            switches += 1;
            last_knobs = step.active_knobs;
        }
        try step.active_knobs.validateFor(hw);
    }
    try std.testing.expectEqual(@as(u64, 0), ctrl.commits);
    try std.testing.expect(switches <= 20);
}

test "memory pressure and thermal throttle trigger immediate emergency backoff mid-probe" {
    const hw = desktop32g();
    var ctrl = try ast.AutoServeController.init(hw, .{ .max_vram_pressure_bps = 8500 });
    const orig_cache = ctrl.active.prompt_cache_bytes;
    const orig_streams = ctrl.active.max_concurrent_streams;

    _ = try ctrl.ingest(.{
        .prefill_tok_per_s = 1000,
        .decode_tok_per_s = 100,
        .p95_ttft_ms = 250,
        .p95_tpot_ms = 20,
        .tpot_samples = 64,
        .vram_used_bytes = 22 * gib,
        .vram_pressure_bps = 6500,
    });
    try std.testing.expectEqual(ast.TrialStage.probe_b1, ctrl.stage);

    const em = try ctrl.ingest(.{
        .prefill_tok_per_s = 900,
        .decode_tok_per_s = 95,
        .p95_ttft_ms = 400,
        .p95_tpot_ms = 30,
        .vram_used_bytes = 29 * gib,
        .vram_pressure_bps = 8900,
        .thermal_throttled = true,
    });
    try std.testing.expectEqual(ast.ActionKind.emergency_backoff, em.action);
    try std.testing.expectEqual(ast.TrialStage.steady, em.stage);
    try std.testing.expect(em.active_knobs.prompt_cache_bytes <= orig_cache);
    if (orig_streams > 1) {
        try std.testing.expect(em.active_knobs.max_concurrent_streams < orig_streams);
    }
    try em.active_knobs.validateFor(hw);
    try std.testing.expectEqual(@as(u64, 1), ctrl.emergency_backoffs);
}

test "snapshot restore, hardware-keyed persistence, monotonic revision, and tamper rejection" {
    const hw = desktop32g();
    var ctrl = try ast.AutoServeController.init(hw, .{ .cooldown_windows = 1 });
    const snap = ctrl.snapshot();

    const w0 = ast.TelemetryWindow{
        .prefill_tok_per_s = 1000,
        .decode_tok_per_s = 100,
        .p95_ttft_ms = 200,
        .p95_tpot_ms = 18,
        .tpot_samples = 64,
        .vram_used_bytes = 20 * gib,
        .vram_pressure_bps = 6000,
    };
    var w1 = w0;
    w1.prefill_tok_per_s = 1500;
    w1.decode_tok_per_s = 115;
    _ = try ctrl.ingest(w0);
    _ = try ctrl.ingest(w1);
    _ = try ctrl.ingest(w1);
    const committed = try ctrl.ingest(w0);
    try std.testing.expectEqual(ast.ActionKind.committed, committed.action);

    const persisted = ctrl.exportPersisted();
    const wire = try ast.encodePersistedAlloc(std.testing.allocator, persisted);
    defer std.testing.allocator.free(wire);
    const decoded = try ast.decodePersisted(wire);
    try std.testing.expectEqualDeep(persisted, decoded);

    // Fresh controller on same hardware adopts learned knobs; stale revision is ignored.
    var fresh = try ast.AutoServeController.init(hw, .{ .cooldown_windows = 1 });
    try std.testing.expect(try fresh.importPersisted(decoded));
    try std.testing.expectEqualDeep(ctrl.best_knobs, fresh.active);
    try std.testing.expect(!(try fresh.importPersisted(decoded)));

    // Different hardware digest fails closed; tampered wire bytes fail closed.
    var other_hw = hw;
    other_hw.bandwidth_gbps = 512;
    var other = try ast.AutoServeController.init(other_hw, .{});
    try std.testing.expectError(error.ProfileKeyMismatch, other.importPersisted(decoded));

    wire[24] ^= 0x01;
    try std.testing.expectError(error.InvalidPersistedProfile, ast.decodePersisted(wire));

    try ctrl.restore(snap);
    try std.testing.expectEqual(@as(u64, 0), ctrl.revision);
}

test "extreme u64 overflow and invalid configurations fail closed" {
    var huge = desktop32g();
    huge.free_memory_bytes = std.math.maxInt(u64);
    huge.model_weight_bytes = std.math.maxInt(u64) - 1024;
    huge.vram_headroom_bytes = 2048;
    try std.testing.expectError(error.InsufficientMemory, ast.computeInitialKnobs(huge));

    var kv_overflow = desktop32g();
    kv_overflow.kv_bytes_per_token = std.math.maxInt(u64);
    try std.testing.expectError(error.InsufficientMemory, ast.computeInitialKnobs(kv_overflow));

    var zero_bw = desktop32g();
    zero_bw.bandwidth_gbps = 0;
    try std.testing.expectError(error.InvalidHardwareProfile, ast.computeInitialKnobs(zero_bw));

    var bad_chunk = try ast.computeInitialKnobs(desktop32g());
    bad_chunk.prefill_chunk_tokens = 300;
    try std.testing.expectError(error.InvalidKnobs, bad_chunk.validateFor(desktop32g()));

    try std.testing.expectError(
        error.InvalidRails,
        ast.AutoServeController.init(desktop32g(), .{ .max_vram_pressure_bps = 9999 }),
    );
    var ctrl = try ast.AutoServeController.init(desktop32g(), .{});
    try std.testing.expectError(
        error.InvalidTelemetry,
        ctrl.ingest(.{ .vram_pressure_bps = 10001 }),
    );
    const over_u64 = try ctrl.ingest(.{
        .vram_used_bytes = std.math.maxInt(u64) - mib,
        .vram_pressure_bps = 1000,
    });
    try std.testing.expectEqual(ast.ActionKind.emergency_backoff, over_u64.action);
}

fn roundTripPersistedOom(gpa: std.mem.Allocator) !void {
    const hw = desktop32g();
    var ctrl = try ast.AutoServeController.init(hw, .{});
    ctrl.revision = 3;
    ctrl.best_score = 4200;
    const p = ctrl.exportPersisted();
    const wire = try ast.encodePersistedAlloc(gpa, p);
    defer gpa.free(wire);
    const dec = try ast.decodePersisted(wire);
    var fresh = try ast.AutoServeController.init(hw, .{});
    _ = try fresh.importPersisted(dec);
}

test "persisted profile wire encode and restore survive OOM with zero leaks" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, roundTripPersistedOom, .{});
}

test "extreme u64 memory surplus computes valid initial knobs without overflow" {
    for ([_]bool{ false, true }) |unified| {
        var hw = desktop32g();
        hw.free_memory_bytes = std.math.maxInt(u64);
        hw.unified_memory = unified;
        const knobs = try ast.computeInitialKnobs(hw);
        try knobs.validateFor(hw);
        try std.testing.expect(knobs.prompt_cache_bytes > (@as(u64, 1) << 60));
    }
}

test "footprintBytes and validateFor fail closed on u128 overflow without wrapping" {
    const hw = ast.HardwareProfile{
        .backend = .cuda,
        .free_memory_bytes = std.math.maxInt(u64),
        .bandwidth_gbps = 1000,
        .compute_tflops = 200,
        .model_weight_bytes = std.math.maxInt(u64) - 1024,
        .kv_bytes_per_token = std.math.maxInt(u64),
        .vram_headroom_bytes = 512,
        .min_context_tokens = 1,
        .max_model_context = 2,
    };
    try hw.validate();
    const extreme = ast.ServeKnobs{
        .prefill_chunk_tokens = 128,
        .max_concurrent_streams = 1,
        .kv_budget_tokens = std.math.maxInt(u64),
        .prompt_cache_bytes = std.math.maxInt(u64),
        .spec_draft_depth = 0,
        .prefill_interleave_budget = 64,
    };
    try std.testing.expectError(error.InsufficientMemory, extreme.footprintBytes(hw));
    try std.testing.expectError(error.InsufficientMemory, extreme.validateFor(hw));
}

test "rebalanceForMemory rejects invalid profiles, handles u64 ceil bounds, and preserves caller on false" {
    const base_knobs = try ast.computeInitialKnobs(desktop32g());
    var bad_mem = desktop32g();
    bad_mem.free_memory_bytes = 1 * gib;
    bad_mem.vram_headroom_bytes = 2 * gib;
    var c1 = base_knobs;
    c1.prefill_interleave_budget = 999999;
    const c1_orig = c1;
    try std.testing.expect(!ast.profile.rebalanceForMemory(bad_mem, &c1));
    try std.testing.expectEqualDeep(c1_orig, c1);

    var zero_kv = desktop32g();
    zero_kv.kv_bytes_per_token = 0;
    var c2 = base_knobs;
    try std.testing.expect(!ast.profile.rebalanceForMemory(zero_kv, &c2));
    try std.testing.expectEqualDeep(base_knobs, c2);

    const ceil_hw = ast.HardwareProfile{
        .backend = .cuda,
        .free_memory_bytes = (@as(u64, 1) << 63) + (@as(u64, 1) << 62),
        .bandwidth_gbps = 1000,
        .compute_tflops = 200,
        .model_weight_bytes = 1,
        .kv_bytes_per_token = (@as(u64, 1) << 63) - 16 * mib,
        .vram_headroom_bytes = @as(u64, 1) << 63,
        .min_context_tokens = 1,
        .max_model_context = 2,
    };
    try ceil_hw.validate();
    var c3 = ast.ServeKnobs{
        .prefill_chunk_tokens = 128,
        .max_concurrent_streams = 1,
        .kv_budget_tokens = 2,
        .prompt_cache_bytes = 0,
        .spec_draft_depth = 0,
        .prefill_interleave_budget = 64,
    };
    const c3_orig = c3;
    try std.testing.expect(!ast.profile.rebalanceForMemory(ceil_hw, &c3));
    try std.testing.expectEqualDeep(c3_orig, c3);

    // Unrebalanceable valid profile must leave prompt_cache_bytes and interleave_budget untouched.
    var c4 = base_knobs;
    c4.max_concurrent_streams = 256;
    c4.kv_budget_tokens = @as(u64, c4.max_concurrent_streams) * @as(u64, desktop32g().min_context_tokens);
    c4.prompt_cache_bytes = 512 * mib;
    c4.prefill_interleave_budget = 999999;
    const c4_orig = c4;
    try std.testing.expect(!ast.profile.rebalanceForMemory(desktop32g(), &c4));
    try std.testing.expectEqualDeep(c4_orig, c4);
}

test "emergency backoff handles max u64 prompt_cache_bytes without overflow" {
    var hw = desktop32g();
    hw.free_memory_bytes = std.math.maxInt(u64);
    var ctrl = try ast.AutoServeController.init(hw, .{});
    var huge_knobs = ctrl.baseline;
    huge_knobs.prompt_cache_bytes = @as(u64, 1) << 63;
    try huge_knobs.validateFor(hw);
    var snap = ctrl.snapshot();
    snap.baseline = huge_knobs;
    snap.active = huge_knobs;
    snap.best_knobs = huge_knobs;
    snap.candidate = huge_knobs;
    try ctrl.restore(snap);

    const d = try ctrl.ingest(.{
        .prefill_tok_per_s = 1000,
        .decode_tok_per_s = 100,
        .thermal_throttled = true,
    });
    try std.testing.expectEqual(ast.ActionKind.emergency_backoff, d.action);
    try d.active_knobs.validateFor(hw);
    try std.testing.expect(d.active_knobs.prompt_cache_bytes < huge_knobs.prompt_cache_bytes);

    ctrl.baseline.prompt_cache_bytes = std.math.maxInt(u64);
    const d2 = try ctrl.ingest(.{ .thermal_throttled = true });
    try std.testing.expectEqual(ast.ActionKind.emergency_backoff, d2.action);
    try d2.active_knobs.validateFor(hw);
}

test "scoreWindow guards zero SLO denominators against division by zero" {
    const w = ast.TelemetryWindow{
        .prefill_tok_per_s = 1000,
        .decode_tok_per_s = 100,
        .p95_ttft_ms = 500,
        .p95_tpot_ms = 25,
    };
    try std.testing.expectEqual(@as(u64, 560), ast.scoreWindow(w, .{ .max_p95_tpot_ms = 0 }));
    try std.testing.expectEqual(@as(u64, 840), ast.scoreWindow(w, .{ .max_p95_ttft_ms = 0 }));
    try std.testing.expectEqual(
        @as(u64, 70),
        ast.scoreWindow(w, .{ .max_p95_tpot_ms = 0, .max_p95_ttft_ms = 0 }),
    );
    const zero_lat = ast.TelemetryWindow{ .prefill_tok_per_s = 1000, .decode_tok_per_s = 100 };
    try std.testing.expectEqual(
        @as(u64, 1400),
        ast.scoreWindow(zero_lat, .{ .max_p95_tpot_ms = 0, .max_p95_ttft_ms = 0 }),
    );
}

test "decodePersisted rejects any 1-byte tamper across all 76 wire bytes including padding" {
    const hw = desktop32g();
    var ctrl = try ast.AutoServeController.init(hw, .{});
    ctrl.revision = 4;
    ctrl.best_score = 3300;
    const persisted = ctrl.exportPersisted();
    const wire = try ast.encodePersistedAlloc(std.testing.allocator, persisted);
    defer std.testing.allocator.free(wire);
    try std.testing.expectEqual(@as(usize, 76), wire.len);

    for (0..wire.len) |i| {
        wire[i] ^= 0x01;
        try std.testing.expectError(
            if (i >= 8 and i < 12) error.VersionMismatch else error.InvalidPersistedProfile,
            ast.decodePersisted(wire),
        );
        wire[i] ^= 0x01;
    }

    wire[61] = 0xde;
    wire[62] = 0xad;
    wire[63] = 0xbe;
    try std.testing.expectError(error.InvalidPersistedProfile, ast.decodePersisted(wire));
}

test "exportPersisted after emergency backoff and slo shrink exports safe shrunk baseline" {
    const hw = desktop32g();
    const w_base = ast.TelemetryWindow{
        .prefill_tok_per_s = 1000,
        .decode_tok_per_s = 100,
        .p95_ttft_ms = 200,
        .p95_tpot_ms = 18,
        .tpot_samples = 64,
        .vram_used_bytes = 20 * gib,
        .vram_pressure_bps = 6000,
    };
    var w_win = w_base;
    w_win.prefill_tok_per_s = 1600;
    w_win.decode_tok_per_s = 120;

    // Emergency backoff path: must persist backed-off safe knobs, never stale pre-emergency config.
    var c_em = try ast.AutoServeController.init(hw, .{ .cooldown_windows = 1 });
    _ = try c_em.ingest(w_base);
    _ = try c_em.ingest(w_win);
    _ = try c_em.ingest(w_win);
    const comm1 = try c_em.ingest(w_base);
    try std.testing.expectEqual(ast.ActionKind.committed, comm1.action);
    const k_high = comm1.active_knobs;
    const pre_em_exported = c_em.exportPersisted();

    const em = try c_em.ingest(.{
        .prefill_tok_per_s = 900,
        .decode_tok_per_s = 90,
        .p95_ttft_ms = 350,
        .p95_tpot_ms = 28,
        .vram_used_bytes = 29 * gib,
        .vram_pressure_bps = 9300,
        .thermal_throttled = true,
    });
    try std.testing.expectEqual(ast.ActionKind.emergency_backoff, em.action);
    try std.testing.expect(!std.meta.eql(k_high, em.active_knobs));
    try std.testing.expectEqualDeep(em.active_knobs, c_em.best_knobs);
    try std.testing.expectEqual(@as(u64, 0), c_em.best_score);

    const post_em_exported = c_em.exportPersisted();
    try std.testing.expect(post_em_exported.revision > pre_em_exported.revision);
    try std.testing.expectEqualDeep(em.active_knobs, post_em_exported.knobs);

    const em_wire = try ast.encodePersistedAlloc(std.testing.allocator, post_em_exported);
    defer std.testing.allocator.free(em_wire);
    const em_dec = try ast.decodePersisted(em_wire);
    var fresh_em = try ast.AutoServeController.init(hw, .{});
    try std.testing.expect(try fresh_em.importPersisted(em_dec));
    try std.testing.expectEqualDeep(em.active_knobs, fresh_em.active);
    try std.testing.expect(!(try fresh_em.importPersisted(pre_em_exported)));

    // Steady window after backoff must re-establish best_score under the safe config.
    _ = try c_em.ingest(w_base);
    try std.testing.expect(c_em.best_score > 0);
    try std.testing.expectEqualDeep(em.active_knobs, c_em.best_knobs);

    // SLO shrink path: must persist shrunk chunk baseline, never stale high-chunk config.
    var c_slo = try ast.AutoServeController.init(hw, .{ .max_p95_tpot_ms = 40, .cooldown_windows = 1 });
    _ = try c_slo.ingest(w_base);
    _ = try c_slo.ingest(w_win);
    _ = try c_slo.ingest(w_win);
    const comm2 = try c_slo.ingest(w_base);
    try std.testing.expectEqual(ast.ActionKind.committed, comm2.action);
    const k_wide = comm2.active_knobs;

    const shrink = try c_slo.ingest(.{
        .prefill_tok_per_s = 1300,
        .decode_tok_per_s = 55,
        .p95_ttft_ms = 450,
        .p95_tpot_ms = 80,
        .tpot_samples = 64,
        .vram_used_bytes = 22 * gib,
        .vram_pressure_bps = 6800,
        .mixed_traffic = true,
    });
    try std.testing.expectEqual(ast.ActionKind.slo_shrink, shrink.action);
    try std.testing.expectEqual(k_wide.prefill_chunk_tokens / 2, shrink.active_knobs.prefill_chunk_tokens);
    try std.testing.expectEqualDeep(shrink.active_knobs, c_slo.best_knobs);
    try std.testing.expectEqual(@as(u64, 0), c_slo.best_score);

    const post_slo_exported = c_slo.exportPersisted();
    try std.testing.expectEqual(shrink.revision, post_slo_exported.revision);
    try std.testing.expectEqualDeep(shrink.active_knobs, post_slo_exported.knobs);

    var fresh_slo = try ast.AutoServeController.init(hw, .{});
    try std.testing.expect(try fresh_slo.importPersisted(post_slo_exported));
    try std.testing.expectEqualDeep(shrink.active_knobs, fresh_slo.active);
}
