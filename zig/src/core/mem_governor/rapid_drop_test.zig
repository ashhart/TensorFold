//! Host tests for rapid-RAM-drop cooldown (>=12%/15s -> 60s hold) and 3-gate hysteretic slot retirement.
const std = @import("std");
const testing = std.testing;
const mg = @import("mem_governor.zig");

fn telUsed(total: u64, used: u64) mg.MemoryTelemetry {
    return .{ .total_budget_bytes = total, .active_kv_bytes = used };
}

test "rapid-RAM-drop cooldown triggers on >=12% drop within 15s and holds for 60s healthy recovery" {
    const gpa = testing.allocator;
    const total: u64 = 100_000;
    var gov = try mg.Governor.init(.{
        .enabled = true,
        .total_budget_bytes = total,
        .rapid_drop = mg.RapidDropConfig.active(),
    });
    defer gov.deinit(gpa);

    // Baseline 40% used (60% free) at t=0.
    const o0 = try gov.observeRapidDrop(gpa, 0, telUsed(total, 40_000));
    try testing.expect(!o0.triggered and !o0.cooldown_active);

    // 10% drop at t=5s is below 12% threshold: no cooldown.
    const o1 = try gov.observeRapidDrop(gpa, 5_000, telUsed(total, 50_000));
    try testing.expect(!o1.triggered and !o1.cooldown_active);

    // 13% total drop from t=0 peak within 14s triggers 60s cooldown hold.
    const o2 = try gov.observeRapidDrop(gpa, 14_000, telUsed(total, 53_000));
    try testing.expect(o2.triggered);
    try testing.expect(o2.cooldown_active);
    try testing.expectEqual(@as(u16, 1_300), o2.drop_bps);
    try testing.expectEqual(@as(u64, 60_000), o2.remaining_hold_ms);

    // New prefill admission receives 503 with rapid_ram_drop_cooldown; decode continuation stays admitted.
    const prefill_req = mg.AdmissionRequest{ .kind = .prefill, .estimated_bytes = 1_000 };
    const rej = gov.checkAdmissionWithTelemetry(prefill_req, telUsed(total, 53_000));
    try testing.expect(!rej.isAdmitted());
    try testing.expectEqual(mg.BackpressureReason.rapid_ram_drop_cooldown, rej.reject.reason);
    try testing.expectEqual(@as(u32, 60), rej.reject.retry_after_seconds);

    const dec = gov.checkAdmissionWithTelemetry(.{ .kind = .decode_continuation }, telUsed(total, 53_000));
    try testing.expect(dec.isAdmitted());

    // Healthy sample at t=20s starts the 60s recovery clock; unhealthy spike at t=50s resets it.
    const h1 = try gov.observeRapidDrop(gpa, 20_000, telUsed(total, 50_000));
    try testing.expect(h1.cooldown_active);
    try testing.expectEqual(@as(u64, 60_000), h1.remaining_hold_ms);

    const spike = try gov.observeRapidDrop(gpa, 50_000, telUsed(total, 80_000));
    try testing.expect(spike.cooldown_active);
    try testing.expectEqual(@as(u64, 60_000), spike.remaining_hold_ms);

    // Healthy again at t=55s; still held at t=114.999s; clears at t=115s (full 60s healthy).
    _ = try gov.observeRapidDrop(gpa, 55_000, telUsed(total, 50_000));
    const almost = try gov.observeRapidDrop(gpa, 114_999, telUsed(total, 50_000));
    try testing.expect(almost.cooldown_active);
    try testing.expectEqual(@as(u64, 1), almost.remaining_hold_ms);

    const clear = try gov.observeRapidDrop(gpa, 115_000, telUsed(total, 50_000));
    try testing.expect(!clear.cooldown_active);
    try testing.expect(clear.recovered);
    const cleared_req = mg.AdmissionRequest{ .kind = .prefill, .estimated_bytes = 1_000 };
    try testing.expect(gov.checkAdmissionWithTelemetry(cleared_req, telUsed(total, 50_000)).isAdmitted());
}

test "3-gate hysteretic slot retirement blocks thrashing and retires oldest confirmed victims cleanly" {
    var ctrl = try mg.SlotRetireController.init(.{
        .arm_pressure_bps = 8_000,
        .disarm_pressure_bps = 7_000,
        .disarm_dwell_ticks = 2,
        .min_residency_ms = 10_000,
        .min_idle_ms = 5_000,
        .min_resident_slots = 1,
        .confirm_ticks = 3,
        .retire_cooldown_ms = 15_000,
        .max_retire_per_window = 1,
    });

    var cands = [_]mg.SlotCandidate{
        .{ .slot_id = 1, .bytes = 4096, .created_ms = 0, .last_used_ms = 1_000 },
        .{ .slot_id = 2, .bytes = 4096, .created_ms = 0, .last_used_ms = 2_000 },
        .{ .slot_id = 3, .bytes = 4096, .created_ms = 19_000, .last_used_ms = 19_000 },
        .{ .slot_id = 4, .bytes = 4096, .created_ms = 0, .last_used_ms = 500, .active_decode = true },
    };
    var out: [4]u64 = undefined;

    // Gate 1 disarmed below 80%: nothing retires.
    const d0 = ctrl.evaluate(20_000, 7_500, &cands, &out);
    try testing.expect(!d0.armed);
    try testing.expectEqual(@as(usize, 0), d0.retired_count);

    // Gate 1 arms at 82%, but Gate 3 requires 3 consecutive confirmation ticks.
    const d1 = ctrl.evaluate(20_000, 8_200, &cands, &out);
    try testing.expect(d1.armed);
    try testing.expectEqual(@as(usize, 0), d1.retired_count);
    try testing.expectEqual(@as(u32, 2), d1.blocked_gate2);

    const d2 = ctrl.evaluate(21_000, 8_200, &cands, &out);
    try testing.expectEqual(@as(usize, 0), d2.retired_count);

    // Touching slot 1 before tick 3 resets its streak via Gate 2 (idle < 5s), so slot 2 retires instead.
    cands[0].last_used_ms = 21_500;
    const d3 = ctrl.evaluate(22_000, 8_200, &cands, &out);
    try testing.expectEqual(@as(usize, 1), d3.retired_count);
    try testing.expectEqual(@as(u64, 2), out[0]);
    try testing.expectEqual(@as(u64, 4096), d3.reclaimed_bytes);

    // Same cooldown window blocks any second retirement (max_retire_per_window = 1).
    const d4 = ctrl.evaluate(23_000, 8_200, &cands, &out);
    try testing.expectEqual(@as(usize, 0), d4.retired_count);

    // Gate 1 stays armed for 1 tick below 70% (dwell=2), then disarms on tick 2 and resets streaks.
    const d5 = ctrl.evaluate(24_000, 6_500, &cands, &out);
    try testing.expect(d5.armed);
    const d6 = ctrl.evaluate(25_000, 6_500, &cands, &out);
    try testing.expect(!d6.armed);
    for (cands) |c| try testing.expectEqual(@as(u32, 0), c.eligible_streak);
}

test "exact monotonic deque detects 10 Hz, 50 Hz, 100 Hz, and 1000 Hz drops with zero false triggers" {
    const gpa = testing.allocator;
    const total: u64 = 100_000;

    // 10 Hz partial-boundary witness: 0ms->70k, 100ms->69k, 200..15000ms->68k, 15100ms->57k.
    var g10 = try mg.RapidDropGuard.init(mg.RapidDropConfig.active());
    defer g10.deinit(gpa);
    _ = try g10.observe(gpa, 0, telUsed(total, 30_000));
    _ = try g10.observe(gpa, 100, telUsed(total, 31_000));
    var ts10: u64 = 200;
    while (ts10 <= 15_000) : (ts10 += 100) {
        const mid = try g10.observe(gpa, ts10, telUsed(total, 32_000));
        try testing.expect(!mid.triggered);
    }
    const hit10 = try g10.observe(gpa, 15_100, telUsed(total, 43_000));
    try testing.expectEqual(@as(u16, 1_200), hit10.drop_bps);
    try testing.expect(hit10.triggered);

    // 50 Hz partial-boundary witness: 0ms->70k, 20ms->69k, 40..15000ms->68k, 15020ms->57k.
    var g50 = try mg.RapidDropGuard.init(mg.RapidDropConfig.active());
    defer g50.deinit(gpa);
    _ = try g50.observe(gpa, 0, telUsed(total, 30_000));
    _ = try g50.observe(gpa, 20, telUsed(total, 31_000));
    var ts50: u64 = 40;
    while (ts50 <= 15_000) : (ts50 += 20) {
        const mid = try g50.observe(gpa, ts50, telUsed(total, 32_000));
        try testing.expect(!mid.triggered);
    }
    const hit50 = try g50.observe(gpa, 15_020, telUsed(total, 43_000));
    try testing.expectEqual(@as(u16, 1_200), hit50.drop_bps);
    try testing.expect(hit50.triggered);

    // Witness 1: i=0..256 at 10ms intervals, free=70000-i, then (17550ms, 57745) -> exact 1200 bps.
    var w1 = try mg.RapidDropGuard.init(mg.RapidDropConfig.active());
    defer w1.deinit(gpa);
    for (0..257) |i| {
        const u: u64 = 30_000 + @as(u64, i);
        const o = try w1.observe(gpa, @as(u64, i) * 10, telUsed(total, u));
        try testing.expect(!o.triggered);
    }
    const w1_hit = try w1.observe(gpa, 17_550, telUsed(total, total - 57_745));
    try testing.expectEqual(@as(u16, 1_200), w1_hit.drop_bps);
    try testing.expect(w1_hit.triggered);

    // Witness 2: continuous 100 Hz i=0..1754, free=70000-i, then (17550ms, 57745) -> exact 1200 bps.
    var w2 = try mg.RapidDropGuard.init(mg.RapidDropConfig.active());
    defer w2.deinit(gpa);
    for (0..1_755) |i| {
        const u: u64 = 30_000 + @as(u64, i);
        const o = try w2.observe(gpa, @as(u64, i) * 10, telUsed(total, u));
        try testing.expect(!o.triggered);
    }
    const w2_hit = try w2.observe(gpa, 17_550, telUsed(total, total - 57_745));
    try testing.expectEqual(@as(u16, 1_200), w2_hit.drop_bps);
    try testing.expect(w2_hit.triggered);

    // 1000 Hz slow drift (9% per 15s = 600 bytes/s -> 0.6 bytes/ms -> 3 bytes every 5ms) must not trigger.
    var g_slow = try mg.RapidDropGuard.init(mg.RapidDropConfig.active());
    defer g_slow.deinit(gpa);
    for (0..30_001) |ms| {
        const used: u64 = 10_000 + (@as(u64, ms) * 3) / 5;
        const o = try g_slow.observe(gpa, @as(u64, ms), telUsed(total, used));
        try testing.expect(!o.triggered);
        try testing.expect(!o.cooldown_active);
    }
}

test "monotonic deque matches brute-force full-history oracle bit-for-bit across 2000 random samples" {
    const gpa = testing.allocator;
    const total: u64 = 100_000;
    var guard = try mg.RapidDropGuard.init(mg.RapidDropConfig.active());
    defer guard.deinit(gpa);

    const Hist = struct { ts: u64, free: u64 };
    var history = try gpa.alloc(Hist, 2_000);
    defer gpa.free(history);

    var prng: u64 = 0x517cc1b727220a95;
    var ts: u64 = 0;
    var used: u64 = 35_000;
    for (0..history.len) |idx| {
        prng = prng *% 6364136223846793005 +% 1442695040888963407;
        // Mix zero-delta timestamps, 10ms, 50ms, and 200ms steps.
        ts += switch (prng & 3) {
            0 => 0,
            1 => 10,
            2 => 50,
            else => 200,
        };
        const delta: i64 = @as(i64, @intCast((prng >> 16) % 2_401)) - 1_200;
        const next_used_i = @min(@max(@as(i64, @intCast(used)) + delta, 10_000), 90_000);
        used = @intCast(next_used_i);
        const free = total - used;
        history[idx] = .{ .ts = ts, .free = free };

        const cutoff = ts -| 15_000;
        var oracle_peak: u64 = free;
        for (history[0 .. idx + 1]) |h| {
            if (h.ts >= cutoff) oracle_peak = @max(oracle_peak, h.free);
        }
        const oracle_bps = mg.ratioBps(oracle_peak -| free, total);
        const out = try guard.observe(gpa, ts, telUsed(total, used));
        try testing.expectEqual(oracle_bps, out.drop_bps);
    }

    // Verify atomic OOM safety on FailingAllocator when spill growth fails.
    var failing = testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    var g_oom = try mg.RapidDropGuard.init(mg.RapidDropConfig.active());
    defer g_oom.deinit(failing.allocator());
    for (0..mg.rapid_drop.inline_deque_capacity) |i| {
        _ = try g_oom.observe(failing.allocator(), @as(u64, i) * 10, telUsed(total, 20_000 + @as(u64, i)));
    }
    try testing.expectError(
        error.OutOfMemory,
        g_oom.observe(failing.allocator(), 1_000, telUsed(total, 20_100)),
    );
    try testing.expectEqual(@as(u64, (mg.rapid_drop.inline_deque_capacity - 1) * 10), g_oom.last_ts_ms);
}
