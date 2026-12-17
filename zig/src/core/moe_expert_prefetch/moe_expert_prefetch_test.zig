//! Comprehensive host test suite for deterministic MoE lookahead expert prefetching.
const std = @import("std");
const config = @import("config.zig");
const prefetcher = @import("prefetcher.zig");

const PrefetchPolicy = config.PrefetchPolicy;
const PrefetchAction = config.PrefetchAction;
const ExpertPrefetcher = prefetcher.ExpertPrefetcher;

fn makePolicy() PrefetchPolicy {
    return .{
        .num_layers = 4,
        .num_experts = 8,
        .resident_vram_slots_per_layer = 2,
        .max_prefetch_per_step = 3,
        .step_byte_budget = 64 * 1024 * 1024,
        .expert_bytes = 32 * 1024 * 1024,
        .hysteresis_pin_ticks = 8,
        .aging_interval_ticks = 16,
    };
}

test "policy validation rejects invalid bounds and accepts boundary sizes" {
    const min_policy = PrefetchPolicy{
        .num_layers = 1,
        .num_experts = 1,
        .resident_vram_slots_per_layer = 1,
        .max_prefetch_per_step = 1,
        .step_byte_budget = 1,
        .expert_bytes = 1,
        .hysteresis_pin_ticks = 0,
        .aging_interval_ticks = 1,
    };
    try min_policy.validate();
    try std.testing.expectEqual(@as(u16, 1), min_policy.maxPrefetchesWithinBudget());

    const max_policy = PrefetchPolicy{
        .num_layers = config.max_layers,
        .num_experts = config.max_experts,
        .resident_vram_slots_per_layer = config.max_experts,
        .max_prefetch_per_step = config.max_prefetch_per_step_limit,
        .step_byte_budget = 1024 * 1024 * 1024,
        .expert_bytes = 16 * 1024 * 1024,
        .hysteresis_pin_ticks = 100,
        .aging_interval_ticks = 64,
    };
    try max_policy.validate();
    try std.testing.expectEqual(@as(u16, 32), max_policy.maxPrefetchesWithinBudget());

    var bad = makePolicy();
    bad.num_layers = 0;
    try std.testing.expectError(error.InvalidNumLayers, bad.validate());
    bad.num_layers = config.max_layers + 1;
    try std.testing.expectError(error.InvalidNumLayers, bad.validate());

    bad = makePolicy();
    bad.num_experts = 0;
    try std.testing.expectError(error.InvalidNumExperts, bad.validate());
    bad.num_experts = config.max_experts + 1;
    try std.testing.expectError(error.InvalidNumExperts, bad.validate());

    bad = makePolicy();
    bad.resident_vram_slots_per_layer = 0;
    try std.testing.expectError(error.InvalidResidentSlots, bad.validate());
    bad.resident_vram_slots_per_layer = bad.num_experts + 1;
    try std.testing.expectError(error.InvalidResidentSlots, bad.validate());

    bad = makePolicy();
    bad.max_prefetch_per_step = 0;
    try std.testing.expectError(error.InvalidMaxPrefetchPerStep, bad.validate());
    bad.max_prefetch_per_step = config.max_prefetch_per_step_limit + 1;
    try std.testing.expectError(error.InvalidMaxPrefetchPerStep, bad.validate());

    bad = makePolicy();
    bad.step_byte_budget = 0;
    try std.testing.expectError(error.InvalidStepByteBudget, bad.validate());

    bad = makePolicy();
    bad.expert_bytes = 0;
    try std.testing.expectError(error.InvalidExpertBytes, bad.validate());

    bad = makePolicy();
    bad.aging_interval_ticks = 0;
    try std.testing.expectError(error.InvalidAgingInterval, bad.validate());

    var tight = makePolicy();
    tight.step_byte_budget = 16 * 1024 * 1024;
    tight.expert_bytes = 32 * 1024 * 1024;
    try tight.validate();
    try std.testing.expectEqual(@as(u16, 0), tight.maxPrefetchesWithinBudget());
}

test "lookahead prefetch enforces byte and slot caps with canonical priority and duplicate handling" {
    var policy = makePolicy();
    policy.resident_vram_slots_per_layer = 3;
    policy.max_prefetch_per_step = 3;
    policy.step_byte_budget = 64 * 1024 * 1024;
    policy.expert_bytes = 32 * 1024 * 1024;

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();

    // Empty routing slice is a clean no-op and duplicates are counted once per observation.
    try pf.recordLayerRouting(1, &.{}, 0);
    try pf.recordLayerRouting(1, &.{ 5, 5, 2 }, 1);
    try pf.recordLayerRouting(1, &.{5}, 2);
    try pf.recordLayerRouting(1, &.{ 4, 2 }, 3);

    const s5 = try pf.expertState(1, 5);
    const s2 = try pf.expertState(1, 2);
    const s4 = try pf.expertState(1, 4);
    try std.testing.expectEqual(@as(u64, 2), s5.score);
    try std.testing.expectEqual(@as(u64, 2), s2.score);
    try std.testing.expectEqual(@as(u64, 1), s4.score);
    try std.testing.expectEqual(@as(u64, 0), pf.snapshotStats().total_hits);
    try std.testing.expectEqual(@as(u64, 5), pf.snapshotStats().total_misses);

    // Byte budget allows at most 2 prefetches; tie between experts 2 and 5 breaks by expert_id asc.
    var actions: [4]PrefetchAction = undefined;
    const plan = try pf.planLookaheadPrefetch(0, 1, &.{ 4, 5, 2, 5, 7 }, 4, &actions);
    try std.testing.expectEqual(@as(u16, 2), plan.scheduled_count);
    try std.testing.expectEqual(@as(u16, 0), plan.evicted_count);
    try std.testing.expectEqual(@as(u64, 64 * 1024 * 1024), plan.scheduled_bytes);
    try std.testing.expectEqual(@as(u16, 2), plan.skipped_budget_or_cap_count);
    try std.testing.expectEqual(@as(u16, 2), actions[0].expert_id);
    try std.testing.expectEqual(@as(?u16, null), actions[0].evict_expert_id);
    try std.testing.expectEqual(@as(u16, 5), actions[1].expert_id);
    try std.testing.expectEqual(@as(?u16, null), actions[1].evict_expert_id);

    try pf.commitPrefetchComplete(1, 2, 5);
    try pf.cancelPrefetch(1, 5);

    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(1, 2)).residency);
    try std.testing.expectEqual(config.Residency.host_or_nvme, (try pf.expertState(1, 5)).residency);
    try std.testing.expectEqual(@as(u64, 1), pf.snapshotStats().total_prefetches);

    const summary = try pf.layerSummary(1);
    try std.testing.expectEqual(@as(u16, 1), summary.resident_count);
    try std.testing.expectEqual(@as(u16, 0), summary.inflight_count);
    try std.testing.expectEqual(@as(u16, 2), summary.free_slots);

    // Subsequent routing hit on resident expert 2 increments total_hits and refreshes last_hit_tick.
    try pf.recordLayerRouting(1, &.{ 2, 5 }, 6);
    try std.testing.expectEqual(@as(u64, 1), pf.snapshotStats().total_hits);
    try std.testing.expectEqual(@as(u64, 6), pf.snapshotStats().total_misses);
    try std.testing.expectEqual(@as(u64, 6), (try pf.expertState(1, 2)).last_hit_tick);
}

test "hysteresis anti-thrash and explicit pins protect hot resident experts from eviction" {
    var pf = try ExpertPrefetcher.init(std.testing.allocator, makePolicy());
    defer pf.deinit();

    var actions: [4]PrefetchAction = undefined;
    const init_plan = try pf.planLookaheadPrefetch(0, 1, &.{ 0, 1 }, 10, &actions);
    try std.testing.expectEqual(@as(u16, 2), init_plan.scheduled_count);
    try pf.commitPrefetchComplete(1, 0, 10);
    try pf.commitPrefetchComplete(1, 1, 10);

    // Build higher frequency score on cold experts 2 and 3 while 0 and 1 remain inside hysteresis window.
    for (0..4) |i| {
        try pf.recordLayerRouting(1, &.{ 2, 3 }, 11 + i);
    }

    // At tick 17, 17 - 10 = 7 < hysteresis_pin_ticks (8), so neither resident expert can be evicted.
    const blocked = try pf.planLookaheadPrefetch(0, 1, &.{ 2, 3 }, 17, &actions);
    try std.testing.expectEqual(@as(u16, 0), blocked.scheduled_count);
    try std.testing.expectEqual(@as(u16, 0), blocked.evicted_count);
    try std.testing.expectEqual(@as(u16, 2), blocked.skipped_no_victim_count);

    // Refresh expert 0 at tick 15 so only expert 1 expires at tick 18.
    try pf.recordLayerRouting(1, &.{0}, 15);
    const partial = try pf.planLookaheadPrefetch(0, 1, &.{ 2, 3 }, 18, &actions);
    try std.testing.expectEqual(@as(u16, 1), partial.scheduled_count);
    try std.testing.expectEqual(@as(u16, 1), partial.evicted_count);
    try std.testing.expectEqual(@as(u16, 1), partial.skipped_no_victim_count);
    try std.testing.expectEqual(@as(u16, 2), actions[0].expert_id);
    try std.testing.expectEqual(@as(?u16, 1), actions[0].evict_expert_id);
    try pf.commitPrefetchComplete(1, 2, 18);

    // Pin resident expert 0 explicitly and verify it stays protected well past hysteresis expiry.
    try pf.pinExpert(1, 0);
    try std.testing.expectError(error.ExpertNotResident, pf.pinExpert(1, 5));

    const pinned_plan = try pf.planLookaheadPrefetch(0, 1, &.{ 3, 4 }, 30, &actions);
    try std.testing.expectEqual(@as(u16, 1), pinned_plan.scheduled_count);
    try std.testing.expectEqual(@as(?u16, 2), actions[0].evict_expert_id);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(1, 0)).residency);

    try pf.commitPrefetchComplete(1, 3, 30);
    try pf.unpinExpert(1, 0);
    const unpinned_plan = try pf.planLookaheadPrefetch(0, 1, &.{4}, 40, &actions);
    try std.testing.expectEqual(@as(u16, 1), unpinned_plan.scheduled_count);
    try std.testing.expectEqual(@as(?u16, 0), actions[0].evict_expert_id);
}

test "inflight staging experts are immovable and never double-scheduled" {
    var pf = try ExpertPrefetcher.init(std.testing.allocator, makePolicy());
    defer pf.deinit();

    var actions: [4]PrefetchAction = undefined;
    const p1 = try pf.planLookaheadPrefetch(0, 2, &.{ 1, 2 }, 0, &actions);
    try std.testing.expectEqual(@as(u16, 2), p1.scheduled_count);

    // Even far beyond hysteresis_pin_ticks, staging_inflight experts cannot be evicted or re-staged.
    const p2 = try pf.planLookaheadPrefetch(0, 2, &.{ 1, 2, 3, 4 }, 100, &actions);
    try std.testing.expectEqual(@as(u16, 0), p2.scheduled_count);
    try std.testing.expectEqual(@as(u16, 0), p2.evicted_count);
    try std.testing.expectEqual(@as(u16, 2), p2.already_inflight_count);
    try std.testing.expectEqual(@as(u16, 2), p2.skipped_no_victim_count);

    try std.testing.expectEqual(config.Residency.staging_inflight, (try pf.expertState(2, 1)).residency);
    try std.testing.expectEqual(config.Residency.staging_inflight, (try pf.expertState(2, 2)).residency);

    // Invalid state transitions fail closed.
    try std.testing.expectError(error.NotStagingInflight, pf.commitPrefetchComplete(2, 3, 101));
    try std.testing.expectError(error.NotStagingInflight, pf.cancelPrefetch(2, 3));

    try pf.commitPrefetchComplete(2, 1, 101);
    try std.testing.expectError(error.NotStagingInflight, pf.commitPrefetchComplete(2, 1, 102));
    try std.testing.expectError(error.NotStagingInflight, pf.cancelPrefetch(2, 1));
}

test "deterministic right-shift aging decays stale history without shift overflow" {
    var policy = makePolicy();
    policy.aging_interval_ticks = 10;
    policy.resident_vram_slots_per_layer = 1;
    policy.max_prefetch_per_step = 1;

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();

    // Accumulate 16 observations on expert 1 and 4 on expert 2 within epoch 0.
    for (0..16) |_| {
        try pf.recordLayerRouting(1, &.{1}, 5);
    }
    for (0..4) |_| {
        try pf.recordLayerRouting(1, &.{2}, 5);
    }

    try std.testing.expectEqual(@as(u64, 16), try pf.effectiveScore(1, 1, 9));
    try std.testing.expectEqual(@as(u64, 8), try pf.effectiveScore(1, 1, 10));
    try std.testing.expectEqual(@as(u64, 4), try pf.effectiveScore(1, 1, 20));
    try std.testing.expectEqual(@as(u64, 1), try pf.effectiveScore(1, 2, 20));

    // At tick 20, record 5 fresh hits on expert 3 so it overtakes aged expert 1 (score 4).
    for (0..5) |_| {
        try pf.recordLayerRouting(1, &.{3}, 20);
    }
    try std.testing.expectEqual(@as(u64, 4), (try pf.expertState(1, 1)).score);
    try std.testing.expectEqual(@as(u64, 5), (try pf.expertState(1, 3)).score);

    var actions: [2]PrefetchAction = undefined;
    const plan = try pf.planLookaheadPrefetch(0, 1, &.{ 1, 2, 3 }, 20, &actions);
    try std.testing.expectEqual(@as(u16, 1), plan.scheduled_count);
    try std.testing.expectEqual(@as(u16, 3), actions[0].expert_id);
    try std.testing.expectEqual(@as(u64, 5), actions[0].score);

    // Jump across >= 64 epochs to verify clean zero saturation with no shift overflow.
    try std.testing.expectEqual(@as(u64, 0), try pf.effectiveScore(1, 3, 20 + 64 * 10));
    try pf.recordLayerRouting(1, &.{}, 20 + 100 * 10);
    try std.testing.expectEqual(@as(u64, 0), (try pf.expertState(1, 1)).score);
    try std.testing.expectEqual(@as(u64, 0), (try pf.expertState(1, 3)).score);
}

test "100 percent permutation invariance across all 6 candidate orders" {
    const perms = [_][6]u16{
        .{ 6, 3, 5, 0, 1, 5 },
        .{ 6, 5, 3, 1, 0, 3 },
        .{ 3, 6, 5, 0, 1, 6 },
        .{ 3, 5, 6, 1, 0, 5 },
        .{ 5, 6, 3, 0, 1, 3 },
        .{ 5, 3, 6, 1, 0, 6 },
    };

    var baseline_plan: ?config.PrefetchPlan = null;
    var baseline_actions: [4]PrefetchAction = undefined;
    var baseline_stats: config.PrefetchStats = .{};

    for (perms) |cand_order| {
        var pf = try ExpertPrefetcher.init(std.testing.allocator, makePolicy());
        defer pf.deinit();

        // Populate layer 1 with resident expert 0 and resident expert 1 (same score and tick).
        var setup_actions: [2]PrefetchAction = undefined;
        _ = try pf.planLookaheadPrefetch(0, 1, &.{ 0, 1 }, 0, &setup_actions);
        try pf.commitPrefetchComplete(1, 0, 0);
        try pf.commitPrefetchComplete(1, 1, 0);

        // Score expert 6 and expert 3 equally (score 3), expert 5 lower (score 1).
        for (0..3) |_| {
            try pf.recordLayerRouting(1, &.{ 6, 3 }, 2);
        }
        try pf.recordLayerRouting(1, &.{5}, 2);

        // At tick 10 both resident experts 0 and 1 are eligible victims; schedule 2 prefetches.
        var actions: [4]PrefetchAction = undefined;
        const plan = try pf.planLookaheadPrefetch(0, 1, &cand_order, 10, &actions);
        const stats = pf.snapshotStats();

        if (baseline_plan) |expected| {
            try std.testing.expectEqual(expected, plan);
            try std.testing.expectEqual(baseline_stats, stats);
            for (0..plan.scheduled_count) |i| {
                try std.testing.expectEqual(baseline_actions[i], actions[i]);
            }
        } else {
            baseline_plan = plan;
            baseline_stats = stats;
            @memcpy(baseline_actions[0..plan.scheduled_count], actions[0..plan.scheduled_count]);
            try std.testing.expectEqual(@as(u16, 2), plan.scheduled_count);
            try std.testing.expectEqual(@as(u16, 3), actions[0].expert_id);
            try std.testing.expectEqual(@as(?u16, 0), actions[0].evict_expert_id);
            try std.testing.expectEqual(@as(u16, 6), actions[1].expert_id);
            try std.testing.expectEqual(@as(?u16, 1), actions[1].evict_expert_id);
        }
    }
}

test "preflight u64 counter overflow and bounds errors leave all state unchanged" {
    var pf = try ExpertPrefetcher.init(std.testing.allocator, makePolicy());
    defer pf.deinit();

    var actions: [4]PrefetchAction = undefined;
    _ = try pf.planLookaheadPrefetch(0, 1, &.{ 0, 1 }, 0, &actions);
    try pf.commitPrefetchComplete(1, 0, 0);
    try pf.commitPrefetchComplete(1, 1, 0);

    // Overflow total_hits during mixed hit+miss routing must leave misses, scores, and ticks untouched.
    pf.stats.total_hits = std.math.maxInt(u64);
    const before_hits_state = try pf.expertState(1, 0);
    try std.testing.expectError(error.CounterOverflow, pf.recordLayerRouting(1, &.{ 0, 2 }, 5));
    try std.testing.expectEqual(std.math.maxInt(u64), pf.stats.total_hits);
    try std.testing.expectEqual(@as(u64, 0), pf.stats.total_misses);
    try std.testing.expectEqual(before_hits_state, try pf.expertState(1, 0));
    try std.testing.expectEqual(@as(u64, 0), (try pf.expertState(1, 2)).score);
    pf.stats.total_hits = 0;

    // Overflow total_misses during mixed hit+miss routing must leave hits and scores untouched.
    pf.stats.total_misses = std.math.maxInt(u64) - 1;
    try std.testing.expectError(error.CounterOverflow, pf.recordLayerRouting(1, &.{ 0, 2, 3 }, 5));
    try std.testing.expectEqual(@as(u64, 0), pf.stats.total_hits);
    try std.testing.expectEqual(std.math.maxInt(u64) - 1, pf.stats.total_misses);
    try std.testing.expectEqual(@as(u64, 0), (try pf.expertState(1, 2)).score);
    pf.stats.total_misses = 0;

    // Overflow total_evictions on multi-eviction plan must leave all residency and out_actions untouched.
    pf.stats.total_evictions = std.math.maxInt(u64) - 1;
    const sentinel = PrefetchAction{
        .layer_idx = 99,
        .expert_id = 99,
        .evict_expert_id = 99,
        .score = 99,
        .bytes = 99,
    };
    actions[0] = sentinel;
    try std.testing.expectError(
        error.CounterOverflow,
        pf.planLookaheadPrefetch(0, 1, &.{ 2, 3 }, 20, &actions),
    );
    try std.testing.expectEqual(sentinel, actions[0]);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(1, 0)).residency);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(1, 1)).residency);
    try std.testing.expectEqual(config.Residency.host_or_nvme, (try pf.expertState(1, 2)).residency);
    try std.testing.expectEqual(std.math.maxInt(u64) - 1, pf.stats.total_evictions);
    pf.stats.total_evictions = 0;

    // OutputBufferTooSmall and invalid indices must also leave state untouched.
    var tiny: [1]PrefetchAction = .{sentinel};
    try std.testing.expectError(
        error.OutputBufferTooSmall,
        pf.planLookaheadPrefetch(0, 1, &.{ 2, 3 }, 20, &tiny),
    );
    try std.testing.expectEqual(sentinel, tiny[0]);
    try std.testing.expectError(error.InvalidLayer, pf.recordLayerRouting(4, &.{0}, 20));
    try std.testing.expectError(error.InvalidExpert, pf.recordLayerRouting(1, &.{ 0, 8 }, 20));
    try std.testing.expectError(error.InvalidLayer, pf.planLookaheadPrefetch(4, 1, &.{2}, 20, &actions));
    try std.testing.expectError(error.InvalidExpert, pf.planLookaheadPrefetch(0, 1, &.{8}, 20, &actions));

    // Overflow total_prefetches during commitPrefetchComplete leaves expert staging_inflight.
    _ = try pf.planLookaheadPrefetch(0, 1, &.{2}, 20, &actions);
    pf.stats.total_prefetches = std.math.maxInt(u64);
    try std.testing.expectError(error.CounterOverflow, pf.commitPrefetchComplete(1, 2, 21));
    try std.testing.expectEqual(config.Residency.staging_inflight, (try pf.expertState(1, 2)).residency);
    try std.testing.expectEqual(std.math.maxInt(u64), pf.stats.total_prefetches);
}

fn allocationFailureScenario(allocator: std.mem.Allocator) !void {
    var pf = try ExpertPrefetcher.init(allocator, makePolicy());
    defer pf.deinit();

    // Prove zero hot-path allocations by pointing allocator at failing_allocator after init.
    const saved_allocator = pf.allocator;
    pf.allocator = std.testing.failing_allocator;
    defer pf.allocator = saved_allocator;

    var actions: [4]PrefetchAction = undefined;
    try pf.recordLayerRouting(1, &.{ 0, 1, 2 }, 0);
    const plan = try pf.planLookaheadPrefetch(0, 1, &.{ 0, 1, 2 }, 1, &actions);
    try std.testing.expectEqual(@as(u16, 2), plan.scheduled_count);
    try pf.commitPrefetchComplete(1, actions[0].expert_id, 2);
    try pf.pinExpert(1, actions[0].expert_id);
    try pf.unpinExpert(1, actions[0].expert_id);
    try pf.cancelPrefetch(1, actions[1].expert_id);
}

test "zero hot-path allocations and checkAllAllocationFailures" {
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        allocationFailureScenario,
        .{},
    );
}
