//! Deterministic host tests for multi-layer horizon prefetching, pressure budgets, and 0-ULP routing.
const std = @import("std");
const config = @import("config.zig");
const prefetcher = @import("prefetcher.zig");
const horizon_queue = @import("horizon_queue.zig");
const budget_controller = @import("budget_controller.zig");
const routing_guard = @import("routing_guard.zig");

const PrefetchPolicy = config.PrefetchPolicy;
const ExpertPrefetcher = prefetcher.ExpertPrefetcher;
const HorizonConfig = horizon_queue.HorizonConfig;
const HorizonQueue = horizon_queue.HorizonQueue;
const LayerCandidates = horizon_queue.LayerCandidates;
const QueuedPrefetch = horizon_queue.QueuedPrefetch;
const ResidencyReceipt = horizon_queue.ResidencyReceipt;
const BudgetConfig = budget_controller.BudgetConfig;
const PinBudgetController = budget_controller.PinBudgetController;
const RoutingGuard = routing_guard.RoutingGuard;
const RoutingSnapshot = routing_guard.RoutingSnapshot;

fn basePolicy() PrefetchPolicy {
    return .{
        .num_layers = 6,
        .num_experts = 16,
        .resident_vram_slots_per_layer = 4,
        .max_prefetch_per_step = 8,
        .step_byte_budget = 128 * 1024 * 1024,
        .expert_bytes = 16 * 1024 * 1024,
        .hysteresis_pin_ticks = 6,
        .aging_interval_ticks = 32,
    };
}

fn baseHorizonCfg() HorizonConfig {
    return .{
        .horizon_layers = 3,
        .max_queue_depth = 8,
        .max_step_prefetches = 6,
        .step_byte_budget = 64 * 1024 * 1024,
        .bandwidth_bytes_per_ms = 32 * 1024 * 1024,
        .transfer_overhead_us = 25,
        .layer_compute_budget_us = 600,
        .hysteresis_score_margin = 3,
    };
}

fn baseBudgetCfg() BudgetConfig {
    return .{
        .vram_byte_budget = 12 * 16 * 1024 * 1024,
        .vram_slot_budget = 12,
        .ram_pin_byte_budget = 4 * 16 * 1024 * 1024,
        .ram_pin_slot_budget = 4,
        .min_slots_per_layer = 1,
        .max_slots_per_layer = 4,
    };
}

test "slice 1 hardening guards div-by-zero helpers and monotonic hit ticks" {
    var zero_policy = basePolicy();
    zero_policy.expert_bytes = 0;
    try std.testing.expectEqual(@as(u16, 0), zero_policy.maxPrefetchesWithinBudget());
    try std.testing.expectEqual(@as(u64, 42), config.decayedScore(42, 0, 100, 0));

    var pf = try ExpertPrefetcher.init(std.testing.allocator, basePolicy());
    defer pf.deinit();

    var actions: [2]config.PrefetchAction = undefined;
    _ = try pf.planLookaheadPrefetch(0, 1, &.{3}, 10, &actions);
    try pf.commitPrefetchComplete(1, 3, 20);
    try std.testing.expectEqual(@as(u64, 20), (try pf.expertState(1, 3)).last_hit_tick);

    // Out-of-order older telemetry tick must never regress resident last_hit_tick.
    try pf.recordLayerRouting(1, &.{3}, 12);
    try std.testing.expectEqual(@as(u64, 20), (try pf.expertState(1, 3)).last_hit_tick);
    try pf.recordLayerRouting(1, &.{3}, 25);
    try std.testing.expectEqual(@as(u64, 25), (try pf.expertState(1, 3)).last_hit_tick);
}

test "multi-layer horizon queue enforces distance priority, integer latency accounting, and caps" {
    const policy = basePolicy();
    const hcfg = baseHorizonCfg();
    try hcfg.validate();

    // 16 MiB at 32 MiB/ms = 500 us + 25 us overhead = 525 us exact integer ceiling.
    const dur = try horizon_queue.transferDurationUs(16 * 1024 * 1024, 32 * 1024 * 1024, 25);
    try std.testing.expectEqual(@as(u64, 525), dur);
    try std.testing.expectEqual(@as(u64, 1), try horizon_queue.transferDurationUs(1, 10_000, 0));
    try std.testing.expectError(
        error.InvalidBandwidth,
        horizon_queue.transferDurationUs(16, 0, 0),
    );
    try std.testing.expectError(
        error.CounterOverflow,
        horizon_queue.availableHideWindowUs(0, 2, std.math.maxInt(u64)),
    );

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();
    var hq = try HorizonQueue.init(std.testing.allocator, policy, hcfg);
    defer hq.deinit();

    // Score layer 1 expert 7 above expert 2, and layer 2 expert 5 above expert 9.
    for (0..3) |_| try pf.recordLayerRouting(1, &.{7}, 1);
    try pf.recordLayerRouting(1, &.{2}, 1);
    for (0..5) |_| try pf.recordLayerRouting(2, &.{5}, 1);
    try pf.recordLayerRouting(2, &.{9}, 1);

    const cands = [_]LayerCandidates{
        .{ .layer_idx = 3, .expert_ids = &.{ 4, 1 } },
        .{ .layer_idx = 1, .expert_ids = &.{ 2, 7, 2 } },
        .{ .layer_idx = 2, .expert_ids = &.{ 9, 5 } },
        .{ .layer_idx = 5, .expert_ids = &.{0} },
    };

    // Byte budget 64 MiB allows at most 4 experts (16 MiB each) across horizon L+1..L+3.
    var scheduled: [8]QueuedPrefetch = undefined;
    var receipts: [8]ResidencyReceipt = undefined;
    const plan = try hq.planHorizon(&pf, null, 0, &cands, 2, &scheduled, &receipts);

    try std.testing.expectEqual(@as(u16, 0), plan.current_layer);
    try std.testing.expectEqual(@as(u16, 3), plan.horizon_end_layer);
    try std.testing.expectEqual(@as(u16, 4), plan.scheduled_count);
    try std.testing.expectEqual(@as(u16, 2), plan.skipped_budget_count);
    try std.testing.expectEqual(@as(u64, 64 * 1024 * 1024), plan.scheduled_bytes);

    // Distance 1 (layer 1) precedes distance 2 (layer 2); higher score wins within each layer.
    try std.testing.expectEqual(@as(u16, 1), scheduled[0].layer_idx);
    try std.testing.expectEqual(@as(u16, 7), scheduled[0].expert_id);
    try std.testing.expectEqual(@as(u64, 0), scheduled[0].exposed_stall_us);
    try std.testing.expectEqual(@as(u16, 1), scheduled[1].layer_idx);
    try std.testing.expectEqual(@as(u16, 2), scheduled[1].expert_id);
    try std.testing.expectEqual(@as(u64, 450), scheduled[1].exposed_stall_us);
    try std.testing.expectEqual(@as(u16, 2), scheduled[2].layer_idx);
    try std.testing.expectEqual(@as(u16, 5), scheduled[2].expert_id);
    try std.testing.expectEqual(@as(u64, 375), scheduled[2].exposed_stall_us);
    try std.testing.expectEqual(@as(u16, 2), scheduled[3].layer_idx);
    try std.testing.expectEqual(@as(u16, 9), scheduled[3].expert_id);
    try std.testing.expectEqual(@as(u64, 900), scheduled[3].exposed_stall_us);

    try std.testing.expectEqual(@as(u64, 2100), plan.total_transfer_us);
    try std.testing.expectEqual(@as(u64, 900), plan.exposed_stall_us);
    try std.testing.expectEqual(@as(u64, 1200), plan.overlapped_us);
}

test "hysteresis score margin blocks transient spikes and emits eviction receipts on real takeover" {
    var policy = basePolicy();
    policy.resident_vram_slots_per_layer = 2;
    policy.hysteresis_pin_ticks = 4;

    var hcfg = baseHorizonCfg();
    hcfg.hysteresis_score_margin = 5;

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();
    var hq = try HorizonQueue.init(std.testing.allocator, policy, hcfg);
    defer hq.deinit();

    var scheduled: [4]QueuedPrefetch = undefined;
    var receipts: [4]ResidencyReceipt = undefined;
    const init_cands = [_]LayerCandidates{.{ .layer_idx = 1, .expert_ids = &.{ 0, 1 } }};
    _ = try hq.planHorizon(&pf, null, 0, &init_cands, 0, &scheduled, &receipts);
    try hq.completePrefetch(&pf, 1, 0, 1);
    try hq.completePrefetch(&pf, 1, 1, 1);

    // Warm up resident experts 0 and 1 to score 6, then introduce a transient 1-hit spike on expert 9.
    for (0..6) |_| try pf.recordLayerRouting(1, &.{ 0, 1 }, 2);
    try pf.recordLayerRouting(1, &.{9}, 10);

    const spike = [_]LayerCandidates{.{ .layer_idx = 1, .expert_ids = &.{9} }};
    const blocked = try hq.planHorizon(&pf, null, 0, &spike, 10, &scheduled, &receipts);
    try std.testing.expectEqual(@as(u16, 0), blocked.scheduled_count);
    try std.testing.expectEqual(@as(u16, 1), blocked.skipped_hysteresis_count);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(1, 0)).residency);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(1, 1)).residency);

    // Sustained traffic builds expert 9 to score 11 (>= 6 + 5 margin); tie breaks on expert 0 asc.
    for (0..10) |_| try pf.recordLayerRouting(1, &.{9}, 11);
    const takeover = try hq.planHorizon(&pf, null, 0, &spike, 12, &scheduled, &receipts);
    try std.testing.expectEqual(@as(u16, 1), takeover.scheduled_count);
    try std.testing.expectEqual(@as(u16, 1), takeover.evicted_count);
    try std.testing.expectEqual(@as(?u16, 0), scheduled[0].evict_expert_id);
    try std.testing.expectEqual(horizon_queue.ReceiptKind.evicted, receipts[0].kind);
    try std.testing.expectEqual(@as(u16, 1), receipts[0].layer_idx);
    try std.testing.expectEqual(@as(u16, 0), receipts[0].expert_id);
    try std.testing.expectEqual(@as(?u16, 9), receipts[0].replaced_by_expert_id);
    try std.testing.expectEqual(policy.expert_bytes, receipts[0].freed_bytes);
}

test "inflight deduplication, explicit cancel receipt, and stale-layer auto cancellation" {
    const policy = basePolicy();
    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();
    var hq = try HorizonQueue.init(std.testing.allocator, policy, baseHorizonCfg());
    defer hq.deinit();

    var scheduled: [8]QueuedPrefetch = undefined;
    var receipts: [8]ResidencyReceipt = undefined;
    const cands1 = [_]LayerCandidates{
        .{ .layer_idx = 1, .expert_ids = &.{ 2, 3 } },
        .{ .layer_idx = 2, .expert_ids = &.{4} },
    };
    const p1 = try hq.planHorizon(&pf, null, 0, &cands1, 1, &scheduled, &receipts);
    try std.testing.expectEqual(@as(u16, 3), p1.scheduled_count);
    try std.testing.expect(hq.isInflight(1, 2));
    try std.testing.expect(hq.isInflight(1, 3));
    try std.testing.expect(hq.isInflight(2, 4));

    // Re-requesting already-inflight experts deduplicates without double-staging.
    const p2 = try hq.planHorizon(&pf, null, 0, &cands1, 2, &scheduled, &receipts);
    try std.testing.expectEqual(@as(u16, 0), p2.scheduled_count);
    try std.testing.expectEqual(@as(u16, 3), p2.dedup_inflight_count);

    // Explicit cancellation emits a receipt and frees the staging slot.
    const cancel_rcpt = try hq.cancelPrefetch(&pf, 1, 3, 3);
    try std.testing.expectEqual(horizon_queue.ReceiptKind.cancelled, cancel_rcpt.kind);
    try std.testing.expectEqual(@as(u16, 1), cancel_rcpt.layer_idx);
    try std.testing.expectEqual(@as(u16, 3), cancel_rcpt.expert_id);
    try std.testing.expectEqual(policy.expert_bytes, cancel_rcpt.freed_bytes);
    try std.testing.expect(!hq.isInflight(1, 3));
    try std.testing.expectEqual(config.Residency.host_or_nvme, (try pf.expertState(1, 3)).residency);

    // Advancing to layer 1 cancels stale layer-1 inflight (1, 2) while keeping (2, 4) active.
    const cands2 = [_]LayerCandidates{.{ .layer_idx = 3, .expert_ids = &.{8} }};
    const p3 = try hq.planHorizon(&pf, null, 1, &cands2, 4, &scheduled, &receipts);
    try std.testing.expectEqual(@as(u16, 1), p3.cancelled_stale_count);
    try std.testing.expectEqual(@as(u16, 1), p3.scheduled_count);
    try std.testing.expectEqual(horizon_queue.ReceiptKind.stale_layer_cancelled, receipts[0].kind);
    try std.testing.expectEqual(@as(u16, 1), receipts[0].layer_idx);
    try std.testing.expectEqual(@as(u16, 2), receipts[0].expert_id);
    try std.testing.expect(!hq.isInflight(1, 2));
    try std.testing.expect(hq.isInflight(2, 4));
    try std.testing.expect(hq.isInflight(3, 8));
}

test "adaptive hot-set budget controller shifts caps, demotes to pinned RAM, and protects pins" {
    const policy = basePolicy();
    const bcfg = baseBudgetCfg();

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();
    var ctrl = try PinBudgetController.init(std.testing.allocator, policy, bcfg);
    defer ctrl.deinit();

    // Load 2 resident experts into each layer 0..3 and pin (0, 0).
    var actions: [4]config.PrefetchAction = undefined;
    for (0..4) |l_usize| {
        const l: u16 = @intCast(l_usize);
        _ = try pf.planLookaheadPrefetch(0, l, &.{ 0, 1 }, 1, &actions);
        try pf.commitPrefetchComplete(l, 0, 1);
        try pf.commitPrefetchComplete(l, 1, 1);
    }
    try pf.pinExpert(0, 0);

    // Concentrate routing heat on layer 0 so proportional resizing awards layer 0 more slots.
    for (0..20) |_| try pf.recordLayerRouting(0, &.{ 0, 1, 2 }, 5);
    try pf.recordLayerRouting(1, &.{0}, 5);

    var receipts: [16]ResidencyReceipt = undefined;
    const normal_plan = try ctrl.rebalanceForPressure(&pf, .{
        .available_vram_bytes = bcfg.vram_byte_budget,
        .available_ram_bytes = bcfg.ram_pin_byte_budget,
        .level = .normal,
    }, 10, &receipts);
    try std.testing.expectEqual(@as(u32, 12), normal_plan.allocated_vram_slots);
    try std.testing.expect((try ctrl.layerCap(0)) >= (try ctrl.layerCap(5)));
    try std.testing.expect((try ctrl.layerCap(0)) == 4);

    // Apply critical memory pressure: shrink VRAM to 4 slots and RAM to 2 slots.
    const crit_plan = try ctrl.rebalanceForPressure(&pf, .{
        .available_vram_bytes = 4 * policy.expert_bytes,
        .available_ram_bytes = 2 * policy.expert_bytes,
        .level = .critical,
    }, 12, &receipts);
    try std.testing.expectEqual(@as(u32, 4), crit_plan.effective_vram_slot_cap);
    try std.testing.expectEqual(@as(u32, 2), crit_plan.effective_ram_slot_cap);
    try std.testing.expectEqual(@as(u32, 2), crit_plan.evicted_to_ram_count);
    try std.testing.expect(crit_plan.evicted_to_cold_count > 0);
    try std.testing.expectEqual(@as(u64, 2 * policy.expert_bytes), ctrl.usedRamBytes());
    try std.testing.expect(ctrl.usedVramBytes(&pf) <= 4 * policy.expert_bytes);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(0, 0)).residency);

    // Extreme critical pressure below pinned floor reports unreclaimable excess without evicting pin.
    const zero_vram = try ctrl.rebalanceForPressure(&pf, .{
        .available_vram_bytes = 0,
        .available_ram_bytes = policy.expert_bytes,
        .level = .critical,
    }, 15, &receipts);
    try std.testing.expectEqual(@as(u32, 1), zero_vram.unreclaimable_pinned_excess);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(0, 0)).residency);
    try std.testing.expectEqual(@as(u64, policy.expert_bytes), ctrl.usedRamBytes());
}

test "512-expert top-10 MoE workload preserves 0-ULP zero-touch routing invariant" {
    const num_layers: u16 = 12;
    const num_experts: u16 = 512;
    const top_k: usize = 10;
    const expert_bytes: u64 = 4 * 1024 * 1024;

    const policy = PrefetchPolicy{
        .num_layers = num_layers,
        .num_experts = num_experts,
        .resident_vram_slots_per_layer = 24,
        .max_prefetch_per_step = 16,
        .step_byte_budget = 64 * 1024 * 1024,
        .expert_bytes = expert_bytes,
        .hysteresis_pin_ticks = 4,
        .aging_interval_ticks = 32,
    };
    const hcfg = HorizonConfig{
        .horizon_layers = 4,
        .max_queue_depth = 32,
        .max_step_prefetches = 16,
        .step_byte_budget = 48 * 1024 * 1024,
        .bandwidth_bytes_per_ms = 64 * 1024 * 1024,
        .transfer_overhead_us = 15,
        .layer_compute_budget_us = 450,
        .hysteresis_score_margin = 2,
    };
    const bcfg = BudgetConfig{
        .vram_byte_budget = 144 * expert_bytes,
        .vram_slot_budget = 144,
        .ram_pin_byte_budget = 64 * expert_bytes,
        .ram_pin_slot_budget = 64,
        .min_slots_per_layer = 8,
        .max_slots_per_layer = 24,
    };

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();
    var hq = try HorizonQueue.init(std.testing.allocator, policy, hcfg);
    defer hq.deinit();
    var ctrl = try PinBudgetController.init(std.testing.allocator, policy, bcfg);
    defer ctrl.deinit();

    var token_order: [top_k]u32 = undefined;
    var router_logits: [num_experts]f32 = undefined;
    var topk_experts: [top_k]u16 = undefined;
    var topk_weights: [top_k]f32 = undefined;

    var scheduled: [16]QueuedPrefetch = undefined;
    var receipts: [64]ResidencyReceipt = undefined;

    for (0..8) |step| {
        const tick: u64 = @intCast(step * 2 + 1);
        for (0..num_layers) |l_usize| {
            const layer_idx: u16 = @intCast(l_usize);
            for (0..num_experts) |e| {
                const base: f32 = @floatFromInt((e * 17 + l_usize * 13 + step * 7) % 512);
                router_logits[e] = (base - 256.0) * 0.03125;
            }
            for (0..top_k) |k| {
                token_order[k] = @intCast(step * 100 + k);
                topk_experts[k] = @intCast(if (k < 6)
                    (l_usize * 11 + k * 7) % num_experts
                else
                    (l_usize * 29 + step * 37 + k * 53) % num_experts);
                topk_weights[k] = @as(f32, @floatFromInt(top_k - k)) / 55.0;
            }

            const snap = RoutingSnapshot{
                .token_order = &token_order,
                .router_logits = &router_logits,
                .topk_experts = &topk_experts,
                .topk_weights = &topk_weights,
            };
            const guard = RoutingGuard.seal(snap);

            try pf.recordLayerRouting(layer_idx, &topk_experts, tick);

            var look_buf: [4]LayerCandidates = undefined;
            var look_len: usize = 0;
            for (1..5) |d| {
                if (l_usize + d < num_layers) {
                    look_buf[look_len] = .{
                        .layer_idx = @intCast(l_usize + d),
                        .expert_ids = &topk_experts,
                    };
                    look_len += 1;
                }
            }
            const plan = try hq.planHorizon(
                &pf,
                ctrl.layerCaps(),
                layer_idx,
                look_buf[0..look_len],
                tick,
                &scheduled,
                &receipts,
            );
            for (scheduled[0..plan.scheduled_count]) |item| {
                try hq.completePrefetch(&pf, item.layer_idx, item.expert_id, tick);
                ctrl.clearRamPinIfPresent(item.layer_idx, item.expert_id);
            }

            try guard.verifyZeroTouch(snap);
            try std.testing.expect(ctrl.usedVramBytes(&pf) <= bcfg.vram_byte_budget);
        }

        if (step == 5) {
            _ = try ctrl.rebalanceForPressure(&pf, .{
                .available_vram_bytes = 96 * expert_bytes,
                .available_ram_bytes = 32 * expert_bytes,
                .level = .elevated,
            }, tick + 1, &receipts);
            try std.testing.expect(ctrl.usedRamBytes() <= 32 * expert_bytes);
        }
    }

    // Negative controls prove 1-ULP logit drift, -0.0 sign flip, or token/expert reorder fails closed.
    const snap_final = RoutingSnapshot{
        .token_order = &token_order,
        .router_logits = &router_logits,
        .topk_experts = &topk_experts,
        .topk_weights = &topk_weights,
    };
    const final_guard = RoutingGuard.seal(snap_final);
    try final_guard.verifyZeroTouch(snap_final);

    const saved_logit = router_logits[123];
    router_logits[123] = @bitCast(@as(u32, @bitCast(saved_logit)) ^ 1);
    try std.testing.expectError(error.RoutingMutated, final_guard.verifyZeroTouch(snap_final));
    router_logits[123] = saved_logit;

    const saved_weight = topk_weights[0];
    topk_weights[0] = 0.0;
    const zero_guard = RoutingGuard.seal(snap_final);
    topk_weights[0] = -0.0;
    try std.testing.expectError(error.RoutingMutated, zero_guard.verifyZeroTouch(snap_final));
    topk_weights[0] = saved_weight;

    std.mem.swap(u32, &token_order[0], &token_order[1]);
    try std.testing.expectError(error.RoutingMutated, final_guard.verifyZeroTouch(snap_final));
    std.mem.swap(u32, &token_order[0], &token_order[1]);

    std.mem.swap(u16, &topk_experts[0], &topk_experts[1]);
    try std.testing.expectError(error.RoutingMutated, final_guard.verifyZeroTouch(snap_final));
}

test "multi-layer permutation invariance and atomic overflow or small-buffer preflight" {
    const policy = basePolicy();
    const hcfg = baseHorizonCfg();

    const order_a = [_]LayerCandidates{
        .{ .layer_idx = 1, .expert_ids = &.{ 5, 2, 7 } },
        .{ .layer_idx = 2, .expert_ids = &.{ 9, 4 } },
        .{ .layer_idx = 3, .expert_ids = &.{ 1, 6 } },
    };
    const order_b = [_]LayerCandidates{
        .{ .layer_idx = 3, .expert_ids = &.{ 6, 1 } },
        .{ .layer_idx = 2, .expert_ids = &.{ 4, 9, 4 } },
        .{ .layer_idx = 1, .expert_ids = &.{ 7, 5, 2 } },
    };

    var pf_a = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf_a.deinit();
    var hq_a = try HorizonQueue.init(std.testing.allocator, policy, hcfg);
    defer hq_a.deinit();

    var pf_b = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf_b.deinit();
    var hq_b = try HorizonQueue.init(std.testing.allocator, policy, hcfg);
    defer hq_b.deinit();

    try pf_a.recordLayerRouting(1, &.{ 2, 7 }, 1);
    try pf_b.recordLayerRouting(1, &.{ 7, 2 }, 1);

    var sched_a: [8]QueuedPrefetch = undefined;
    var sched_b: [8]QueuedPrefetch = undefined;
    var rcpt_a: [8]ResidencyReceipt = undefined;
    var rcpt_b: [8]ResidencyReceipt = undefined;

    const plan_a = try hq_a.planHorizon(&pf_a, null, 0, &order_a, 2, &sched_a, &rcpt_a);
    const plan_b = try hq_b.planHorizon(&pf_b, null, 0, &order_b, 2, &sched_b, &rcpt_b);
    try std.testing.expectEqual(plan_a, plan_b);
    try std.testing.expectEqual(hq_a.snapshotStats(), hq_b.snapshotStats());
    for (0..plan_a.scheduled_count) |i| {
        try std.testing.expectEqual(sched_a[i], sched_b[i]);
    }

    // Small output buffer and counter overflow leave HorizonQueue and ExpertPrefetcher untouched.
    var tiny_sched: [1]QueuedPrefetch = undefined;
    try std.testing.expectError(
        error.OutputBufferTooSmall,
        hq_a.planHorizon(&pf_a, null, 1, &.{.{ .layer_idx = 3, .expert_ids = &.{ 1, 6 } }}, 3, &tiny_sched, &rcpt_a),
    );
    try std.testing.expectEqual(@as(usize, 4), hq_a.activeSlice().len);

    hq_a.stats.total_completed = std.math.maxInt(u64);
    try std.testing.expectError(error.CounterOverflow, hq_a.completePrefetch(&pf_a, 1, 2, 4));
    try std.testing.expect(hq_a.isInflight(1, 2));
    hq_a.stats.total_completed = 0;

    hq_a.stats.total_cancelled = std.math.maxInt(u64);
    try std.testing.expectError(error.CounterOverflow, hq_a.cancelPrefetch(&pf_a, 1, 2, 4));
    try std.testing.expect(hq_a.isInflight(1, 2));
}

fn slice2AllocationScenario(allocator: std.mem.Allocator) !void {
    const policy = basePolicy();
    var pf = try ExpertPrefetcher.init(allocator, policy);
    defer pf.deinit();
    var hq = try HorizonQueue.init(allocator, policy, baseHorizonCfg());
    defer hq.deinit();
    var ctrl = try PinBudgetController.init(allocator, policy, baseBudgetCfg());
    defer ctrl.deinit();

    // Point all three allocators at failing_allocator to prove zero hot-path allocations.
    const saved_pf = pf.allocator;
    const saved_hq = hq.allocator;
    const saved_ctrl = ctrl.allocator;
    pf.allocator = std.testing.failing_allocator;
    hq.allocator = std.testing.failing_allocator;
    ctrl.allocator = std.testing.failing_allocator;
    defer {
        pf.allocator = saved_pf;
        hq.allocator = saved_hq;
        ctrl.allocator = saved_ctrl;
    }

    var scheduled: [8]QueuedPrefetch = undefined;
    var receipts: [16]ResidencyReceipt = undefined;
    try pf.recordLayerRouting(1, &.{ 0, 1, 2 }, 1);
    const plan = try hq.planHorizon(
        &pf,
        ctrl.layerCaps(),
        0,
        &.{.{ .layer_idx = 1, .expert_ids = &.{ 0, 1 } }},
        2,
        &scheduled,
        &receipts,
    );
    try std.testing.expectEqual(@as(u16, 2), plan.scheduled_count);
    try hq.completePrefetch(&pf, scheduled[0].layer_idx, scheduled[0].expert_id, 3);
    _ = try hq.cancelPrefetch(&pf, scheduled[1].layer_idx, scheduled[1].expert_id, 3);
    _ = try ctrl.rebalanceForPressure(&pf, .{
        .available_vram_bytes = 6 * policy.expert_bytes,
        .available_ram_bytes = 2 * policy.expert_bytes,
        .level = .elevated,
    }, 4, &receipts);
}

test "slice 2 zero hot-path allocations and checkAllAllocationFailures" {
    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        slice2AllocationScenario,
        .{},
    );
}
