//! Edge-case, RAM-tier replacement, and atomic preflight tests for PinBudgetController.
const std = @import("std");
const config = @import("config.zig");
const prefetcher = @import("prefetcher.zig");
const horizon_types = @import("horizon_types.zig");
const budget_controller = @import("budget_controller.zig");

const PrefetchPolicy = config.PrefetchPolicy;
const ExpertPrefetcher = prefetcher.ExpertPrefetcher;
const BudgetConfig = budget_controller.BudgetConfig;
const PinBudgetController = budget_controller.PinBudgetController;
const ResidencyReceipt = horizon_types.ResidencyReceipt;

fn testPolicy() PrefetchPolicy {
    return .{
        .num_layers = 4,
        .num_experts = 8,
        .resident_vram_slots_per_layer = 4,
        .max_prefetch_per_step = 4,
        .step_byte_budget = 64 * 1024 * 1024,
        .expert_bytes = 16 * 1024 * 1024,
        .hysteresis_pin_ticks = 4,
        .aging_interval_ticks = 32,
    };
}

fn testBudget() BudgetConfig {
    return .{
        .vram_byte_budget = 8 * 16 * 1024 * 1024,
        .vram_slot_budget = 8,
        .ram_pin_byte_budget = 2 * 16 * 1024 * 1024,
        .ram_pin_slot_budget = 2,
        .min_slots_per_layer = 1,
        .max_slots_per_layer = 4,
    };
}

test "budget config rejects invalid VRAM limits, slot bounds, and unsatisfiable floors" {
    const policy = testPolicy();
    try testBudget().validate(policy);

    var bad = testBudget();
    bad.vram_byte_budget = 0;
    try std.testing.expectError(error.InvalidVramBudget, bad.validate(policy));

    bad = testBudget();
    bad.vram_slot_budget = 0;
    try std.testing.expectError(error.InvalidVramBudget, bad.validate(policy));

    bad = testBudget();
    bad.vram_byte_budget = policy.expert_bytes - 1;
    try std.testing.expectError(error.InvalidVramBudget, bad.validate(policy));

    bad = testBudget();
    bad.max_slots_per_layer = policy.resident_vram_slots_per_layer + 1;
    try std.testing.expectError(error.InvalidSlotBounds, bad.validate(policy));

    bad = testBudget();
    bad.min_slots_per_layer = 3;
    bad.max_slots_per_layer = 2;
    try std.testing.expectError(error.InvalidSlotBounds, bad.validate(policy));

    bad = testBudget();
    bad.min_slots_per_layer = 3;
    bad.max_slots_per_layer = 4;
    try std.testing.expectError(error.UnsatisfiableFloor, bad.validate(policy));
}

test "RAM pin API and hotter VRAM demotion displaces coldest RAM entry deterministically" {
    const policy = testPolicy();
    const bcfg = testBudget();

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();
    var ctrl = try PinBudgetController.init(std.testing.allocator, policy, bcfg);
    defer ctrl.deinit();

    // Explicitly pin two cold experts in RAM up to the 2-slot RAM budget.
    try pf.recordLayerRouting(2, &.{5}, 1);
    try ctrl.pinRamExpert(&pf, 2, 4, 1);
    try ctrl.pinRamExpert(&pf, 2, 5, 2);
    try std.testing.expectError(error.AlreadyRamPinned, ctrl.pinRamExpert(&pf, 2, 4, 3));
    try std.testing.expectError(error.RamBudgetExceeded, ctrl.pinRamExpert(&pf, 2, 6, 3));
    try std.testing.expect(try ctrl.isRamPinned(2, 4));
    try std.testing.expect(try ctrl.isRamPinned(2, 5));

    // Load two warmer experts into layer 0 VRAM, then shrink VRAM to 1 slot under critical pressure.
    var actions: [4]config.PrefetchAction = undefined;
    _ = try pf.planLookaheadPrefetch(0, 0, &.{ 0, 1 }, 3, &actions);
    try pf.commitPrefetchComplete(0, 0, 3);
    try pf.commitPrefetchComplete(0, 1, 3);
    for (0..6) |_| try pf.recordLayerRouting(0, &.{0}, 4);
    for (0..4) |_| try pf.recordLayerRouting(0, &.{1}, 4);

    var receipts: [8]ResidencyReceipt = undefined;
    const plan = try ctrl.rebalanceForPressure(&pf, .{
        .available_vram_bytes = policy.expert_bytes,
        .available_ram_bytes = bcfg.ram_pin_byte_budget,
        .level = .critical,
    }, 5, &receipts);

    // Expert (0, 1) (score 4) is evicted from VRAM and displaces cold RAM expert (2, 4) (score 0).
    try std.testing.expectEqual(@as(u32, 1), plan.evicted_to_ram_count);
    try std.testing.expectEqual(@as(u32, 1), plan.ram_evicted_count);
    try std.testing.expect(!try ctrl.isRamPinned(2, 4));
    try std.testing.expect(try ctrl.isRamPinned(2, 5));
    try std.testing.expect(try ctrl.isRamPinned(0, 1));
    try std.testing.expectEqual(@as(u64, 2 * policy.expert_bytes), ctrl.usedRamBytes());

    try ctrl.unpinRamExpert(0, 1);
    try std.testing.expectError(error.NotRamPinned, ctrl.unpinRamExpert(0, 1));
}

test "rebalanceForPressure preflight leaves state untouched on small buffer or counter overflow" {
    const policy = testPolicy();
    const bcfg = testBudget();

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();
    var ctrl = try PinBudgetController.init(std.testing.allocator, policy, bcfg);
    defer ctrl.deinit();

    var actions: [4]config.PrefetchAction = undefined;
    _ = try pf.planLookaheadPrefetch(0, 0, &.{ 0, 1 }, 1, &actions);
    try pf.commitPrefetchComplete(0, 0, 1);
    try pf.commitPrefetchComplete(0, 1, 1);

    const before_cap0 = try ctrl.layerCap(0);
    var zero_rcpts: [0]ResidencyReceipt = .{};
    try std.testing.expectError(
        error.OutputBufferTooSmall,
        ctrl.rebalanceForPressure(&pf, .{
            .available_vram_bytes = policy.expert_bytes,
            .available_ram_bytes = bcfg.ram_pin_byte_budget,
            .level = .critical,
        }, 5, &zero_rcpts),
    );
    try std.testing.expectEqual(before_cap0, try ctrl.layerCap(0));
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(0, 0)).residency);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(0, 1)).residency);

    var rcpts: [8]ResidencyReceipt = undefined;
    ctrl.stats.total_rebalances = std.math.maxInt(u64);
    try std.testing.expectError(
        error.CounterOverflow,
        ctrl.rebalanceForPressure(&pf, .{
            .available_vram_bytes = policy.expert_bytes,
            .available_ram_bytes = bcfg.ram_pin_byte_budget,
            .level = .critical,
        }, 5, &rcpts),
    );
    try std.testing.expectEqual(before_cap0, try ctrl.layerCap(0));
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(0, 0)).residency);
    try std.testing.expectEqual(config.Residency.resident_vram, (try pf.expertState(0, 1)).residency);
}

test "staging_inflight host-RAM pin survives RAM pressure and hotter VRAM demotion" {
    const policy = testPolicy();
    const bcfg = testBudget();

    var pf = try ExpertPrefetcher.init(std.testing.allocator, policy);
    defer pf.deinit();
    var ctrl = try PinBudgetController.init(std.testing.allocator, policy, bcfg);
    defer ctrl.deinit();

    // Pin (1, 0) (score 0) and (2, 5) (score 0) in host RAM, then stage (1, 0) for H2D DMA.
    try ctrl.pinRamExpert(&pf, 1, 0, 1);
    try ctrl.pinRamExpert(&pf, 2, 5, 1);
    try pf.stagePrefetchSlot(1, 0, 4);
    try std.testing.expectEqual(config.Residency.staging_inflight, (try pf.expertState(1, 0)).residency);

    // Load hot VRAM experts (0, 0) and (0, 1) (score 8) so critical shrink evicts (0, 1).
    var actions: [4]config.PrefetchAction = undefined;
    _ = try pf.planLookaheadPrefetch(0, 0, &.{ 0, 1 }, 2, &actions);
    try pf.commitPrefetchComplete(0, 0, 2);
    try pf.commitPrefetchComplete(0, 1, 2);
    for (0..10) |_| try pf.recordLayerRouting(0, &.{0}, 3);
    for (0..8) |_| try pf.recordLayerRouting(0, &.{1}, 3);

    // Shrink RAM budget to 1 slot (occupied by DMA-protected (1, 0)): hotter (0, 1) must not evict it.
    var receipts: [8]ResidencyReceipt = undefined;
    const p1 = try ctrl.rebalanceForPressure(&pf, .{
        .available_vram_bytes = 2 * policy.expert_bytes,
        .available_ram_bytes = policy.expert_bytes,
        .level = .critical,
    }, 4, &receipts);
    try std.testing.expectEqual(@as(u32, 1), p1.ram_evicted_count);
    try std.testing.expectEqual(@as(u32, 0), p1.evicted_to_ram_count);
    try std.testing.expectEqual(@as(u32, 1), p1.evicted_to_cold_count);
    try std.testing.expectEqual(@as(u32, 0), p1.unreclaimable_pinned_excess);
    try std.testing.expect(try ctrl.isRamPinned(1, 0));
    try std.testing.expect(!try ctrl.isRamPinned(2, 5));
    try std.testing.expect(!try ctrl.isRamPinned(0, 1));
    try std.testing.expectEqual(@as(u64, policy.expert_bytes), ctrl.usedRamBytes());

    // Shrink RAM budget to 0: DMA-protected (1, 0) stays pinned and reports unreclaimable excess of 1.
    const p2 = try ctrl.rebalanceForPressure(&pf, .{
        .available_vram_bytes = 2 * policy.expert_bytes,
        .available_ram_bytes = 0,
        .level = .critical,
    }, 5, &receipts);
    try std.testing.expectEqual(@as(u32, 0), p2.ram_evicted_count);
    try std.testing.expectEqual(@as(u32, 1), p2.unreclaimable_pinned_excess);
    try std.testing.expect(try ctrl.isRamPinned(1, 0));
    try std.testing.expectEqual(@as(u64, policy.expert_bytes), ctrl.usedRamBytes());
}
