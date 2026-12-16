//! Tests for zero-config multi-model auto-routing and LRU hot-swap admission.
const std = @import("std");
const policy = @import("auto_router_policy.zig");

const gib: u64 = 1 << 30;

fn caps(list: []const policy.Capability) policy.CapabilitySet {
    return policy.CapabilitySet.initMany(list);
}

test "auto router: routes by exact id, alias, and all capability intents" {
    const a = std.testing.allocator;
    var router = policy.AutoRouterPolicy.init(a, .{ .usable_mem_bytes = 64 * gib, .safety_margin_bytes = 2 * gib });
    defer router.deinit();

    const s_fast = try router.registerModel(.{
        .id = "qwen3-4b-tfq",
        .aliases = &.{"quick"},
        .capabilities = caps(&.{.fast}),
        .resident_bytes = 4 * gib,
    });
    const s_code = try router.registerModel(.{
        .id = "qwen3-coder-32b-tfq",
        .aliases = &.{ "coder", "dev-default" },
        .capabilities = caps(&.{.coding}),
        .resident_bytes = 20 * gib,
    });
    const s_vis = try router.registerModel(.{
        .id = "vl-12b-tfq",
        .capabilities = caps(&.{ .vision, .coding }),
        .resident_bytes = 10 * gib,
    });
    const s_voice = try router.registerModel(.{
        .id = "speech-2b-tfq",
        .capabilities = caps(&.{.voice}),
        .resident_bytes = 3 * gib,
    });
    const s_img = try router.registerModel(.{
        .id = "image-8b-tfq",
        .capabilities = caps(&.{.image}),
        .resident_bytes = 12 * gib,
    });
    const s_emb = try router.registerModel(.{
        .id = "embed-1b-tfq",
        .capabilities = caps(&.{.embeddings}),
        .resident_bytes = 2 * gib,
    });

    const exact = router.resolveTarget(.{ .model = "qwen3-coder-32b-tfq" }).?;
    try std.testing.expectEqual(s_code, exact.slot);
    try std.testing.expectEqual(policy.MatchKind.exact_id, exact.match_kind);

    const alias = router.resolveTarget(.{ .model = "dev-default" }).?;
    try std.testing.expectEqual(s_code, alias.slot);
    try std.testing.expectEqual(policy.MatchKind.alias, alias.match_kind);

    const by_fast = router.resolveTarget(.{ .model = "fast" }).?;
    try std.testing.expectEqual(s_fast, by_fast.slot);
    try std.testing.expectEqual(policy.MatchKind.capability_intent, by_fast.match_kind);

    const by_coding = router.resolveTarget(.{ .model = "auto:coding" }).?;
    try std.testing.expectEqual(s_vis, by_coding.slot);
    try std.testing.expectEqual(policy.MatchKind.capability_intent, by_coding.match_kind);

    const by_vision = router.resolveTarget(.{ .model = "auto", .capability = .vision }).?;
    try std.testing.expectEqual(s_vis, by_vision.slot);

    const by_multi = router.resolveTarget(.{
        .model = "auto",
        .capability = .coding,
        .required_capabilities = caps(&.{.vision}),
    }).?;
    try std.testing.expectEqual(s_vis, by_multi.slot);

    const by_voice = router.resolveTarget(.{ .capability = .voice }).?;
    try std.testing.expectEqual(s_voice, by_voice.slot);

    const by_image = router.resolveTarget(.{ .model = "AUTO/IMAGE" }).?;
    try std.testing.expectEqual(s_img, by_image.slot);

    const by_emb = router.resolveTarget(.{ .model = "embeddings" }).?;
    try std.testing.expectEqual(s_emb, by_emb.slot);

    const by_default = router.resolveTarget(.{ .model = "auto" }).?;
    try std.testing.expectEqual(s_emb, by_default.slot);
    try std.testing.expectEqual(policy.MatchKind.auto_default, by_default.match_kind);

    var miss = try router.planRoute(a, .{ .model = "nonexistent-model" });
    defer miss.deinit(a);
    try std.testing.expect(miss == .no_matching_model);
    try std.testing.expect(router.resolveTarget(.{ .model = "nonexistent-model", .capability = .coding }) == null);
}

test "auto router: capability selection honors priority, resident state, and ceiling" {
    const a = std.testing.allocator;
    var router = policy.AutoRouterPolicy.init(a, .{ .usable_mem_bytes = 24 * gib, .safety_margin_bytes = 2 * gib });
    defer router.deinit();

    _ = try router.registerModel(.{
        .id = "coder-70b-tfq",
        .capabilities = caps(&.{.coding}),
        .priority = 100,
        .resident_bytes = 40 * gib,
    });
    const s_small = try router.registerModel(.{
        .id = "coder-8b-tfq",
        .capabilities = caps(&.{.coding}),
        .priority = 10,
        .resident_bytes = 8 * gib,
    });
    const s_med = try router.registerModel(.{
        .id = "coder-14b-tfq",
        .capabilities = caps(&.{.coding}),
        .priority = 10,
        .resident_bytes = 14 * gib,
    });

    // Oversized model loses to capable models that fit under the ceiling.
    const cold_pick = router.resolveTarget(.{ .capability = .coding }).?;
    try std.testing.expectEqual(s_small, cold_pick.slot);

    // Equal-priority intent prefers the already-resident model to avoid a swap.
    try router.markLoading(s_med);
    try router.markReady(s_med, 100);
    const warm_pick = router.resolveTarget(.{ .capability = .coding }).?;
    try std.testing.expectEqual(s_med, warm_pick.slot);
}

test "auto router: minimal deterministic LRU victim selection with safety margin" {
    const a = std.testing.allocator;
    var router = policy.AutoRouterPolicy.init(a, .{ .usable_mem_bytes = 32 * gib, .safety_margin_bytes = 2 * gib });
    defer router.deinit();

    const m0 = try router.registerModel(.{ .id = "m0", .resident_bytes = 8 * gib });
    const m1 = try router.registerModel(.{ .id = "m1", .resident_bytes = 8 * gib });
    const m2 = try router.registerModel(.{ .id = "m2", .resident_bytes = 8 * gib });
    const target_10 = try router.registerModel(.{ .id = "t10", .resident_bytes = 10 * gib });
    const target_18 = try router.registerModel(.{ .id = "t18", .resident_bytes = 18 * gib });

    try router.markLoading(m0);
    try router.markReady(m0, 200);
    try router.markLoading(m1);
    try router.markReady(m1, 100);
    try router.markLoading(m2);
    try router.markReady(m2, 300);

    // Held 24 + target 10 + margin 2 = 36 > 32 GiB; evicting oldest (m1, 8 GiB) fits.
    var plan1 = try router.planRoute(a, .{ .model = "t10", .now_ms = 400 });
    defer plan1.deinit(a);
    try std.testing.expect(plan1 == .load_cold);
    try std.testing.expectEqual(target_10, plan1.load_cold.slot);
    try std.testing.expectEqualSlices(usize, &.{m1}, plan1.load_cold.evict_slots);
    try std.testing.expectEqual(8 * gib, plan1.load_cold.freed_bytes);
    try std.testing.expectEqual(26 * gib, plan1.load_cold.projected_resident_bytes);

    // Held 24 + target 18 + margin 2 = 44 GiB; needs exact minimal LRU pair [m1, m0].
    var plan2 = try router.planRoute(a, .{ .model = "t18", .now_ms = 400 });
    defer plan2.deinit(a);
    try std.testing.expect(plan2 == .load_cold);
    try std.testing.expectEqual(target_18, plan2.load_cold.slot);
    try std.testing.expectEqualSlices(usize, &.{ m1, m0 }, plan2.load_cold.evict_slots);
    try std.testing.expectEqual(16 * gib, plan2.load_cold.freed_bytes);
    try std.testing.expectEqual(26 * gib, plan2.load_cold.projected_resident_bytes);

    // Touching m1 via stream refreshes its LRU timestamp so m0 becomes oldest.
    try router.acquireStream(m1, 500);
    try router.releaseStream(m1, 550);
    var plan3 = try router.planRoute(a, .{ .model = "t10", .now_ms = 600 });
    defer plan3.deinit(a);
    try std.testing.expect(plan3 == .load_cold);
    try std.testing.expectEqualSlices(usize, &.{m0}, plan3.load_cold.evict_slots);
}

test "auto router: never evicts active streams or pinned models; BusyWait vs InsufficientMemory" {
    const a = std.testing.allocator;
    var router = policy.AutoRouterPolicy.init(a, .{ .usable_mem_bytes = 24 * gib, .safety_margin_bytes = 2 * gib });
    defer router.deinit();

    const pinned = try router.registerModel(.{ .id = "pin", .resident_bytes = 10 * gib, .pinned = true });
    const active = try router.registerModel(.{ .id = "act", .resident_bytes = 10 * gib });
    const idle = try router.registerModel(.{ .id = "idle", .resident_bytes = 2 * gib });
    const need_12 = try router.registerModel(.{ .id = "need12", .resident_bytes = 12 * gib });
    const need_14 = try router.registerModel(.{ .id = "need14", .resident_bytes = 14 * gib });

    try router.markLoading(pinned);
    try router.markReady(pinned, 10);
    try router.markLoading(active);
    try router.markReady(active, 20);
    try router.markLoading(idle);
    try router.markReady(idle, 30);

    try std.testing.expectError(error.SlotPinned, router.markEvicting(pinned));

    // Active stream on act prevents eviction; idle is left untouched on BusyWait.
    try router.acquireStream(active, 40);
    try std.testing.expectError(error.SlotBusy, router.markEvicting(active));

    var busy = try router.planRoute(a, .{ .model = "need12", .now_ms = 50 });
    defer busy.deinit(a);
    try std.testing.expect(busy == .busy_wait);
    try std.testing.expectEqual(policy.BusyReason.active_streams_hold_memory, busy.busy_wait.reason);
    try std.testing.expectEqual(@as(u32, 1), busy.busy_wait.blocked_streams);
    try std.testing.expectEqual(policy.SlotState.ready, router.slot(idle).?.state);

    // Pinned 10 + need14 14 + margin 2 = 26 > 24 GiB -> InsufficientMemory.
    var pinned_refusal = try router.planRoute(a, .{ .model = "need14", .now_ms = 50 });
    defer pinned_refusal.deinit(a);
    try std.testing.expect(pinned_refusal == .insufficient_memory);
    try std.testing.expectEqual(policy.InsufficientReason.pinned_exceeds_ceiling, pinned_refusal.insufficient_memory.reason);

    // Releasing the active stream unlocks LRU eviction of [idle, act] (12 GiB freed) for need12.
    try router.releaseStream(active, 60);
    var ready_plan = try router.planRoute(a, .{ .model = "need12", .now_ms = 70 });
    defer ready_plan.deinit(a);
    try std.testing.expect(ready_plan == .load_cold);
    try std.testing.expectEqualSlices(usize, &.{ idle, active }, ready_plan.load_cold.evict_slots);
    try std.testing.expectEqual(12 * gib, ready_plan.load_cold.freed_bytes);

    try router.applyDecision(&ready_plan, 70);
    try std.testing.expectEqual(policy.SlotState.evicting, router.slot(idle).?.state);
    try std.testing.expectEqual(policy.SlotState.evicting, router.slot(active).?.state);
    try router.markUnloaded(idle);
    try std.testing.expectError(error.InsufficientMemory, router.markLoading(need_12));
    try router.markUnloaded(active);
    try router.markLoading(need_12);
    try router.markReady(need_12, 80);

    var hit = try router.planRoute(a, .{ .model = "need12", .now_ms = 90 });
    defer hit.deinit(a);
    try std.testing.expect(hit == .use_resident);
    try std.testing.expectEqual(need_12, hit.use_resident.slot);

    try router.setPinned(pinned, false);
    var unpinned_plan = try router.planRoute(a, .{ .model = "need14", .now_ms = 100 });
    defer unpinned_plan.deinit(a);
    try std.testing.expect(unpinned_plan == .load_cold);
    try std.testing.expectEqual(need_14, unpinned_plan.load_cold.slot);
}

test "auto router: max_loaded cap combined with pinning and active streams" {
    const a = std.testing.allocator;
    var router = policy.AutoRouterPolicy.init(a, .{
        .usable_mem_bytes = 128 * gib,
        .safety_margin_bytes = 1 * gib,
        .max_loaded = 2,
    });
    defer router.deinit();

    const m0 = try router.registerModel(.{ .id = "a", .resident_bytes = 4 * gib, .pinned = true });
    const m1 = try router.registerModel(.{ .id = "b", .resident_bytes = 4 * gib });
    const m2 = try router.registerModel(.{ .id = "c", .resident_bytes = 4 * gib });

    try router.markLoading(m0);
    try router.markReady(m0, 10);
    try router.markLoading(m1);
    try router.markReady(m1, 20);

    var plan = try router.planRoute(a, .{ .model = "c", .now_ms = 30 });
    defer plan.deinit(a);
    try std.testing.expect(plan == .load_cold);
    try std.testing.expectEqual(m2, plan.load_cold.slot);
    try std.testing.expectEqualSlices(usize, &.{m1}, plan.load_cold.evict_slots);

    try router.setPinned(m1, true);
    var full = try router.planRoute(a, .{ .model = "c", .now_ms = 40 });
    defer full.deinit(a);
    try std.testing.expect(full == .insufficient_memory);
    try std.testing.expectEqual(policy.InsufficientReason.pinned_fills_slots, full.insufficient_memory.reason);

    try router.setPinned(m1, false);
    try router.acquireStream(m1, 45);
    var wait = try router.planRoute(a, .{ .model = "c", .now_ms = 50 });
    defer wait.deinit(a);
    try std.testing.expect(wait == .busy_wait);
    try std.testing.expectEqual(policy.BusyReason.active_streams_hold_slots, wait.busy_wait.reason);
}

test "auto router: overflow-safe u64 accounting prevents wraparound overcommit" {
    const a = std.testing.allocator;
    const max_u64 = std.math.maxInt(u64);
    var router = policy.AutoRouterPolicy.init(a, .{
        .usable_mem_bytes = max_u64,
        .safety_margin_bytes = 4096,
    });
    defer router.deinit();

    const huge = try router.registerModel(.{ .id = "huge", .resident_bytes = max_u64 - 1024 });
    const half_a = try router.registerModel(.{ .id = "half-a", .resident_bytes = (max_u64 / 2) + 100 });
    const half_b = try router.registerModel(.{ .id = "half-b", .resident_bytes = (max_u64 / 2) + 100 });

    // huge + safety_margin overflows u64 -> strictly refused as InsufficientMemory.
    var ov = try router.planRoute(a, .{ .model = "huge" });
    defer ov.deinit(a);
    try std.testing.expect(ov == .insufficient_memory);
    try std.testing.expectEqual(huge, ov.insufficient_memory.slot);
    try std.testing.expectError(error.InsufficientMemory, router.markLoading(huge));

    try router.markLoading(half_a);
    try router.markReady(half_a, 10);
    try std.testing.expectError(error.InsufficientMemory, router.markLoading(half_b));

    var swap = try router.planRoute(a, .{ .model = "half-b", .now_ms = 20 });
    defer swap.deinit(a);
    try std.testing.expect(swap == .load_cold);
    try std.testing.expectEqualSlices(usize, &.{half_a}, swap.load_cold.evict_slots);

    const acc = router.accounting();
    try std.testing.expectEqual((max_u64 / 2) + 100, acc.resident_bytes);
    try std.testing.expectEqual(@as(u32, 1), acc.loaded_count);
}

test "auto router: validation errors and transitioning targets never leak or corrupt state" {
    const a = std.testing.allocator;
    var router = policy.AutoRouterPolicy.init(a, .{ .usable_mem_bytes = 16 * gib });
    defer router.deinit();

    try std.testing.expectError(error.EmptyModelId, router.registerModel(.{ .id = "", .resident_bytes = gib }));
    const s0 = try router.registerModel(.{ .id = "m0", .aliases = &.{"a0"}, .resident_bytes = 4 * gib });
    try std.testing.expectError(error.DuplicateModelName, router.registerModel(.{ .id = "m0", .resident_bytes = gib }));
    try std.testing.expectError(error.DuplicateModelName, router.registerModel(.{ .id = "m1", .aliases = &.{"a0"}, .resident_bytes = gib }));
    try std.testing.expectError(error.DuplicateModelName, router.registerModel(.{ .id = "a0", .resident_bytes = gib }));

    try router.markLoading(s0);
    var loading_plan = try router.planRoute(a, .{ .model = "m0", .now_ms = 5 });
    defer loading_plan.deinit(a);
    try std.testing.expect(loading_plan == .busy_wait);
    try std.testing.expectEqual(policy.BusyReason.target_transitioning, loading_plan.busy_wait.reason);

    try std.testing.expectError(error.SlotNotReady, router.acquireStream(s0, 5));
    try router.markReady(s0, 10);
    try std.testing.expectError(error.StreamUnderflow, router.releaseStream(s0, 11));
    try std.testing.expectError(error.InvalidSlot, router.setPinned(99, true));

    // ApplyDecision re-checks victims if state changed between plan and apply.
    const s1 = try router.registerModel(.{ .id = "m1", .resident_bytes = 14 * gib });
    var stale_plan = try router.planRoute(a, .{ .model = "m1", .now_ms = 20 });
    defer stale_plan.deinit(a);
    try std.testing.expect(stale_plan == .load_cold);
    try std.testing.expectEqual(s1, stale_plan.load_cold.slot);
    try router.acquireStream(s0, 21);
    try std.testing.expectError(error.SlotBusy, router.applyDecision(&stale_plan, 22));
    try std.testing.expectEqual(policy.SlotState.ready, router.slot(s0).?.state);
}

fn oomProbe(allocator: std.mem.Allocator) !void {
    var router = policy.AutoRouterPolicy.init(allocator, .{ .usable_mem_bytes = 16 * gib });
    defer router.deinit();
    const s0 = try router.registerModel(.{ .id = "m0", .aliases = &.{ "x", "y" }, .resident_bytes = 10 * gib });
    _ = try router.registerModel(.{ .id = "m1", .aliases = &.{"z"}, .resident_bytes = 10 * gib });
    try router.markLoading(s0);
    try router.markReady(s0, 1);
    var plan = try router.planRoute(allocator, .{ .model = "m1", .now_ms = 2 });
    defer plan.deinit(allocator);
}

test "auto router: zero leaks under exhaustive OOM injection" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomProbe, .{});
}

test "auto router: stale eviction plan refused when pool admission becomes impossible" {
    const a = std.testing.allocator;
    var router = policy.AutoRouterPolicy.init(a, .{ .usable_mem_bytes = 100 * gib });
    defer router.deinit();

    const s_a = try router.registerModel(.{ .id = "slot-a", .resident_bytes = 40 * gib });
    const s_b = try router.registerModel(.{ .id = "slot-b", .resident_bytes = 60 * gib, .pinned = true });
    const s_t = try router.registerModel(.{ .id = "slot-t", .resident_bytes = 70 * gib });

    try router.markLoading(s_a);
    try router.markReady(s_a, 10);

    // Plan evicting A (40 GiB) to fit T (70 GiB) under 100 GiB ceiling.
    var plan = try router.planRoute(a, .{ .model = "slot-t", .now_ms = 20 });
    defer plan.deinit(a);
    try std.testing.expect(plan == .load_cold);
    try std.testing.expectEqual(s_t, plan.load_cold.slot);
    try std.testing.expectEqualSlices(usize, &.{s_a}, plan.load_cold.evict_slots);

    // Before apply, pinned B (60 GiB) loads: A + B = 100 GiB, so evicting A can no longer fit T.
    try router.markLoading(s_b);
    try router.markReady(s_b, 25);

    // Applying stale plan must fail without marking A evicting.
    try std.testing.expectError(error.InsufficientMemory, router.applyDecision(&plan, 30));
    try std.testing.expectEqual(policy.SlotState.ready, router.slot(s_a).?.state);

    // Duplicate victims in a crafted plan are also rejected without mutating A.
    var dup_slots = [_]usize{ s_a, s_a };
    const dup_plan: policy.Decision = .{ .load_cold = .{
        .slot = s_t,
        .match_kind = .exact_id,
        .evict_slots = &dup_slots,
        .freed_bytes = 80 * gib,
        .projected_resident_bytes = 70 * gib,
    } };
    try std.testing.expectError(error.InvalidTransition, router.applyDecision(&dup_plan, 31));
    try std.testing.expectEqual(policy.SlotState.ready, router.slot(s_a).?.state);
}

test "auto router: pinning an evicting slot is rejected and unload never drops a pinned slot" {
    const a = std.testing.allocator;
    var router = policy.AutoRouterPolicy.init(a, .{ .usable_mem_bytes = 64 * gib });
    defer router.deinit();

    const s_a = try router.registerModel(.{ .id = "slot-a", .resident_bytes = 20 * gib });
    try router.markLoading(s_a);
    try router.markReady(s_a, 10);
    try router.markEvicting(s_a);

    // Pinning an already-evicting slot must be refused so eviction cannot drop a pinned model.
    try std.testing.expectError(error.InvalidTransition, router.setPinned(s_a, true));
    try std.testing.expect(!router.slot(s_a).?.pinned);
    try router.markUnloaded(s_a);
    try std.testing.expectEqual(policy.SlotState.unloaded, router.slot(s_a).?.state);

    // Pinning an unloaded slot, loading it, and aborting a failed load back to unloaded stays allowed.
    try router.setPinned(s_a, true);
    try router.markLoading(s_a);
    try router.markUnloaded(s_a);
    try std.testing.expect(router.slot(s_a).?.pinned);
}
