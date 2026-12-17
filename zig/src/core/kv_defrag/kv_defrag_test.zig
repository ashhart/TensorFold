const std = @import("std");
const testing = std.testing;
const kv_defrag = @import("root.zig");
const planner = kv_defrag.planner;
const executor = kv_defrag.executor;

fn fillDeterministicPage(buf: []u8, block_id: u64, lineage: u64) void {
    var state: u64 = block_id *% 0x9E37_79B9_7F4A_7C15 ^ (lineage *% 0xBF58_476D_1CE4_E5B9) ^ 0xA5A5_5A5A_1234_5678;
    for (buf, 0..) |*byte, idx| {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const mixed = state *% 0x2545_F491_4F6C_DD1D;
        const v: u8 = @truncate((mixed >> 32) ^ idx);
        byte.* = if (v == 0) 0x5C else v;
    }
}

fn populateSwissCheese(store: *executor.SimulatedPageStore, page_bytes: usize) !void {
    var buf_stack: [4096]u8 = undefined;
    const payload = buf_stack[0..page_bytes];

    // Alternate occupied and free slots across 4 distinct agent lineages to create Swiss-cheese gaps.
    var slot_idx: usize = 0;
    var block_id: u64 = 100;
    while (slot_idx < store.total_pages) : (slot_idx += 1) {
        if (slot_idx % 2 == 0) {
            const lineage: u64 = (slot_idx / 2) % 4 + 1;
            fillDeterministicPage(payload, block_id, lineage);
            try store.writeBlock(slot_idx, block_id, lineage, 0, false, payload);
            block_id += 7;
        }
    }
}

test "swiss-cheese multi-agent fragmentation: bounded single-tick vs multi-tick full compaction" {
    const allocator = testing.allocator;
    const page_bytes: usize = 64;
    var store = try executor.SimulatedPageStore.init(allocator, 32, page_bytes);
    defer store.deinit();

    try populateSwissCheese(&store, page_bytes);

    const initial_metrics = store.metrics();
    try testing.expectEqual(@as(usize, 32), initial_metrics.total_pages);
    try testing.expectEqual(@as(usize, 16), initial_metrics.occupied_pages);
    try testing.expectEqual(@as(usize, 16), initial_metrics.free_pages);
    try testing.expectEqual(@as(usize, 16), initial_metrics.free_runs);
    try testing.expectEqual(@as(usize, 1), initial_metrics.largest_contiguous_free_run);
    try testing.expectEqual(@as(u16, 9375), initial_metrics.external_fragmentation_bps);

    const initial_sha = try store.logicalContentSha256(allocator);

    // Tick 1: byte budget (2 * page_bytes) is tighter than max_moves_per_tick (5), capping at 2 moves.
    const tick1_budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 5,
        .max_bytes_per_tick = 2 * page_bytes + 31,
        .page_bytes = page_bytes,
    };
    var plan1 = try planner.planCompaction(allocator, store.slots, tick1_budget);
    defer plan1.deinit();

    try testing.expectEqual(@as(usize, 2), plan1.effective_move_cap);
    try testing.expectEqual(@as(usize, 2), plan1.moves.len);
    try testing.expectEqual(@as(u64, 2 * page_bytes), plan1.planned_bytes);
    try testing.expect(plan1.budget_exhausted);
    try testing.expectEqual(@as(usize, 30), plan1.moves[0].src_page);
    try testing.expectEqual(@as(usize, 1), plan1.moves[0].dst_page);
    try testing.expectEqual(@as(usize, 28), plan1.moves[1].src_page);
    try testing.expectEqual(@as(usize, 3), plan1.moves[1].dst_page);
    try testing.expect(plan1.moves[0].must_zero_src);
    try testing.expect(plan1.moves[1].must_zero_src);

    const receipt1 = try store.executePlan(allocator, plan1.moves, tick1_budget);
    try testing.expectEqual(@as(usize, 2), receipt1.moves_applied);
    try testing.expectEqual(@as(usize, 6), receipt1.audit_events_verified);
    try testing.expectEqual(plan1.projected_after, receipt1.metrics_after);
    try testing.expectEqualSlices(u8, &initial_sha, &receipt1.logical_sha_before);
    try testing.expectEqualSlices(u8, &initial_sha, &receipt1.logical_sha_after);
    try testing.expect(receipt1.metrics_after.largest_contiguous_free_run > initial_metrics.largest_contiguous_free_run);
    try testing.expectEqual(@as(usize, 5), receipt1.metrics_after.largest_contiguous_free_run);
    try testing.expect(receipt1.metrics_after.external_fragmentation_bps < initial_metrics.external_fragmentation_bps);
    try testing.expect(try store.isPageZeroed(30));
    try testing.expect(try store.isPageZeroed(28));
    try testing.expect(store.isStagingZeroed());

    // Continue bounded ticks (3 moves/tick) until compaction converges to 0 bps fragmentation.
    const step_budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 3,
        .max_bytes_per_tick = 3 * page_bytes,
        .page_bytes = page_bytes,
    };
    var ticks: usize = 1;
    var total_moves: usize = receipt1.moves_applied;
    while (true) {
        var next_plan = try planner.planCompaction(allocator, store.slots, step_budget);
        defer next_plan.deinit();
        if (next_plan.moves.len == 0) break;

        const prev_run = store.metrics().largest_contiguous_free_run;
        const receipt = try store.executePlan(allocator, next_plan.moves, step_budget);
        try testing.expectEqual(next_plan.projected_after, receipt.metrics_after);
        try testing.expectEqualSlices(u8, &initial_sha, &receipt.logical_sha_after);
        try testing.expect(receipt.metrics_after.largest_contiguous_free_run > prev_run);
        for (next_plan.moves) |step| {
            try testing.expect(try store.isPageZeroed(step.src_page));
        }
        ticks += 1;
        total_moves += receipt.moves_applied;
        try testing.expect(ticks <= 16);
    }

    // Minimal move count for 16 alternating pages in 32 slots is exactly 8 moves.
    try testing.expectEqual(@as(usize, 8), total_moves);
    const final_metrics = store.metrics();
    try testing.expectEqual(@as(usize, 16), final_metrics.free_pages);
    try testing.expectEqual(@as(usize, 16), final_metrics.largest_contiguous_free_run);
    try testing.expectEqual(@as(usize, 16), final_metrics.trailing_contiguous_free_run);
    try testing.expectEqual(@as(usize, 1), final_metrics.free_runs);
    try testing.expectEqual(@as(u16, 0), final_metrics.external_fragmentation_bps);
    const final_sha = try store.logicalContentSha256(allocator);
    try testing.expectEqualSlices(u8, &initial_sha, &final_sha);

    // Subsequent compaction pass is a zero-move no-op.
    const noop = try executor.compactTick(&store, allocator, step_budget);
    try testing.expectEqual(@as(usize, 0), noop.moves_applied);
    try testing.expectEqual(@as(u64, 0), noop.bytes_copied);
}

test "active-lease and pinned-page immovability proof with PageInUse fail-closed guard" {
    const allocator = testing.allocator;
    const page_bytes: usize = 128;
    var store = try executor.SimulatedPageStore.init(allocator, 12, page_bytes);
    defer store.deinit();

    var payload: [page_bytes]u8 = undefined;

    // Mixed pool with free holes, movable pages, pinned slots (3, 11) and leased slots (9, 11).
    const entries = [_]struct { slot: usize, id: u64, leases: u32, pinned: bool }{
        .{ .slot = 1, .id = 10, .leases = 0, .pinned = false },
        .{ .slot = 3, .id = 20, .leases = 0, .pinned = true },
        .{ .slot = 5, .id = 30, .leases = 0, .pinned = false },
        .{ .slot = 7, .id = 40, .leases = 0, .pinned = false },
        .{ .slot = 9, .id = 50, .leases = 2, .pinned = false },
        .{ .slot = 10, .id = 60, .leases = 0, .pinned = false },
        .{ .slot = 11, .id = 70, .leases = 1, .pinned = true },
    };
    for (entries) |entry| {
        fillDeterministicPage(&payload, entry.id, 9);
        try store.writeBlock(entry.slot, entry.id, 9, entry.leases, entry.pinned, &payload);
    }

    const before_sha = try store.logicalContentSha256(allocator);
    const before_metrics = store.metrics();
    try testing.expectEqual(@as(usize, 5), before_metrics.free_pages);
    try testing.expectEqual(@as(usize, 1), before_metrics.largest_contiguous_free_run);
    try testing.expectEqual(@as(usize, 3), before_metrics.immovable_pages);

    const budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 16,
        .max_bytes_per_tick = 16 * page_bytes,
        .page_bytes = page_bytes,
    };
    var plan = try planner.planCompaction(allocator, store.slots, budget);
    defer plan.deinit();

    try testing.expect(plan.skipped_immovable >= 2);
    for (plan.moves) |step| {
        try testing.expect(step.src_page != 3);
        try testing.expect(step.src_page != 9);
        try testing.expect(step.src_page != 11);
    }

    const receipt = try store.executePlan(allocator, plan.moves, budget);
    try testing.expectEqual(plan.projected_after, receipt.metrics_after);
    try testing.expectEqualSlices(u8, &before_sha, &receipt.logical_sha_after);
    try testing.expect(receipt.metrics_after.largest_contiguous_free_run > before_metrics.largest_contiguous_free_run);

    // Leased and pinned blocks must remain pinned to their original physical slots.
    try testing.expectEqual(@as(?usize, 3), store.findLogicalBlock(20));
    try testing.expectEqual(@as(?usize, 9), store.findLogicalBlock(50));
    try testing.expectEqual(@as(?usize, 11), store.findLogicalBlock(70));

    // Find a currently free slot for forced illegal move attempts.
    var free_slot: usize = 0;
    for (store.slots, 0..) |slot, idx| {
        if (slot == null) {
            free_slot = idx;
            break;
        }
    }

    // Forced move of an actively leased page must fail closed with error.PageInUse.
    const forced_leased = [_]planner.MoveStep{.{
        .src_page = 9,
        .dst_page = free_slot,
        .logical_block_id = 50,
        .must_zero_src = true,
    }};
    try testing.expectError(error.PageInUse, store.executePlan(allocator, &forced_leased, budget));
    try testing.expectEqual(@as(?usize, 9), store.findLogicalBlock(50));
    try testing.expect(store.slots[free_slot] == null);
    try testing.expect(try store.isPageZeroed(free_slot));

    // Forced move of a pinned page must fail closed with error.PageInUse.
    const forced_pinned = [_]planner.MoveStep{.{
        .src_page = 3,
        .dst_page = free_slot,
        .logical_block_id = 20,
        .must_zero_src = true,
    }};
    try testing.expectError(error.PageInUse, store.executePlan(allocator, &forced_pinned, budget));
    try testing.expectEqual(@as(?usize, 3), store.findLogicalBlock(20));
    try testing.expectEqualSlices(u8, &before_sha, &(try store.logicalContentSha256(allocator)));

    // Releasing leases and unpinning allows the remaining tail pages to compact to 0 bps.
    try store.setPinned(3, false);
    try store.setLeases(9, 0);
    try store.setLeases(11, 0);
    try store.setPinned(11, false);

    const final_receipt = try executor.compactTick(&store, allocator, budget);
    try testing.expect(final_receipt.moves_applied > 0);
    try testing.expectEqual(@as(usize, 5), final_receipt.metrics_after.largest_contiguous_free_run);
    try testing.expectEqual(@as(u16, 0), final_receipt.metrics_after.external_fragmentation_bps);
    try testing.expectEqualSlices(u8, &before_sha, &final_receipt.logical_sha_after);
}

test "bit-exact logical SHA-256 invariance and strict zero-on-reclaim across 4KiB pages" {
    const allocator = testing.allocator;
    const page_bytes: usize = 4096;
    var store = try executor.SimulatedPageStore.init(allocator, 10, page_bytes);
    defer store.deinit();

    var expected_pages: [5][page_bytes]u8 = undefined;
    const ids = [_]u64{ 9001, 42, 777, 13, 50000 };
    const initial_slots = [_]usize{ 1, 3, 5, 7, 9 };

    for (ids, initial_slots, 0..) |id, slot_idx, idx| {
        fillDeterministicPage(&expected_pages[idx], id, idx + 100);
        try store.writeBlock(slot_idx, id, idx + 100, 0, false, &expected_pages[idx]);
    }

    const before_sha = try store.logicalContentSha256(allocator);
    const budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 10,
        .max_bytes_per_tick = 10 * page_bytes,
        .page_bytes = page_bytes,
    };

    var plan = try planner.planCompaction(allocator, store.slots, budget);
    defer plan.deinit();
    try testing.expect(plan.moves.len > 0);

    const receipt = try store.executePlan(allocator, plan.moves, budget);
    try testing.expectEqualSlices(u8, &before_sha, &receipt.logical_sha_after);
    try testing.expect(receipt.reclaimed_pages_all_zero);
    try testing.expectEqual(plan.moves.len * 3, receipt.audit_events_verified);
    try testing.expectEqual(@as(u64, plan.moves.len * page_bytes), receipt.bytes_copied);
    try testing.expectEqual(@as(u64, plan.moves.len * page_bytes), receipt.bytes_zeroed);
    try testing.expectEqual(@as(usize, 5), receipt.metrics_after.largest_contiguous_free_run);
    try testing.expectEqual(@as(u16, 0), receipt.metrics_after.external_fragmentation_bps);

    // Every logical block's bytes at its post-compaction slot must be bit-for-bit identical.
    for (ids, 0..) |id, idx| {
        const current_slot = store.findLogicalBlock(id) orelse return error.TestUnexpectedResult;
        const actual = try store.pageSlice(current_slot);
        try testing.expectEqualSlices(u8, &expected_pages[idx], actual);
    }

    // Every vacated physical slot and the staging buffer must be 100% zeroed (0x00).
    for (plan.moves) |step| {
        try testing.expect(store.slots[step.src_page] == null);
        try testing.expect(try store.isPageZeroed(step.src_page));
    }
    for (store.slots, 0..) |slot, idx| {
        if (slot == null) try testing.expect(try store.isPageZeroed(idx));
    }
    try testing.expect(store.isStagingZeroed());
}

test "permutation invariance and repeatability determinism" {
    const allocator = testing.allocator;
    const page_bytes: usize = 64;

    const specs = [_]struct { slot: usize, id: u64, lineage: u64 }{
        .{ .slot = 1, .id = 808, .lineage = 2 },
        .{ .slot = 4, .id = 101, .lineage = 1 },
        .{ .slot = 6, .id = 505, .lineage = 3 },
        .{ .slot = 9, .id = 202, .lineage = 1 },
        .{ .slot = 11, .id = 909, .lineage = 4 },
        .{ .slot = 14, .id = 303, .lineage = 2 },
        .{ .slot = 15, .id = 404, .lineage = 3 },
    };

    var store_fwd = try executor.SimulatedPageStore.init(allocator, 16, page_bytes);
    defer store_fwd.deinit();
    var store_rev = try executor.SimulatedPageStore.init(allocator, 16, page_bytes);
    defer store_rev.deinit();
    var store_alt_layout = try executor.SimulatedPageStore.init(allocator, 16, page_bytes);
    defer store_alt_layout.deinit();

    var payload: [page_bytes]u8 = undefined;
    for (specs) |s| {
        fillDeterministicPage(&payload, s.id, s.lineage);
        try store_fwd.writeBlock(s.slot, s.id, s.lineage, 0, false, &payload);
    }
    var rev_idx: usize = specs.len;
    while (rev_idx > 0) {
        rev_idx -= 1;
        const s = specs[rev_idx];
        fillDeterministicPage(&payload, s.id, s.lineage);
        try store_rev.writeBlock(s.slot, s.id, s.lineage, 0, false, &payload);
    }
    // Same logical blocks placed at different physical slots must share the exact same logical SHA-256.
    const alt_slots = [_]usize{ 0, 2, 3, 7, 8, 12, 13 };
    for (specs, alt_slots) |s, alt_slot| {
        fillDeterministicPage(&payload, s.id, s.lineage);
        try store_alt_layout.writeBlock(alt_slot, s.id, s.lineage, 0, false, &payload);
    }

    const sha_fwd = try store_fwd.logicalContentSha256(allocator);
    const sha_rev = try store_rev.logicalContentSha256(allocator);
    const sha_alt = try store_alt_layout.logicalContentSha256(allocator);
    try testing.expectEqualSlices(u8, &sha_fwd, &sha_rev);
    try testing.expectEqualSlices(u8, &sha_fwd, &sha_alt);

    const budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 16,
        .max_bytes_per_tick = 16 * page_bytes,
        .page_bytes = page_bytes,
    };

    var plan_fwd = try planner.planCompaction(allocator, store_fwd.slots, budget);
    defer plan_fwd.deinit();

    // Repeatability: 16 consecutive planning calls produce identical MoveStep sequences.
    for (0..16) |_| {
        var plan_rep = try planner.planCompaction(allocator, store_rev.slots, budget);
        defer plan_rep.deinit();
        try testing.expectEqualSlices(planner.MoveStep, plan_fwd.moves, plan_rep.moves);
        try testing.expectEqual(plan_fwd.before, plan_rep.before);
        try testing.expectEqual(plan_fwd.projected_after, plan_rep.projected_after);
    }

    const receipt_fwd = try store_fwd.executePlan(allocator, plan_fwd.moves, budget);
    const receipt_rev = try executor.compactTick(&store_rev, allocator, budget);
    try testing.expectEqualSlices(u8, &receipt_fwd.logical_sha_after, &receipt_rev.logical_sha_after);
    try testing.expectEqual(receipt_fwd.metrics_after, receipt_rev.metrics_after);
    try testing.expectEqualSlices(u8, store_fwd.backing, store_rev.backing);
}

test "negative controls: zero pool, full pool, zero budget, bounds, duplicates, cycles and corruption" {
    const allocator = testing.allocator;
    const page_bytes: usize = 64;
    const budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 8,
        .max_bytes_per_tick = 8 * page_bytes,
        .page_bytes = page_bytes,
    };

    // Zero-page pool and zero page_bytes.
    try testing.expectError(error.InvalidPageSize, executor.SimulatedPageStore.init(allocator, 4, 0));
    try testing.expectError(
        error.CapacityOverflow,
        executor.SimulatedPageStore.init(allocator, std.math.maxInt(usize), page_bytes),
    );
    var empty_store = try executor.SimulatedPageStore.init(allocator, 0, page_bytes);
    defer empty_store.deinit();
    try testing.expectEqual(@as(usize, 0), empty_store.metrics().total_pages);
    try testing.expectEqual(@as(u16, 0), empty_store.metrics().external_fragmentation_bps);
    const empty_receipt = try executor.compactTick(&empty_store, allocator, budget);
    try testing.expectEqual(@as(usize, 0), empty_receipt.moves_applied);

    // Invalid budget page_bytes == 0.
    try testing.expectError(
        error.InvalidPageSize,
        planner.planCompaction(allocator, empty_store.slots, .{
            .max_moves_per_tick = 1,
            .max_bytes_per_tick = 64,
            .page_bytes = 0,
        }),
    );

    // Full pool produces 0 moves.
    var full_store = try executor.SimulatedPageStore.init(allocator, 4, page_bytes);
    defer full_store.deinit();
    var payload: [page_bytes]u8 = undefined;
    for (0..4) |idx| {
        fillDeterministicPage(&payload, idx + 1, 1);
        try full_store.writeBlock(idx, idx + 1, 1, 0, false, &payload);
    }
    try testing.expectEqual(@as(u16, 0), full_store.metrics().external_fragmentation_bps);
    const full_receipt = try executor.compactTick(&full_store, allocator, budget);
    try testing.expectEqual(@as(usize, 0), full_receipt.moves_applied);

    // Fragmented pool for zero-budget and malformed-move negative controls.
    var store = try executor.SimulatedPageStore.init(allocator, 6, page_bytes);
    defer store.deinit();
    fillDeterministicPage(&payload, 10, 1);
    try store.writeBlock(1, 10, 1, 0, false, &payload);
    fillDeterministicPage(&payload, 20, 1);
    try store.writeBlock(3, 20, 1, 0, false, &payload);
    fillDeterministicPage(&payload, 30, 1);
    try store.writeBlock(5, 30, 1, 0, false, &payload);
    const baseline_sha = try store.logicalContentSha256(allocator);

    // Zero move budget and sub-page byte budget yield immediately without mutating store.
    var zero_move_plan = try planner.planCompaction(allocator, store.slots, .{
        .max_moves_per_tick = 0,
        .max_bytes_per_tick = 1024,
        .page_bytes = page_bytes,
    });
    defer zero_move_plan.deinit();
    try testing.expectEqual(@as(usize, 0), zero_move_plan.moves.len);
    try testing.expect(zero_move_plan.budget_exhausted);

    var sub_page_plan = try planner.planCompaction(allocator, store.slots, .{
        .max_moves_per_tick = 4,
        .max_bytes_per_tick = page_bytes - 1,
        .page_bytes = page_bytes,
    });
    defer sub_page_plan.deinit();
    try testing.expectEqual(@as(usize, 0), sub_page_plan.moves.len);
    try testing.expect(sub_page_plan.budget_exhausted);

    // Out-of-range src and dst indices.
    try testing.expectError(error.OutOfRangePage, store.executePlan(allocator, &.{.{
        .src_page = 6,
        .dst_page = 0,
        .logical_block_id = 30,
        .must_zero_src = true,
    }}, budget));
    try testing.expectError(error.OutOfRangePage, store.executePlan(allocator, &.{.{
        .src_page = 5,
        .dst_page = 9,
        .logical_block_id = 30,
        .must_zero_src = true,
    }}, budget));

    // Free src, occupied dst, self-move, must_zero_src=false, wrong logical_block_id.
    try testing.expectError(error.SourceNotOccupied, store.executePlan(allocator, &.{.{
        .src_page = 0,
        .dst_page = 2,
        .logical_block_id = 10,
        .must_zero_src = true,
    }}, budget));
    try testing.expectError(error.DestinationOccupied, store.executePlan(allocator, &.{.{
        .src_page = 5,
        .dst_page = 1,
        .logical_block_id = 30,
        .must_zero_src = true,
    }}, budget));
    try testing.expectError(error.OverlappingMove, store.executePlan(allocator, &.{.{
        .src_page = 5,
        .dst_page = 5,
        .logical_block_id = 30,
        .must_zero_src = true,
    }}, budget));
    try testing.expectError(error.ZeroOnReclaimRequired, store.executePlan(allocator, &.{.{
        .src_page = 5,
        .dst_page = 0,
        .logical_block_id = 30,
        .must_zero_src = false,
    }}, budget));
    try testing.expectError(error.LogicalBlockMismatch, store.executePlan(allocator, &.{.{
        .src_page = 5,
        .dst_page = 0,
        .logical_block_id = 999,
        .must_zero_src = true,
    }}, budget));

    // Duplicate destination, duplicate source, and budget exceeded.
    try testing.expectError(error.DuplicateDestination, store.executePlan(allocator, &.{
        .{ .src_page = 5, .dst_page = 0, .logical_block_id = 30, .must_zero_src = true },
        .{ .src_page = 3, .dst_page = 0, .logical_block_id = 20, .must_zero_src = true },
    }, budget));
    try testing.expectError(error.DuplicateSource, store.executePlan(allocator, &.{
        .{ .src_page = 5, .dst_page = 0, .logical_block_id = 30, .must_zero_src = true },
        .{ .src_page = 5, .dst_page = 2, .logical_block_id = 30, .must_zero_src = true },
    }, budget));
    try testing.expectError(error.BudgetExceeded, store.executePlan(allocator, &.{
        .{ .src_page = 5, .dst_page = 0, .logical_block_id = 30, .must_zero_src = true },
        .{ .src_page = 3, .dst_page = 2, .logical_block_id = 20, .must_zero_src = true },
    }, .{
        .max_moves_per_tick = 1,
        .max_bytes_per_tick = 8 * page_bytes,
        .page_bytes = page_bytes,
    }));

    // Duplicate logical block in raw slot snapshot rejected fail-closed.
    const dup_slots = [_]planner.Slot{
        .{ .logical_block_id = 7, .seq_lineage = 1 },
        null,
        .{ .logical_block_id = 7, .seq_lineage = 2 },
    };
    try testing.expectError(error.DuplicateLogicalBlock, planner.planCompaction(allocator, &dup_slots, budget));

    // Store must still be 100% untouched after all rejected operations.
    try testing.expectEqualSlices(u8, &baseline_sha, &(try store.logicalContentSha256(allocator)));

    // Single-bit backing corruption detected before any slot flip.
    const corrupted_slice = try store.pageSliceMut(5);
    corrupted_slice[0] ^= 0x01;
    try testing.expectError(error.DigestMismatch, executor.compactTick(&store, allocator, budget));
    try testing.expectEqual(@as(?usize, 5), store.findLogicalBlock(30));
    try testing.expect(store.slots[0] == null);
}

fn oomWorkflowScenario(allocator: std.mem.Allocator) !void {
    const page_bytes: usize = 64;
    var store = try executor.SimulatedPageStore.init(allocator, 16, page_bytes);
    defer store.deinit();

    try populateSwissCheese(&store, page_bytes);
    try store.setLeases(14, 1);
    try store.setPinned(10, true);

    const before_sha = try store.logicalContentSha256(allocator);
    const budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 2,
        .max_bytes_per_tick = 2 * page_bytes,
        .page_bytes = page_bytes,
    };

    const r1 = try executor.compactTick(&store, allocator, budget);
    try testing.expectEqualSlices(u8, &before_sha, &r1.logical_sha_after);
    const r2 = try executor.compactTick(&store, allocator, .{
        .max_moves_per_tick = 8,
        .max_bytes_per_tick = 8 * page_bytes,
        .page_bytes = page_bytes,
    });
    try testing.expectEqualSlices(u8, &before_sha, &r2.logical_sha_after);
    try testing.expectEqual(@as(?usize, 14), store.findLogicalBlock(store.slots[14].?.logical_block_id));
    try testing.expectEqual(@as(?usize, 10), store.findLogicalBlock(store.slots[10].?.logical_block_id));
}

fn oomAtomicityScenario(allocator: std.mem.Allocator) !void {
    const page_bytes: usize = 64;
    var store = try executor.SimulatedPageStore.init(testing.allocator, 12, page_bytes);
    defer store.deinit();
    try populateSwissCheese(&store, page_bytes);
    const baseline_sha = try store.logicalContentSha256(testing.allocator);
    const baseline_metrics = store.metrics();

    const budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 4,
        .max_bytes_per_tick = 4 * page_bytes,
        .page_bytes = page_bytes,
    };
    const result = executor.compactTick(&store, allocator, budget) catch |err| {
        if (err == error.OutOfMemory) {
            const current_sha = try store.logicalContentSha256(testing.allocator);
            try testing.expectEqualSlices(u8, &baseline_sha, &current_sha);
            try testing.expectEqual(baseline_metrics, store.metrics());
        }
        return err;
    };
    try testing.expectEqualSlices(u8, &baseline_sha, &result.logical_sha_after);
}

test "allocation failure resilience and zero leaks" {
    try testing.checkAllAllocationFailures(testing.allocator, oomWorkflowScenario, .{});
    try testing.checkAllAllocationFailures(testing.allocator, oomAtomicityScenario, .{});
}
