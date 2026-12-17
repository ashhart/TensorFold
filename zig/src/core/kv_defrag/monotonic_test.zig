const std = @import("std");
const testing = std.testing;
const planner = @import("planner.zig");
const executor = @import("executor.zig");

fn asymmetricStore(allocator: std.mem.Allocator) !executor.SimulatedPageStore {
    var store = try executor.SimulatedPageStore.init(allocator, 6, 64);
    errdefer store.deinit();
    try store.writeBlock(3, 10, 1, 0, false, &@as([64]u8, @splat(0xA3)));
    try store.writeBlock(5, 20, 2, 0, false, &@as([64]u8, @splat(0xB5)));
    return store;
}

test "asymmetric holes preserve the largest free run on every bounded tick" {
    const budgets = [_]planner.CompactionBudget{
        .{ .max_moves_per_tick = 1, .max_bytes_per_tick = 64, .page_bytes = 64 },
        .{ .max_moves_per_tick = 4, .max_bytes_per_tick = 64, .page_bytes = 64 },
        .{ .max_moves_per_tick = 1, .max_bytes_per_tick = 256, .page_bytes = 64 },
        .{ .max_moves_per_tick = 2, .max_bytes_per_tick = 128, .page_bytes = 64 },
    };
    for (budgets) |budget| {
        var store = try asymmetricStore(testing.allocator);
        defer store.deinit();
        const sha = try store.logicalContentSha256(testing.allocator);
        try testing.expectEqual(@as(usize, 3), store.metrics().largest_contiguous_free_run);
        try testing.expectEqual(@as(u16, 2500), store.metrics().external_fragmentation_bps);

        for (0..3) |tick| {
            var plan = try planner.planCompaction(testing.allocator, store.slots, budget);
            defer plan.deinit();
            const receipt = try store.executePlan(testing.allocator, plan.moves, budget);
            try testing.expect(receipt.metrics_after.largest_contiguous_free_run >=
                receipt.metrics_before.largest_contiguous_free_run);
            try testing.expectEqual(plan.projected_after, receipt.metrics_after);
            try testing.expectEqualSlices(u8, &sha, &receipt.logical_sha_after);
            try testing.expectEqual(@as(usize, 4), receipt.metrics_after.largest_contiguous_free_run);
            try testing.expectEqual(@as(u16, 0), receipt.metrics_after.external_fragmentation_bps);
            try testing.expectEqual(@as(usize, if (tick == 0) 1 else 0), receipt.moves_applied);
            if (tick == 0) {
                try testing.expectEqual(@as(usize, 3), plan.moves[0].src_page);
                try testing.expectEqual(@as(usize, 0), plan.moves[0].dst_page);
            }
            for (plan.moves) |step| try testing.expect(try store.isPageZeroed(step.src_page));
            try testing.expect(store.isStagingZeroed());
        }
    }
}

test "executor rejects regressing prefixes before touching metadata or bytes" {
    var store = try asymmetricStore(testing.allocator);
    defer store.deinit();
    const backing = store.backing[0..384].*;
    const slots = store.slots[0..6].*;
    const staging = store.staging[0..64].*;
    const sha = try store.logicalContentSha256(testing.allocator);
    const budget: planner.CompactionBudget = .{
        .max_moves_per_tick = 2,
        .max_bytes_per_tick = 128,
        .page_bytes = 64,
    };
    const recovering = [_]planner.MoveStep{
        .{ .src_page = 5, .dst_page = 0, .logical_block_id = 20 },
        .{ .src_page = 3, .dst_page = 1, .logical_block_id = 10 },
    };
    for ([_][]const planner.MoveStep{ recovering[0..1], &recovering }) |moves| {
        for ([_]?planner.CompactionBudget{ null, budget }) |limit| {
            try testing.expectError(error.FreeRunRegression, planner.validatePlan(testing.allocator, slots[0..], moves, limit));
            try testing.expectError(error.FreeRunRegression, store.executePlan(testing.allocator, moves, limit));
            try testing.expectEqualSlices(u8, &backing, store.backing);
            try testing.expectEqualSlices(planner.Slot, &slots, store.slots);
            try testing.expectEqualSlices(u8, &staging, store.staging);
            try testing.expectEqualSlices(u8, &sha, &(try store.logicalContentSha256(testing.allocator)));
        }
    }

    // The second step must also be checked against an earlier prefix's improved or preserved run.
    var late = try executor.SimulatedPageStore.init(testing.allocator, 7, 64);
    defer late.deinit();
    try late.writeBlock(5, 10, 1, 0, false, &@as([64]u8, @splat(0xA3)));
    try late.writeBlock(6, 20, 2, 0, false, &@as([64]u8, @splat(0xB5)));
    const late_backing = late.backing[0..448].*;
    const late_slots = late.slots[0..7].*;
    try testing.expectError(error.FreeRunRegression, late.executePlan(testing.allocator, &.{
        .{ .src_page = 5, .dst_page = 0, .logical_block_id = 10 },
        .{ .src_page = 6, .dst_page = 2, .logical_block_id = 20 },
    }, budget));
    try testing.expectEqualSlices(u8, &late_backing, late.backing);
    try testing.expectEqualSlices(planner.Slot, &late_slots, late.slots);
    try testing.expect(late.isStagingZeroed());
}

fn hasSafeMove(slots: [6]planner.Slot) bool {
    const largest = planner.computeMetrics(&slots).largest_contiguous_free_run;
    for (slots, 0..) |slot, src| {
        const occ = slot orelse continue;
        if (!occ.isMovable()) continue;
        for (0..src) |dst| {
            if (slots[dst] != null) continue;
            var next = slots;
            next[dst] = occ;
            next[src] = null;
            if (planner.computeMetrics(&next).largest_contiguous_free_run >= largest) return true;
        }
    }
    return false;
}

test "all six-page occupancy and immovability layouts have monotonic bounded prefixes and ticks" {
    for (0..4096) |layout| {
        var initial: [6]planner.Slot = undefined;
        var encoded = layout;
        for (&initial, 0..) |*slot, page| {
            const kind = encoded % 4;
            encoded /= 4;
            slot.* = if (kind == 0) null else .{
                .logical_block_id = page + 1,
                .seq_lineage = page % 2,
                .active_leases = if (kind == 2) 1 else 0,
                .pinned = kind == 3,
            };
        }
        for (0..4) |cap| {
            var current = initial;
            const budget: planner.CompactionBudget = .{
                .max_moves_per_tick = cap,
                .max_bytes_per_tick = 3 * 64 + 31,
                .page_bytes = 64,
            };
            var converged = false;
            for (0..16) |_| {
                const before_slots = current;
                const before = planner.computeMetrics(&current);
                var plan = try planner.planCompaction(testing.allocator, &current, budget);
                defer plan.deinit();
                var repeated = try planner.planCompaction(testing.allocator, &current, budget);
                defer repeated.deinit();
                try testing.expectEqualSlices(planner.MoveStep, plan.moves, repeated.moves);
                try testing.expectEqual(plan.projected_after, repeated.projected_after);
                try planner.validatePlan(testing.allocator, &current, plan.moves, budget);
                try testing.expect(plan.moves.len <= cap);
                try testing.expect(plan.planned_bytes <= budget.max_bytes_per_tick);
                var used: [6]bool = @splat(false);
                var largest = before.largest_contiguous_free_run;
                for (plan.moves) |step| {
                    try testing.expect(step.src_page > step.dst_page);
                    try testing.expect(before_slots[step.src_page] != null);
                    try testing.expect(before_slots[step.src_page].?.isMovable());
                    try testing.expect(before_slots[step.dst_page] == null);
                    try testing.expect(!used[step.src_page] and !used[step.dst_page]);
                    try testing.expect(step.must_zero_src);
                    used[step.src_page] = true;
                    used[step.dst_page] = true;
                    current[step.dst_page] = current[step.src_page];
                    current[step.src_page] = null;
                    const after = planner.computeMetrics(&current);
                    try testing.expect(after.largest_contiguous_free_run >= largest);
                    largest = after.largest_contiguous_free_run;
                }
                const after = planner.computeMetrics(&current);
                try testing.expectEqual(plan.projected_after, after);
                try testing.expectEqual(before.free_pages, after.free_pages);
                try testing.expect(after.external_fragmentation_bps <= before.external_fragmentation_bps);
                for (initial, 0..) |slot, page| {
                    if (slot) |occ| {
                        if (!occ.isMovable()) try testing.expectEqual(slot, current[page]);
                    }
                }
                if (plan.moves.len == 0) {
                    if (cap > 0 and after.external_fragmentation_bps != 0) {
                        try testing.expect(!hasSafeMove(current));
                    }
                    converged = true;
                    break;
                }
            }
            try testing.expect(converged);
        }
    }
}

fn oomAsymmetricScenario(allocator: std.mem.Allocator) !void {
    var store = try asymmetricStore(testing.allocator);
    defer store.deinit();
    const backing = store.backing[0..384].*;
    const slots = store.slots[0..6].*;
    const staging = store.staging[0..64].*;
    const sha = try store.logicalContentSha256(testing.allocator);
    const result = executor.compactTick(&store, allocator, .{
        .max_moves_per_tick = 1,
        .max_bytes_per_tick = 64,
        .page_bytes = 64,
    }) catch |err| {
        if (err == error.OutOfMemory) {
            try testing.expectEqualSlices(u8, &backing, store.backing);
            try testing.expectEqualSlices(planner.Slot, &slots, store.slots);
            try testing.expectEqualSlices(u8, &staging, store.staging);
            try testing.expectEqualSlices(u8, &sha, &(try store.logicalContentSha256(testing.allocator)));
        }
        return err;
    };
    try testing.expectEqual(@as(usize, 4), result.metrics_after.largest_contiguous_free_run);
    try testing.expectEqualSlices(u8, &sha, &result.logical_sha_after);
    try testing.expect(try store.isPageZeroed(3));
    try testing.expect(store.isStagingZeroed());
}

test "allocation failures leave the asymmetric pool physically and logically unchanged" {
    try testing.checkAllAllocationFailures(testing.allocator, oomAsymmetricScenario, .{});
}
