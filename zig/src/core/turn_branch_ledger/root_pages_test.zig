const std = @import("std");
const tbl = @import("root.zig");
const rev: [32]u8 = @splat(1);

fn rootReq(offset: u32, total: u32, owned: u32, checkpoint: u32, tag: u8) tbl.RootReq {
    return .{
        .anchor = .{
            .token_offset = offset,
            .shared_pages = 0,
            .prefix_sha256 = @splat(tag),
            .utf8_safe_boundary = true,
        },
        .total_tokens = total,
        .delta_pages = owned,
        .root_checkpoint_pages = checkpoint,
        .weight_revision_sha = rev,
    };
}

fn forkReq(parent: u64, shared: u32, delta: u32) tbl.ForkReq {
    return .{
        .parent_branch_id = parent,
        .kind = .tool_fork,
        .anchor = .{
            .token_offset = 128,
            .shared_pages = shared,
            .prefix_sha256 = @splat(2),
            .utf8_safe_boundary = true,
        },
        .total_tokens = 256,
        .delta_pages = delta,
        .weight_revision_sha = rev,
    };
}

test "root rollback retains explicit prefix ownership with matching forking and exact page accounting" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 4 });
    var ledger = try tbl.BranchLedger.init(failing.allocator(), .{ .max_branches = 8, .max_physical_pages = 9 });
    defer ledger.deinit();
    const root = try ledger.createRoot(rootReq(128, 256, 4, 2, 2));
    const other_root = try ledger.createRoot(rootReq(128, 128, 1, 1, 3));
    var unrelated = forkReq(other_root, 1, 1);
    unrelated.anchor.prefix_sha256 = @splat(3);
    const other_child = try ledger.forkBranch(unrelated);
    const other_sibling = try ledger.forkBranch(unrelated);
    const ancestor_before = ledger.getBranchInfo(other_root).?;
    const child_before = ledger.getBranchInfo(other_child).?;
    const sibling_before = ledger.getBranchInfo(other_sibling).?;
    try std.testing.expectEqual(@as(u32, 7), ledger.snapshotStats().used_physical_pages);

    const mid = try ledger.rollbackToAnchor(root, 192);
    try std.testing.expectEqual(@as(u32, 3), mid.kept_delta_pages);
    try std.testing.expectEqual(@as(u32, 2), mid.preserved_checkpoint_pages);
    try std.testing.expectEqual(@as(u32, 1), mid.reclaimed_delta_pages);
    const at_anchor = try ledger.rollbackToAnchor(root, 128);
    try std.testing.expectEqual(@as(u32, 2), at_anchor.kept_delta_pages);
    try std.testing.expectEqual(@as(u32, 1), at_anchor.reclaimed_delta_pages);
    try std.testing.expectEqual(@as(u32, 0), at_anchor.preserved_shared_pages);
    try std.testing.expectEqual(@as(u32, 5), ledger.snapshotStats().used_physical_pages);
    try std.testing.expectEqual(@as(u64, 2), ledger.snapshotStats().total_reclaimed_pages);
    const repeated = try ledger.rollbackToAnchor(root, 128);
    try std.testing.expectEqual(@as(u32, 2), repeated.kept_delta_pages);
    try std.testing.expectEqual(@as(u32, 0), repeated.reclaimed_delta_pages);
    const root_after = ledger.getBranchInfo(root).?;
    try std.testing.expectEqual(@as(u32, 128), root_after.total_tokens);
    try std.testing.expectEqual(@as(u32, 2), root_after.node.root_checkpoint_pages);

    const match = ledger.matchBestBranch(rev, @splat(2), 128).?;
    try std.testing.expectEqual(root, match.branch_id);
    try std.testing.expectEqual(@as(u32, 2), match.root_checkpoint_pages);
    const before_reject = ledger.snapshotStats();
    try std.testing.expectError(error.InvalidSharedPages, ledger.forkBranch(forkReq(root, 3, 1)));
    try std.testing.expectError(error.PageBudgetExhausted, ledger.forkBranch(forkReq(root, 2, 5)));
    try std.testing.expectEqual(before_reject, ledger.snapshotStats());
    const child = try ledger.forkBranch(forkReq(root, 2, 3));
    const sibling = try ledger.forkBranch(forkReq(root, 2, 1));
    try std.testing.expectEqual(@as(u32, 9), ledger.snapshotStats().used_physical_pages);
    const root_with_children = ledger.getBranchInfo(root).?;
    const sibling_with_pages = ledger.getBranchInfo(sibling).?;
    const receipt = try ledger.rollbackToAnchor(child, 128);
    try std.testing.expectEqual(@as(u32, 3), receipt.reclaimed_delta_pages);
    try std.testing.expectEqual(@as(u32, 2), receipt.preserved_shared_pages);
    try std.testing.expectEqual(@as(u32, 0), receipt.preserved_checkpoint_pages);
    try std.testing.expectEqual(@as(u32, 6), ledger.snapshotStats().used_physical_pages);
    try std.testing.expectEqualDeep(root_with_children, ledger.getBranchInfo(root).?);
    try std.testing.expectEqualDeep(sibling_with_pages, ledger.getBranchInfo(sibling).?);
    try std.testing.expectError(error.BranchHasChildren, ledger.rollbackToAnchor(root, 128));
    try std.testing.expectEqualDeep(ancestor_before, ledger.getBranchInfo(other_root).?);
    try std.testing.expectEqualDeep(child_before, ledger.getBranchInfo(other_child).?);
    try std.testing.expectEqualDeep(sibling_before, ledger.getBranchInfo(other_sibling).?);
    try std.testing.expectEqual(@as(usize, 4), failing.alloc_index);
}

test "root checkpoint geometry is validated atomically on creation and rollback" {
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 4, .max_physical_pages = 16 });
    defer ledger.deinit();
    const invalid = [_]tbl.RootReq{
        rootReq(128, 256, 4, 0, 2),
        rootReq(128, 256, 4, 5, 2),
        rootReq(0, 256, 4, 1, 2),
        rootReq(128, 128, 4, 2, 2),
        rootReq(128, 256, 4, 4, 2),
        rootReq(0, 0, 4, 0, 2),
        rootReq(0, 256, 0, 0, 2),
    };
    const empty = ledger.snapshotStats();
    for (invalid) |req| {
        try std.testing.expectError(error.InvalidCheckpointPages, ledger.createRoot(req));
        try std.testing.expectEqual(empty, ledger.snapshotStats());
    }
    const root = try ledger.createRoot(rootReq(128, 256, 4, 2, 2));
    ledger.slots[0].node.root_checkpoint_pages = 5;
    const before = ledger.snapshotStats();
    const branch_before = ledger.getBranchInfo(root).?;
    try std.testing.expectError(error.InvalidCheckpointPages, ledger.rollbackToAnchor(root, 128));
    try std.testing.expectEqual(before, ledger.snapshotStats());
    try std.testing.expectEqualDeep(branch_before, ledger.getBranchInfo(root).?);
    ledger.slots[0].node.root_checkpoint_pages = 2;
    const checkpoint_only = try ledger.createRoot(rootReq(128, 128, 2, 2, 3));
    try std.testing.expectEqual(@as(u32, 0), (try ledger.rollbackToAnchor(checkpoint_only, 128)).reclaimed_delta_pages);
    const zero = try ledger.createRoot(rootReq(0, 0, 0, 0, 4));
    try std.testing.expectEqual(@as(u32, 0), (try ledger.rollbackToAnchor(zero, 0)).kept_delta_pages);
}

test "root rollback overflow preflight leaves checkpoint and accounting unchanged" {
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 4, .max_physical_pages = 16 });
    defer ledger.deinit();
    const root = try ledger.createRoot(rootReq(128, 256, 4, 2, 2));
    const counters = tbl.Counters{
        .total_forks = 0,
        .total_rollbacks = 0,
        .total_reclaimed_pages = 0,
        .next_branch_id = 2,
        .next_generation = 2,
    };
    for (0..3) |field| {
        var c = counters;
        switch (field) {
            0 => c.total_rollbacks = std.math.maxInt(u64),
            1 => c.total_reclaimed_pages = std.math.maxInt(u64) - 1,
            2 => c.next_generation = std.math.maxInt(u64),
            else => unreachable,
        }
        ledger.setCountersForTest(c);
        const before = ledger.snapshotStats();
        const branch_before = ledger.getBranchInfo(root).?;
        try std.testing.expectError(error.CounterOverflow, ledger.rollbackToAnchor(root, 128));
        try std.testing.expectEqual(before, ledger.snapshotStats());
        try std.testing.expectEqualDeep(branch_before, ledger.getBranchInfo(root).?);
    }
    ledger.setCountersForTest(counters);
    const large = try ledger.createRoot(rootReq(1, std.math.maxInt(u32), 12, 1, 3));
    const receipt = try ledger.rollbackToAnchor(large, std.math.maxInt(u32) - 1);
    try std.testing.expectEqual(@as(u32, 12), receipt.kept_delta_pages);
    try std.testing.expectEqual(@as(u32, 1), receipt.preserved_checkpoint_pages);
}
