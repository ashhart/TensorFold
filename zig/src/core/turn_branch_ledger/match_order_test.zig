const std = @import("std");
const tbl = @import("root.zig");
const rev: [32]u8 = @splat(1);
const kinds = [_]tbl.BranchKind{ .keep_reasoning, .stripped_reasoning, .tool_fork, .edit_resume };
const perms = permutations();

fn permutations() [24][4]usize {
    @setEvalBranchQuota(10000);
    var result: [24][4]usize = undefined;
    var n: usize = 0;
    for (0..4) |a| {
        for (0..4) |b| {
            if (b == a) continue;
            for (0..4) |c| {
                if (c == a or c == b) continue;
                for (0..4) |d| {
                    if (d == a or d == b or d == c) continue;
                    result[n] = .{ a, b, c, d };
                    n += 1;
                }
            }
        }
    }
    return result;
}

fn anchor(offset: u32, pages: u32, tag: u8) tbl.CheckpointAnchor {
    return .{ .token_offset = offset, .shared_pages = pages, .prefix_sha256 = @splat(tag), .utf8_safe_boundary = true };
}

fn fork(ledger: *tbl.BranchLedger, parent: u64, tag: u8) !u64 {
    return ledger.forkBranch(.{
        .parent_branch_id = parent,
        .kind = .tool_fork,
        .anchor = anchor(256, 4, tag),
        .total_tokens = 512,
        .delta_pages = 2,
        .weight_revision_sha = rev,
    });
}

fn repairParents(ledger: *tbl.BranchLedger) void {
    for (ledger.slots) |*slot| {
        if (!slot.active) continue;
        slot.parent_slot = null;
        for (ledger.slots, 0..) |parent, i| {
            if (parent.active and parent.node.branch_id == slot.node.parent_branch_id) {
                slot.parent_slot = @intCast(i);
                break;
            }
        }
    }
}

test "all creation and storage permutations resolve tied kinds lengths and shared pages" {
    for (0..3) |field| {
        for (perms) |creation| {
            var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 4 });
            var ledger = try tbl.BranchLedger.init(failing.allocator(), .{ .max_branches = 8, .max_physical_pages = 32 });
            defer ledger.deinit();
            const root_id = try ledger.createRoot(.{
                .anchor = anchor(0, 0, 3),
                .total_tokens = 512,
                .delta_pages = 4,
                .weight_revision_sha = rev,
            });
            var ids: [4]u64 = undefined;
            for (creation) |i| {
                ids[i] = try ledger.forkBranch(.{
                    .parent_branch_id = root_id,
                    .kind = if (field == 0) kinds[i] else .tool_fork,
                    .anchor = anchor(256, if (field == 2) @intCast(i + 1) else 4, 2),
                    .total_tokens = if (field == 1) @intCast(512 + i) else 512,
                    .delta_pages = 2,
                    .weight_revision_sha = rev,
                });
            }
            _ = try ledger.touch(ids[0]);
            _ = try ledger.pin(ids[2]);
            const saved = ledger.slots[0..8].*;
            for (perms) |storage| {
                @memcpy(ledger.slots, &saved);
                for (storage, 0..) |from, to| ledger.slots[to + 1] = saved[from + 1];
                repairParents(&ledger);
                const best = ledger.matchBestBranch(rev, @splat(2), 256).?;
                try std.testing.expectEqual(ids[0], best.branch_id);
                try std.testing.expectEqual(if (field == 0) kinds[0] else .tool_fork, best.kind);
                try std.testing.expectEqual(@as(u32, 512), best.total_tokens);
                try std.testing.expectEqual(@as(u32, if (field == 2) 1 else 4), best.anchor.shared_pages);
            }
            try std.testing.expectEqual(@as(usize, 4), failing.alloc_index);
        }
    }
}

test "ancestry semantic order survives independent parent child creation and all storage orders" {
    for (0..5) |field| {
        for (0..2) |root_order| {
            for (0..2) |leaf_order| {
                var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 8, .max_physical_pages = 32 });
                defer ledger.deinit();
                var roots: [2]u64 = undefined;
                var parents: [2]u64 = undefined;
                for (0..2) |step| {
                    const i = (step + root_order) % 2;
                    roots[i] = try ledger.createRoot(.{
                        .kind = if (field == 0) kinds[i] else .keep_reasoning,
                        .anchor = anchor(128, 0, if (field == 3) @intCast(10 + i) else 10),
                        .total_tokens = if (field == 1) @intCast(512 + i) else 512,
                        .delta_pages = if (field == 2) @intCast(4 + i) else 4,
                        .root_checkpoint_pages = if (field == 4) @intCast(1 + i) else 2,
                        .weight_revision_sha = rev,
                    });
                    parents[i] = try fork(&ledger, roots[i], 4);
                }
                var leaves: [2]u64 = undefined;
                for (0..2) |step| {
                    const i = (step + leaf_order) % 2;
                    leaves[i] = try fork(&ledger, parents[i], 2);
                }
                const saved = ledger.slots[0..8].*;
                for (0..2) |leaf_storage| {
                    for (perms) |storage| {
                        @memcpy(ledger.slots, &saved);
                        for (storage, 0..) |from, to| ledger.slots[to] = saved[from];
                        if (leaf_storage == 1) std.mem.swap(@TypeOf(saved[0]), &ledger.slots[4], &ledger.slots[5]);
                        repairParents(&ledger);
                        const best = ledger.matchBestBranch(rev, @splat(2), 256).?;
                        try std.testing.expectEqual(leaves[0], best.branch_id);
                        try std.testing.expectEqual(parents[0], best.parent_branch_id);
                    }
                }
            }
        }
    }
}

test "semantic comparator covers every field with identity and runtime fields excluded" {
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 2, .max_physical_pages = 8 });
    defer ledger.deinit();
    const id = try ledger.createRoot(.{
        .anchor = anchor(128, 0, 2),
        .total_tokens = 256,
        .delta_pages = 4,
        .root_checkpoint_pages = 2,
        .weight_revision_sha = rev,
    });
    const base = ledger.getBranch(id).?;
    for (0..9) |field| {
        var other = base;
        var tokens: u32 = 256;
        switch (field) {
            0 => other.anchor.token_offset -= 1,
            1 => other.delta_pages += 1,
            2 => other.kind = .stripped_reasoning,
            3 => tokens += 1,
            4 => other.anchor.shared_pages += 1,
            5 => other.anchor.prefix_sha256[31] += 1,
            6 => other.weight_revision_sha[31] += 1,
            7 => other.root_checkpoint_pages += 1,
            8 => other.anchor.utf8_safe_boundary = false,
            else => unreachable,
        }
        try std.testing.expectEqual(.lt, tbl.lineage.compareMatchSemantics(base, 256, other, tokens));
        try std.testing.expectEqual(.gt, tbl.lineage.compareMatchSemantics(other, tokens, base, 256));
    }
    var duplicate = base;
    duplicate.branch_id += 1;
    duplicate.parent_branch_id += 1;
    duplicate.generation += 1;
    duplicate.pinned_refs += 1;
    try std.testing.expectEqual(.eq, tbl.lineage.compareMatchSemantics(base, 256, duplicate, 256));
}

test "shorter equal semantic lineage precedes an earlier created descendant" {
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 4, .max_physical_pages = 16 });
    defer ledger.deinit();
    var req = tbl.RootReq{
        .anchor = anchor(0, 0, 3),
        .total_tokens = 512,
        .delta_pages = 2,
        .weight_revision_sha = rev,
    };
    const ancestor = try ledger.createRoot(req);
    const child = try ledger.forkBranch(.{
        .parent_branch_id = ancestor,
        .kind = .keep_reasoning,
        .anchor = anchor(0, 0, 2),
        .total_tokens = 512,
        .delta_pages = 2,
        .weight_revision_sha = rev,
    });
    req.anchor = anchor(0, 0, 2);
    const root = try ledger.createRoot(req);
    try std.testing.expect(child < root);
    try std.testing.expectEqual(root, ledger.matchBestBranch(rev, @splat(2), 0).?.branch_id);
    _ = try ledger.createRoot(req);
    try std.testing.expectEqual(root, ledger.matchBestBranch(rev, @splat(2), 0).?.branch_id);
    std.mem.reverse(@TypeOf(ledger.slots[0]), ledger.slots);
    repairParents(&ledger);
    try std.testing.expectEqual(root, ledger.matchBestBranch(rev, @splat(2), 0).?.branch_id);
}
