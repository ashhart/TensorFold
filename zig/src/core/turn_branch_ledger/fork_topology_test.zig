//! Unit, permutation, and fault-injection tests for tool-fork divergence and merge tracking.
const std = @import("std");
const tbl = @import("root.zig");

fn makeDigest(tag: u8) tbl.Digest {
    var out: tbl.Digest = undefined;
    for (&out, 0..) |*b, i| b.* = tag ^ @as(u8, @intCast((i * 23 + 7) & 0xff));
    return out;
}

fn makeModel(tag: u8) tbl.ModelLineage {
    return .{
        .model_digest = makeDigest(tag),
        .tokenizer_sha = makeDigest(tag +% 0x10),
        .kv_dtype_tag = 7 + @as(u32, tag),
        .rope_digest = makeDigest(tag +% 0x20),
    };
}

fn makeAnchor(offset: u32, shared: u32, tag: u8) tbl.CheckpointAnchor {
    return .{
        .token_offset = offset,
        .utf8_safe_boundary = true,
        .prefix_sha256 = makeDigest(tag),
        .shared_pages = shared,
    };
}

fn rootReq(offset: u32, total: u32, owned: u32, ckpt: u32, tag: u8, rev: tbl.Digest) tbl.RootReq {
    return .{
        .kind = .keep_reasoning,
        .anchor = makeAnchor(offset, 0, tag),
        .total_tokens = total,
        .delta_pages = owned,
        .root_checkpoint_pages = ckpt,
        .weight_revision_sha = rev,
    };
}

fn forkReq(
    parent: u64,
    kind: tbl.BranchKind,
    offset: u32,
    shared: u32,
    total: u32,
    delta: u32,
    tag: u8,
    rev: tbl.Digest,
) tbl.ForkReq {
    return .{
        .parent_branch_id = parent,
        .kind = kind,
        .anchor = makeAnchor(offset, shared, tag),
        .total_tokens = total,
        .delta_pages = delta,
        .weight_revision_sha = rev,
    };
}

test "analyzeDivergence covers all relationships, reasoning isolation, and deep fork trees" {
    const rev_a = makeModel(0x11).weightRevisionSha();
    const rev_b = makeModel(0x22).weightRevisionSha();
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 64, .max_physical_pages = 256 });
    defer ledger.deinit();

    const root1 = try ledger.createRoot(rootReq(256, 256, 4, 4, 0x01, rev_a));
    const keep_b = try ledger.forkBranch(forkReq(root1, .keep_reasoning, 256, 4, 512, 6, 0x02, rev_a));
    const strip_b = try ledger.forkBranch(forkReq(root1, .stripped_reasoning, 256, 4, 384, 3, 0x03, rev_a));
    const tool_a = try ledger.forkBranch(forkReq(strip_b, .tool_fork, 384, 7, 512, 4, 0x04, rev_a));
    const tool_b = try ledger.forkBranch(forkReq(strip_b, .tool_fork, 384, 7, 480, 2, 0x05, rev_a));
    const tool_a2 = try ledger.forkBranch(forkReq(tool_a, .tool_fork, 512, 11, 640, 5, 0x06, rev_a));
    const keep_tool = try ledger.forkBranch(forkReq(keep_b, .tool_fork, 512, 10, 700, 3, 0x07, rev_a));
    const root2 = try ledger.createRoot(rootReq(128, 128, 2, 2, 0x08, rev_b));

    const self_div = try tbl.analyzeDivergence(&ledger, tool_a, tool_a);
    try std.testing.expectEqual(tbl.DivergenceKind.identical, self_div.relationship);
    try std.testing.expectEqual(@as(?u64, tool_a), self_div.lca_branch_id);
    try std.testing.expectEqual(@as(u32, 512), self_div.shared_prefix_tokens);
    try std.testing.expectEqual(@as(u32, 11), self_div.shared_prefix_pages);
    try std.testing.expect(!self_div.crosses_reasoning_boundary);

    const anc_div = try tbl.analyzeDivergence(&ledger, strip_b, tool_a2);
    try std.testing.expectEqual(tbl.DivergenceKind.a_ancestor_of_b, anc_div.relationship);
    try std.testing.expectEqual(@as(?u64, strip_b), anc_div.lca_branch_id);
    try std.testing.expectEqual(@as(u32, 0), anc_div.a_depth_from_lca);
    try std.testing.expectEqual(@as(u32, 2), anc_div.b_depth_from_lca);
    try std.testing.expectEqual(@as(u32, 384), anc_div.shared_prefix_tokens);
    try std.testing.expectEqual(@as(u32, 7), anc_div.shared_prefix_pages);
    try std.testing.expectEqual(@as(u32, 9), anc_div.b_private_delta_pages);

    const rev_anc = try tbl.analyzeDivergence(&ledger, tool_a2, strip_b);
    try std.testing.expectEqual(tbl.DivergenceKind.b_ancestor_of_a, rev_anc.relationship);
    try std.testing.expectEqual(@as(u32, 9), rev_anc.a_private_delta_pages);

    const sib_div = try tbl.analyzeDivergence(&ledger, tool_a, tool_b);
    try std.testing.expectEqual(tbl.DivergenceKind.siblings, sib_div.relationship);
    try std.testing.expectEqual(@as(?u64, strip_b), sib_div.lca_branch_id);
    try std.testing.expectEqual(@as(u32, 4), sib_div.a_private_delta_pages);
    try std.testing.expectEqual(@as(u32, 2), sib_div.b_private_delta_pages);
    try std.testing.expect(!sib_div.crosses_reasoning_boundary);
    try std.testing.expectEqual(@as(?tbl.ReasoningBranchMode, .stripped_think), sib_div.a_reasoning_mode);

    const cross_div = try tbl.analyzeDivergence(&ledger, tool_a2, keep_tool);
    try std.testing.expectEqual(tbl.DivergenceKind.diverged_descendants, cross_div.relationship);
    try std.testing.expectEqual(@as(?u64, root1), cross_div.lca_branch_id);
    try std.testing.expectEqual(@as(u32, 3), cross_div.a_depth_from_lca);
    try std.testing.expectEqual(@as(u32, 2), cross_div.b_depth_from_lca);
    try std.testing.expectEqual(@as(u32, 12), cross_div.a_private_delta_pages);
    try std.testing.expectEqual(@as(u32, 9), cross_div.b_private_delta_pages);
    try std.testing.expectEqual(@as(u32, 256), cross_div.shared_prefix_tokens);
    try std.testing.expectEqual(@as(u32, 4), cross_div.shared_prefix_pages);
    try std.testing.expect(cross_div.crosses_reasoning_boundary);
    try std.testing.expect(cross_div.same_weight_revision);

    const disj = try tbl.analyzeDivergence(&ledger, tool_a, root2);
    try std.testing.expectEqual(tbl.DivergenceKind.disjoint_roots, disj.relationship);
    try std.testing.expect(disj.lca_branch_id == null);
    try std.testing.expectEqual(@as(u32, 0), disj.shared_prefix_tokens);
    try std.testing.expectEqual(@as(u32, 11), disj.a_private_delta_pages);
    try std.testing.expectEqual(@as(u32, 2), disj.b_private_delta_pages);
    try std.testing.expect(!disj.same_weight_revision);

    var deep_cur = tool_b;
    var tok: u32 = 480;
    var pages: u32 = 9;
    for (0..32) |step| {
        deep_cur = try ledger.forkBranch(
            forkReq(deep_cur, .tool_fork, tok, pages, tok + 16, 1, @intCast(0x40 + step), rev_a),
        );
        tok += 16;
        pages += 1;
    }
    const deep_div = try tbl.analyzeDivergence(&ledger, tool_a2, deep_cur);
    try std.testing.expectEqual(@as(?u64, strip_b), deep_div.lca_branch_id);
    try std.testing.expectEqual(@as(u32, 33), deep_div.b_depth_from_lca);
    try std.testing.expectEqual(@as(?tbl.ReasoningBranchMode, .stripped_think), deep_div.b_reasoning_mode);
}

test "multi-fork merge plan and merge seal are permutation-invariant across all 6 source orders" {
    const model = makeModel(0x33);
    const rev = model.weightRevisionSha();
    const perms = [_][3]usize{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 },
        .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    };

    var baseline_seal: ?tbl.Digest = null;
    for (perms) |perm| {
        var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 16, .max_physical_pages = 64 });
        defer ledger.deinit();
        var tracker = try tbl.TopologyTracker.init(std.testing.allocator, .{ .max_branches = 16, .max_merges = 8 });
        defer tracker.deinit();

        const root = try ledger.createRoot(rootReq(256, 256, 4, 4, 0x10, rev));
        const strip = try ledger.forkBranch(forkReq(root, .stripped_reasoning, 256, 4, 384, 3, 0x11, rev));
        const t1 = try ledger.forkBranch(forkReq(strip, .tool_fork, 384, 7, 512, 4, 0x12, rev));
        const t1a = try ledger.forkBranch(forkReq(t1, .tool_fork, 512, 11, 640, 2, 0x13, rev));
        const t1b = try ledger.forkBranch(forkReq(t1, .tool_fork, 512, 11, 600, 3, 0x14, rev));
        const t2 = try ledger.forkBranch(forkReq(strip, .tool_fork, 384, 7, 480, 5, 0x15, rev));

        const root_seal = tbl.computeBranchPrefixSeal(model, .keep_reasoning, null, 256, 0, true, makeDigest(0x10), makeDigest(0x80));
        try tracker.bindBranchSeal(&ledger, root, root_seal);
        const strip_seal = tbl.computeBranchPrefixSeal(model, .stripped_reasoning, root_seal.seal, 256, 4, true, makeDigest(0x11), makeDigest(0x81));
        try tracker.bindBranchSeal(&ledger, strip, strip_seal);

        const all = [_]u64{ t1a, t1b, t2 };
        const ordered = [_]u64{ all[perm[0]], all[perm[1]], all[perm[2]] };

        const plan = try tracker.planMultiForkMerge(&ledger, &ordered);
        try std.testing.expectEqual(strip, plan.common_ancestor_id);
        try std.testing.expectEqual(@as(?tbl.ReasoningBranchMode, .stripped_think), plan.resolved_reasoning_mode);
        try std.testing.expectEqual(@as(u32, 384), plan.shared_prefix_tokens);
        try std.testing.expectEqual(@as(u32, 7), plan.shared_prefix_pages);
        try std.testing.expectEqual(@as(u32, 14), plan.unique_private_delta_pages);
        try std.testing.expectEqual(@as(u32, 10), plan.reclaimable_leaf_pages);

        const point = try tracker.commitToolMerge(&ledger, .{
            .source_branch_ids = &ordered,
            .merged_kind = .edit_resume,
            .merged_total_tokens = 900,
            .merged_delta_pages = 4,
            .merged_prefix_sha256 = makeDigest(0x70),
            .merged_kv_payload_sha256 = makeDigest(0x71),
            .model = model,
        });

        try std.testing.expectEqual(strip, point.common_ancestor_id);
        try std.testing.expectEqual(@as(u32, 7), point.preserved_shared_pages);
        try std.testing.expectEqual(@as(u32, 14), point.unique_private_delta_pages);
        try std.testing.expectEqual(@as(u32, 25), ledger.snapshotStats().used_physical_pages);

        const bound = tracker.getBranchSeal(point.merged_branch_id).?;
        try std.testing.expectEqual(strip_seal.seal, bound.parent_seal.?);
        try tbl.verifyBranchPrefixSeal(bound, model, .edit_resume, strip_seal.seal, 384, 7, makeDigest(0x70), makeDigest(0x71));

        if (baseline_seal) |exp| {
            try std.testing.expectEqual(exp, point.merge_seal);
        } else {
            baseline_seal = point.merge_seal;
        }
    }
}

test "topology tracker rejects conflicts, broken seals, and overflow atomically with zero mutation" {
    try std.testing.expectError(
        error.ZeroMaxBranches,
        tbl.TopologyTracker.init(std.testing.allocator, .{ .max_branches = 0, .max_merges = 2 }),
    );
    try std.testing.expectError(
        error.ZeroMaxMerges,
        tbl.TopologyTracker.init(std.testing.allocator, .{ .max_branches = 4, .max_merges = 0 }),
    );

    const model = makeModel(0x41);
    const rev = model.weightRevisionSha();
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 10, .max_physical_pages = 24 });
    defer ledger.deinit();
    var tracker = try tbl.TopologyTracker.init(std.testing.allocator, .{ .max_branches = 10, .max_merges = 1 });
    defer tracker.deinit();

    const root = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x20, rev));
    const keep_b = try ledger.forkBranch(forkReq(root, .keep_reasoning, 128, 4, 256, 4, 0x21, rev));
    const strip_b = try ledger.forkBranch(forkReq(root, .stripped_reasoning, 128, 4, 256, 3, 0x22, rev));
    const tool1 = try ledger.forkBranch(forkReq(strip_b, .tool_fork, 256, 7, 320, 2, 0x23, rev));
    const tool2 = try ledger.forkBranch(forkReq(strip_b, .tool_fork, 256, 7, 320, 2, 0x24, rev));
    const other_root = try ledger.createRoot(rootReq(128, 128, 2, 2, 0x25, rev));

    const bad_root_seal = tbl.computeBranchPrefixSeal(model, .keep_reasoning, makeDigest(0xAA), 128, 0, true, makeDigest(0x20), makeDigest(0x90));
    try std.testing.expectError(error.SealParentMismatch, tracker.bindBranchSeal(&ledger, root, bad_root_seal));

    const root_seal = tbl.computeBranchPrefixSeal(model, .keep_reasoning, null, 128, 0, true, makeDigest(0x20), makeDigest(0x90));
    try tracker.bindBranchSeal(&ledger, root, root_seal);
    try std.testing.expectError(error.SealAlreadyBound, tracker.bindBranchSeal(&ledger, root, root_seal));

    const wrong_parent = tbl.computeBranchPrefixSeal(model, .stripped_reasoning, makeDigest(0xBB), 128, 4, true, makeDigest(0x22), makeDigest(0x91));
    try std.testing.expectError(error.SealParentMismatch, tracker.bindBranchSeal(&ledger, strip_b, wrong_parent));

    try std.testing.expectError(error.InsufficientSources, tracker.planMultiForkMerge(&ledger, &.{tool1}));
    try std.testing.expectError(error.DuplicateSourceBranch, tracker.planMultiForkMerge(&ledger, &.{ tool1, tool1 }));
    try std.testing.expectError(error.DisjointLineages, tracker.planMultiForkMerge(&ledger, &.{ tool1, other_root }));
    try std.testing.expectError(error.ReasoningModeConflict, tracker.planMultiForkMerge(&ledger, &.{ keep_b, tool1 }));

    const l_before = ledger.snapshotStats();
    const t_before = tracker.snapshotStats();
    try std.testing.expectError(error.ReasoningModeConflict, tracker.commitToolMerge(&ledger, .{
        .source_branch_ids = &.{ tool1, tool2 },
        .merged_kind = .keep_reasoning,
        .merged_total_tokens = 400,
        .merged_delta_pages = 2,
        .merged_prefix_sha256 = makeDigest(0x30),
        .merged_kv_payload_sha256 = makeDigest(0x31),
    }));
    try std.testing.expectError(error.PageBudgetExhausted, tracker.commitToolMerge(&ledger, .{
        .source_branch_ids = &.{ tool1, tool2 },
        .merged_kind = .edit_resume,
        .merged_total_tokens = 400,
        .merged_delta_pages = 20,
        .merged_prefix_sha256 = makeDigest(0x30),
        .merged_kv_payload_sha256 = makeDigest(0x31),
        .model = model,
    }));
    try std.testing.expectError(error.SealModelMismatch, tracker.commitToolMerge(&ledger, .{
        .source_branch_ids = &.{ tool1, tool2 },
        .merged_kind = .edit_resume,
        .merged_total_tokens = 400,
        .merged_delta_pages = 2,
        .merged_prefix_sha256 = makeDigest(0x30),
        .merged_kv_payload_sha256 = makeDigest(0x31),
        .model = makeModel(0x99),
    }));

    tracker.setNextMergeIdForTest(std.math.maxInt(u64));
    try std.testing.expectError(error.CounterOverflow, tracker.commitToolMerge(&ledger, .{
        .source_branch_ids = &.{ tool1, tool2 },
        .merged_kind = .edit_resume,
        .merged_total_tokens = 400,
        .merged_delta_pages = 2,
        .merged_prefix_sha256 = makeDigest(0x30),
        .merged_kv_payload_sha256 = makeDigest(0x31),
    }));
    tracker.setNextMergeIdForTest(1);

    try std.testing.expectEqual(l_before, ledger.snapshotStats());
    try std.testing.expectEqual(t_before, tracker.snapshotStats());

    const mp = try tracker.commitToolMerge(&ledger, .{
        .source_branch_ids = &.{ tool1, tool2 },
        .merged_kind = .edit_resume,
        .merged_total_tokens = 400,
        .merged_delta_pages = 2,
        .merged_prefix_sha256 = makeDigest(0x30),
        .merged_kv_payload_sha256 = makeDigest(0x31),
        .model = model,
    });
    try std.testing.expectEqual(mp.merge_id, tracker.getMergePoint(mp.merge_id).?.merge_id);
    try std.testing.expectEqual(mp.merge_id, tracker.getMergeForBranch(mp.merged_branch_id).?.merge_id);
    try std.testing.expectError(error.MergeCapacityExhausted, tracker.commitToolMerge(&ledger, .{
        .source_branch_ids = &.{ tool1, tool2 },
        .merged_kind = .edit_resume,
        .merged_total_tokens = 400,
        .merged_delta_pages = 1,
        .merged_prefix_sha256 = makeDigest(0x32),
        .merged_kv_payload_sha256 = makeDigest(0x33),
    }));

    var out: [4]u64 = undefined;
    _ = try ledger.reclaimUnpinned(4, &out);
    const pruned = tracker.pruneReclaimedSeals(&ledger);
    try std.testing.expect(pruned <= 2);
}

fn exerciseTopology(allocator: std.mem.Allocator) !void {
    const model = makeModel(0x66);
    const rev = model.weightRevisionSha();
    var ledger = try tbl.BranchLedger.init(allocator, .{ .max_branches = 8, .max_physical_pages = 32 });
    defer ledger.deinit();
    var tracker = try tbl.TopologyTracker.init(allocator, .{ .max_branches = 8, .max_merges = 4 });
    defer tracker.deinit();

    const root = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x01, rev));
    const strip = try ledger.forkBranch(forkReq(root, .stripped_reasoning, 128, 4, 256, 2, 0x02, rev));
    const t1 = try ledger.forkBranch(forkReq(strip, .tool_fork, 256, 6, 384, 2, 0x03, rev));
    const t2 = try ledger.forkBranch(forkReq(strip, .tool_fork, 256, 6, 384, 2, 0x04, rev));
    _ = try tracker.commitToolMerge(&ledger, .{
        .source_branch_ids = &.{ t2, t1 },
        .merged_kind = .edit_resume,
        .merged_total_tokens = 512,
        .merged_delta_pages = 2,
        .merged_prefix_sha256 = makeDigest(0x05),
        .merged_kv_payload_sha256 = makeDigest(0x06),
        .model = model,
    });
}

test "topology tracker performs zero hot-path allocations and has zero OOM leaks" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 7 });
    var ledger = try tbl.BranchLedger.init(failing.allocator(), .{ .max_branches = 8, .max_physical_pages = 32 });
    defer ledger.deinit();
    var tracker = try tbl.TopologyTracker.init(failing.allocator(), .{ .max_branches = 8, .max_merges = 4 });
    defer tracker.deinit();

    const model = makeModel(0x77);
    const rev = model.weightRevisionSha();
    const root = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x01, rev));
    const strip = try ledger.forkBranch(forkReq(root, .stripped_reasoning, 128, 4, 256, 2, 0x02, rev));
    const t1 = try ledger.forkBranch(forkReq(strip, .tool_fork, 256, 6, 384, 2, 0x03, rev));
    const t2 = try ledger.forkBranch(forkReq(strip, .tool_fork, 256, 6, 384, 2, 0x04, rev));
    _ = try tbl.analyzeDivergence(&ledger, t1, t2);
    _ = try tracker.commitToolMerge(&ledger, .{
        .source_branch_ids = &.{ t1, t2 },
        .merged_kind = .edit_resume,
        .merged_total_tokens = 512,
        .merged_delta_pages = 2,
        .merged_prefix_sha256 = makeDigest(0x05),
        .merged_kv_payload_sha256 = makeDigest(0x06),
        .model = model,
    });
    try std.testing.expectEqual(@as(usize, 7), failing.alloc_index);

    try std.testing.checkAllAllocationFailures(std.testing.allocator, exerciseTopology, .{});
}
