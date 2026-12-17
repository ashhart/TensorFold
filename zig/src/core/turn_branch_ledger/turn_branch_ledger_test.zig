//! Deterministic unit and fault-injection tests for the zero-copy multi-turn KV branch ledger.
const std = @import("std");
const tbl = @import("root.zig");

fn makeDigest(tag: u8) [32]u8 {
    var out: [32]u8 = undefined;
    for (&out, 0..) |*byte, i| byte.* = tag ^ @as(u8, @intCast((i * 17 + 31) & 0xff));
    return out;
}

fn makeAnchor(token_offset: u32, tag: u8, shared_pages: u32, utf8_safe: bool) tbl.CheckpointAnchor {
    return .{
        .token_offset = token_offset,
        .utf8_safe_boundary = utf8_safe,
        .prefix_sha256 = makeDigest(tag),
        .shared_pages = shared_pages,
    };
}

fn rootReq(
    offset: u32,
    tag: u8,
    shared: u32,
    utf8_safe: bool,
    total_tokens: u32,
    delta_pages: u32,
    rev: [32]u8,
) tbl.RootReq {
    return .{
        .kind = .keep_reasoning,
        .anchor = makeAnchor(offset, tag, shared, utf8_safe),
        .total_tokens = total_tokens,
        .delta_pages = delta_pages,
        .root_checkpoint_pages = if (total_tokens == 0) 0 else @intCast(
            (@as(u64, delta_pages) * offset + total_tokens - 1) / total_tokens,
        ),
        .weight_revision_sha = rev,
    };
}

fn forkReq(
    parent_id: u64,
    kind: tbl.BranchKind,
    offset: u32,
    tag: u8,
    shared: u32,
    utf8_safe: bool,
    total_tokens: u32,
    delta_pages: u32,
    rev: [32]u8,
) tbl.ForkReq {
    return .{
        .parent_branch_id = parent_id,
        .kind = kind,
        .anchor = makeAnchor(offset, tag, shared, utf8_safe),
        .total_tokens = total_tokens,
        .delta_pages = delta_pages,
        .weight_revision_sha = rev,
    };
}

test "dual-branch keep_reasoning and stripped_reasoning zero-copy sharing and tool forks" {
    const rev = makeDigest(0xA1);
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 16, .max_physical_pages = 64 });
    defer ledger.deinit();

    const root_id = try ledger.createRoot(rootReq(512, 0x10, 0, true, 512, 8, rev));
    const keep_id = try ledger.forkBranch(forkReq(root_id, .keep_reasoning, 512, 0x10, 8, true, 1536, 12, rev));
    const strip_id = try ledger.forkBranch(forkReq(root_id, .stripped_reasoning, 512, 0x10, 8, true, 768, 3, rev));
    const tool_a = try ledger.forkBranch(forkReq(strip_id, .tool_fork, 768, 0x20, 11, true, 1024, 4, rev));
    const tool_b = try ledger.forkBranch(forkReq(strip_id, .tool_fork, 768, 0x20, 11, true, 960, 2, rev));

    const stats = ledger.snapshotStats();
    try std.testing.expectEqual(@as(u32, 5), stats.active_branches);
    try std.testing.expectEqual(@as(u32, 29), stats.used_physical_pages);
    try std.testing.expectEqual(@as(u64, 4), stats.total_forks);
    try std.testing.expectEqual(@as(u32, 2), ledger.getBranchInfo(root_id).?.child_count);
    try std.testing.expectEqual(@as(u32, 2), ledger.getBranchInfo(strip_id).?.child_count);
    try std.testing.expectEqual(@as(u32, 0), ledger.getBranchInfo(keep_id).?.child_count);
    try std.testing.expectEqual(@as(u32, 0), ledger.getBranchInfo(tool_a).?.child_count);

    const m_root = ledger.matchBestBranch(rev, makeDigest(0x10), 2000).?;
    try std.testing.expectEqual(strip_id, m_root.branch_id);
    try std.testing.expectEqual(tbl.BranchKind.stripped_reasoning, m_root.kind);

    const m_tool = ledger.matchBestBranch(rev, makeDigest(0x20), 2000).?;
    try std.testing.expectEqual(tool_b, m_tool.branch_id);
    try std.testing.expectEqual(@as(u32, 2), m_tool.delta_pages);

    try std.testing.expect(ledger.matchBestBranch(rev, makeDigest(0x20), 767) == null);
    try std.testing.expect(ledger.matchBestBranch(makeDigest(0xFF), makeDigest(0x20), 2000) == null);
}

test "rollbackToAnchor preserves shared prefix and sibling branches while failing closed when unsafe" {
    const rev = makeDigest(0xB2);
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 8, .max_physical_pages = 40 });
    defer ledger.deinit();

    const root_id = try ledger.createRoot(rootReq(512, 0x31, 0, true, 512, 8, rev));
    const keep_id = try ledger.forkBranch(forkReq(root_id, .keep_reasoning, 512, 0x31, 8, true, 1536, 16, rev));
    const sibling_id = try ledger.forkBranch(forkReq(root_id, .stripped_reasoning, 512, 0x31, 8, true, 768, 4, rev));

    try std.testing.expectEqual(@as(u32, 1), try ledger.pin(keep_id));
    try std.testing.expectError(error.BranchPinned, ledger.rollbackToAnchor(keep_id, 512));
    try std.testing.expectEqual(@as(u32, 0), try ledger.unpin(keep_id));

    try std.testing.expectError(error.BranchHasChildren, ledger.rollbackToAnchor(root_id, 512));
    try std.testing.expectError(error.AnchorOutOfBounds, ledger.rollbackToAnchor(keep_id, 511));
    try std.testing.expectError(error.AnchorOutOfBounds, ledger.rollbackToAnchor(keep_id, 1537));

    const mid = try ledger.rollbackToAnchor(keep_id, 1024);
    try std.testing.expectEqual(@as(u32, 1536), mid.previous_total_tokens);
    try std.testing.expectEqual(@as(u32, 1024), mid.new_total_tokens);
    try std.testing.expectEqual(@as(u32, 8), mid.preserved_shared_pages);
    try std.testing.expectEqual(@as(u32, 8), mid.kept_delta_pages);
    try std.testing.expectEqual(@as(u32, 8), mid.reclaimed_delta_pages);
    try std.testing.expectEqual(@as(u32, 20), ledger.snapshotStats().used_physical_pages);

    const sib_after = ledger.getBranchInfo(sibling_id).?;
    try std.testing.expectEqual(@as(u32, 8), sib_after.node.anchor.shared_pages);
    try std.testing.expectEqual(@as(u32, 4), sib_after.node.delta_pages);
    try std.testing.expectEqual(@as(u32, 768), sib_after.total_tokens);

    const full = try ledger.rollbackToAnchor(keep_id, 512);
    try std.testing.expectEqual(@as(u32, 0), full.kept_delta_pages);
    try std.testing.expectEqual(@as(u32, 8), full.reclaimed_delta_pages);
    try std.testing.expectEqual(@as(u32, 8), full.preserved_shared_pages);
    try std.testing.expectEqual(@as(u32, 12), ledger.snapshotStats().used_physical_pages);
    try std.testing.expectEqual(@as(u64, 2), ledger.snapshotStats().total_rollbacks);
    try std.testing.expectEqual(@as(u64, 16), ledger.snapshotStats().total_reclaimed_pages);

    try std.testing.expectError(
        error.AnchorOutOfBounds,
        ledger.forkBranch(forkReq(keep_id, .edit_resume, 600, 0x32, 8, true, 800, 3, rev)),
    );
    const edit_id = try ledger.forkBranch(forkReq(keep_id, .edit_resume, 512, 0x31, 8, true, 800, 3, rev));
    try std.testing.expectEqual(@as(u32, 1), ledger.getBranchInfo(keep_id).?.child_count);
    try std.testing.expectError(error.BranchHasChildren, ledger.rollbackToAnchor(keep_id, 512));
    try std.testing.expect(ledger.getBranch(edit_id) != null);
}

test "reclaimUnpinned enforces leaf-first LRU order and protects pinned and parent branches" {
    const rev = makeDigest(0xC3);
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 8, .max_physical_pages = 32 });
    defer ledger.deinit();

    const root_id = try ledger.createRoot(rootReq(256, 0x41, 0, true, 256, 6, rev));
    const mid_id = try ledger.forkBranch(forkReq(root_id, .keep_reasoning, 256, 0x41, 6, true, 512, 5, rev));
    const deep_leaf = try ledger.forkBranch(forkReq(mid_id, .tool_fork, 512, 0x42, 11, true, 768, 4, rev));
    const side_leaf = try ledger.forkBranch(forkReq(root_id, .stripped_reasoning, 256, 0x41, 6, true, 384, 3, rev));

    _ = try ledger.pin(deep_leaf);
    var out: [8]u64 = undefined;
    const r1 = try ledger.reclaimUnpinned(10, &out);
    try std.testing.expectEqual(@as(usize, 1), r1.reclaimed_count);
    try std.testing.expectEqual(@as(u32, 3), r1.reclaimed_pages);
    try std.testing.expect(!r1.satisfied);
    try std.testing.expectEqual(side_leaf, out[0]);
    try std.testing.expect(ledger.getBranch(root_id) != null);
    try std.testing.expect(ledger.getBranch(mid_id) != null);
    try std.testing.expect(ledger.getBranch(deep_leaf) != null);

    _ = try ledger.unpin(deep_leaf);
    const r2 = try ledger.reclaimUnpinned(9, &out);
    try std.testing.expectEqual(@as(usize, 2), r2.reclaimed_count);
    try std.testing.expectEqual(@as(u32, 9), r2.reclaimed_pages);
    try std.testing.expect(r2.satisfied);
    try std.testing.expectEqual(deep_leaf, out[0]);
    try std.testing.expectEqual(mid_id, out[1]);
    try std.testing.expectEqual(@as(u32, 0), ledger.getBranchInfo(root_id).?.child_count);
    try std.testing.expectEqual(@as(u32, 6), ledger.snapshotStats().used_physical_pages);

    const leaf_old = try ledger.forkBranch(forkReq(root_id, .tool_fork, 256, 0x41, 6, true, 400, 4, rev));
    const leaf_new = try ledger.forkBranch(forkReq(root_id, .tool_fork, 256, 0x41, 6, true, 400, 4, rev));
    _ = try ledger.touch(leaf_old);

    const r3 = try ledger.reclaimUnpinned(4, &out);
    try std.testing.expectEqual(@as(usize, 1), r3.reclaimed_count);
    try std.testing.expectEqual(leaf_new, out[0]);
    try std.testing.expect(ledger.getBranch(leaf_old) != null);

    const r0 = try ledger.reclaimUnpinned(0, &out);
    try std.testing.expectEqual(@as(usize, 0), r0.reclaimed_count);
    try std.testing.expect(r0.satisfied);
}

test "fail-closed rejection of unsafe UTF-8 boundaries, mismatched weights, and budget exhaustion" {
    try std.testing.expectError(
        error.ZeroMaxBranches,
        tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 0, .max_physical_pages = 16 }),
    );
    try std.testing.expectError(
        error.ZeroMaxPhysicalPages,
        tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 4, .max_physical_pages = 0 }),
    );

    const rev_a = makeDigest(0xD4);
    const rev_b = makeDigest(0xE5);
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 2, .max_physical_pages = 10 });
    defer ledger.deinit();

    try std.testing.expectError(error.UnsafeUtf8Boundary, ledger.createRoot(rootReq(128, 0x51, 0, false, 128, 4, rev_a)));
    try std.testing.expectError(error.InvalidSharedPages, ledger.createRoot(rootReq(128, 0x51, 1, true, 128, 4, rev_a)));
    try std.testing.expectError(error.InvalidTokenRange, ledger.createRoot(rootReq(200, 0x51, 0, true, 128, 4, rev_a)));
    try std.testing.expectError(error.PageBudgetExhausted, ledger.createRoot(rootReq(128, 0x51, 0, true, 128, 11, rev_a)));
    try std.testing.expectEqual(@as(u32, 0), ledger.snapshotStats().active_branches);

    const root_id = try ledger.createRoot(rootReq(128, 0x51, 0, true, 256, 6, rev_a));

    try std.testing.expectError(
        error.ParentNotFound,
        ledger.forkBranch(forkReq(0, .tool_fork, 128, 0x51, 6, true, 256, 2, rev_a)),
    );
    try std.testing.expectError(
        error.WeightRevisionMismatch,
        ledger.forkBranch(forkReq(root_id, .tool_fork, 128, 0x51, 6, true, 256, 2, rev_b)),
    );
    try std.testing.expectError(
        error.UnsafeUtf8Boundary,
        ledger.forkBranch(forkReq(root_id, .tool_fork, 128, 0x51, 6, false, 256, 2, rev_a)),
    );
    try std.testing.expectError(
        error.AnchorOutOfBounds,
        ledger.forkBranch(forkReq(root_id, .tool_fork, 257, 0x51, 6, true, 300, 2, rev_a)),
    );
    try std.testing.expectError(
        error.InvalidSharedPages,
        ledger.forkBranch(forkReq(root_id, .tool_fork, 128, 0x51, 7, true, 256, 2, rev_a)),
    );
    try std.testing.expectError(
        error.PageBudgetExhausted,
        ledger.forkBranch(forkReq(root_id, .tool_fork, 128, 0x51, 6, true, 256, 5, rev_a)),
    );

    _ = try ledger.forkBranch(forkReq(root_id, .stripped_reasoning, 128, 0x51, 6, true, 256, 4, rev_a));
    try std.testing.expectError(
        error.BranchCapacityExhausted,
        ledger.forkBranch(forkReq(root_id, .tool_fork, 128, 0x51, 6, true, 256, 0, rev_a)),
    );
    try std.testing.expectError(error.NotPinned, ledger.unpin(root_id));
    try std.testing.expectError(error.BranchNotFound, ledger.pin(999));
}

test "permutation invariance across all 6 fork orders" {
    const ForkSpec = struct { kind: tbl.BranchKind, token_offset: u32, delta_pages: u32, total_tokens: u32 };
    const specs = [3]ForkSpec{
        .{ .kind = .keep_reasoning, .token_offset = 400, .delta_pages = 9, .total_tokens = 900 },
        .{ .kind = .stripped_reasoning, .token_offset = 400, .delta_pages = 3, .total_tokens = 650 },
        .{ .kind = .tool_fork, .token_offset = 300, .delta_pages = 1, .total_tokens = 500 },
    };
    const perms = [6][3]usize{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 },
        .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    };

    const rev = makeDigest(0x77);
    const shared_digest = makeDigest(0x88);
    var baseline_kind: ?tbl.BranchKind = null;
    var baseline_offset: u32 = 0;
    var baseline_delta: u32 = 0;

    for (perms) |perm| {
        var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 8, .max_physical_pages = 64 });
        defer ledger.deinit();

        const root_id = try ledger.createRoot(rootReq(200, 0x99, 0, true, 500, 5, rev));
        for (perm) |idx| {
            const spec = specs[idx];
            _ = try ledger.forkBranch(
                forkReq(root_id, spec.kind, spec.token_offset, 0x88, 5, true, spec.total_tokens, spec.delta_pages, rev),
            );
        }

        const best = ledger.matchBestBranch(rev, shared_digest, 500).?;
        if (baseline_kind) |exp_kind| {
            try std.testing.expectEqual(exp_kind, best.kind);
            try std.testing.expectEqual(baseline_offset, best.anchor.token_offset);
            try std.testing.expectEqual(baseline_delta, best.delta_pages);
        } else {
            baseline_kind = best.kind;
            baseline_offset = best.anchor.token_offset;
            baseline_delta = best.delta_pages;
        }
        try std.testing.expectEqual(tbl.BranchKind.stripped_reasoning, best.kind);
        try std.testing.expectEqual(@as(u32, 400), best.anchor.token_offset);
        try std.testing.expectEqual(@as(u32, 3), best.delta_pages);

        const capped = ledger.matchBestBranch(rev, shared_digest, 350).?;
        try std.testing.expectEqual(tbl.BranchKind.tool_fork, capped.kind);
        try std.testing.expectEqual(@as(u32, 300), capped.anchor.token_offset);
    }
}

test "preflight u64 counter overflow rejects before any state mutation" {
    const max_u64 = std.math.maxInt(u64);
    const rev = makeDigest(0x5A);
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 8, .max_physical_pages = 64 });
    defer ledger.deinit();

    const root_id = try ledger.createRoot(rootReq(100, 0x61, 0, true, 100, 4, rev));
    const child_id = try ledger.forkBranch(forkReq(root_id, .keep_reasoning, 100, 0x61, 4, true, 300, 6, rev));
    const grand_id = try ledger.forkBranch(forkReq(child_id, .tool_fork, 300, 0x62, 10, true, 500, 4, rev));

    const base_counters = tbl.Counters{
        .total_forks = 2,
        .total_rollbacks = 0,
        .total_reclaimed_pages = 0,
        .next_branch_id = 10,
        .next_generation = 10,
    };

    var c = base_counters;
    c.next_branch_id = max_u64;
    ledger.setCountersForTest(c);
    const s1 = ledger.snapshotStats();
    try std.testing.expectError(error.CounterOverflow, ledger.createRoot(rootReq(50, 0x63, 0, true, 50, 2, rev)));
    try std.testing.expectError(
        error.CounterOverflow,
        ledger.forkBranch(forkReq(root_id, .edit_resume, 100, 0x61, 4, true, 200, 2, rev)),
    );
    try std.testing.expectEqual(s1, ledger.snapshotStats());
    try std.testing.expectEqual(@as(u32, 1), ledger.getBranchInfo(root_id).?.child_count);

    c = base_counters;
    c.total_forks = max_u64;
    ledger.setCountersForTest(c);
    const s2 = ledger.snapshotStats();
    try std.testing.expectError(
        error.CounterOverflow,
        ledger.forkBranch(forkReq(root_id, .stripped_reasoning, 100, 0x61, 4, true, 200, 2, rev)),
    );
    try std.testing.expectEqual(s2, ledger.snapshotStats());

    c = base_counters;
    c.next_generation = max_u64;
    ledger.setCountersForTest(c);
    const s3 = ledger.snapshotStats();
    try std.testing.expectError(error.CounterOverflow, ledger.touch(grand_id));
    try std.testing.expectError(error.CounterOverflow, ledger.rollbackToAnchor(grand_id, 300));
    try std.testing.expectEqual(s3, ledger.snapshotStats());
    try std.testing.expectEqual(@as(u32, 4), ledger.getBranch(grand_id).?.delta_pages);

    c = base_counters;
    c.total_rollbacks = max_u64;
    ledger.setCountersForTest(c);
    const s4 = ledger.snapshotStats();
    try std.testing.expectError(error.CounterOverflow, ledger.rollbackToAnchor(grand_id, 300));
    try std.testing.expectEqual(s4, ledger.snapshotStats());
    try std.testing.expectEqual(@as(u32, 500), ledger.getBranchInfo(grand_id).?.total_tokens);

    c = base_counters;
    c.total_reclaimed_pages = max_u64 - 3;
    ledger.setCountersForTest(c);
    const s5_rb = ledger.snapshotStats();
    try std.testing.expectError(error.CounterOverflow, ledger.rollbackToAnchor(grand_id, 300));
    try std.testing.expectEqual(s5_rb, ledger.snapshotStats());
    try std.testing.expectEqual(@as(u32, 4), ledger.getBranch(grand_id).?.delta_pages);

    c = base_counters;
    c.total_reclaimed_pages = max_u64 - 5;
    ledger.setCountersForTest(c);
    const s5 = ledger.snapshotStats();
    var out = [_]u64{ 0xDEAD, 0xBEEF, 0xCAFE };
    try std.testing.expectError(error.CounterOverflow, ledger.reclaimUnpinned(10, &out));
    try std.testing.expectEqual(s5, ledger.snapshotStats());
    try std.testing.expect(ledger.getBranch(grand_id) != null);
    try std.testing.expect(ledger.getBranch(child_id) != null);
    try std.testing.expectEqual(@as(u64, 0xDEAD), out[0]);
    try std.testing.expectEqual(@as(u64, 0xBEEF), out[1]);
}

test "branch_id tie-break and zero hot-path allocation after init" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 4 });
    var ledger = try tbl.BranchLedger.init(failing.allocator(), .{ .max_branches = 6, .max_physical_pages = 32 });
    defer ledger.deinit();

    const rev = makeDigest(0x19);
    const root_id = try ledger.createRoot(rootReq(256, 0x22, 0, true, 256, 4, rev));
    const first_tie = try ledger.forkBranch(forkReq(root_id, .tool_fork, 256, 0x22, 4, true, 384, 2, rev));
    const second_tie = try ledger.forkBranch(forkReq(root_id, .tool_fork, 256, 0x22, 4, true, 384, 2, rev));
    try std.testing.expect(first_tie < second_tie);

    const best = ledger.matchBestBranch(rev, makeDigest(0x22), 512).?;
    try std.testing.expectEqual(first_tie, best.branch_id);

    _ = try ledger.pin(first_tie);
    _ = try ledger.unpin(first_tie);
    _ = try ledger.rollbackToAnchor(second_tie, 256);
    var out: [4]u64 = undefined;
    _ = try ledger.reclaimUnpinned(4, &out);
    try std.testing.expectEqual(@as(usize, 4), failing.alloc_index);
}

fn exerciseLifecycle(allocator: std.mem.Allocator) !void {
    const rev = makeDigest(0x42);
    var ledger = try tbl.BranchLedger.init(allocator, .{ .max_branches = 8, .max_physical_pages = 32 });
    defer ledger.deinit();

    const root_id = try ledger.createRoot(rootReq(128, 0x11, 0, true, 256, 4, rev));
    const root_rollback = try ledger.rollbackToAnchor(root_id, 128);
    try std.testing.expectEqual(@as(u32, 2), root_rollback.kept_delta_pages);
    const b1 = try ledger.forkBranch(forkReq(root_id, .keep_reasoning, 128, 0x11, 2, true, 512, 8, rev));
    const b2 = try ledger.forkBranch(forkReq(root_id, .stripped_reasoning, 128, 0x11, 2, true, 384, 2, rev));
    _ = ledger.matchBestBranch(rev, makeDigest(0x11), 512) orelse return error.TestUnexpectedResult;
    _ = try ledger.pin(b2);
    _ = try ledger.rollbackToAnchor(b1, 256);
    _ = try ledger.unpin(b2);
    var out: [4]u64 = undefined;
    const res = try ledger.reclaimUnpinned(6, &out);
    try std.testing.expect(res.satisfied);
}

test "checkAllAllocationFailures has zero leaks on OOM during init" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, exerciseLifecycle, .{});
}
