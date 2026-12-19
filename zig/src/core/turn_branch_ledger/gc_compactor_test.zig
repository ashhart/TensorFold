//! Deterministic tests for watermark GC compaction, dense slot remapping, and invariant audits.
const std = @import("std");
const tbl = @import("root.zig");

const rev: tbl.Digest = @splat(0x5A);

fn anchor(offset: u32, shared: u32, tag: u8) tbl.CheckpointAnchor {
    return .{
        .token_offset = offset,
        .utf8_safe_boundary = true,
        .prefix_sha256 = @splat(tag),
        .shared_pages = shared,
    };
}

fn rootReq(offset: u32, total: u32, owned: u32, ckpt: u32, tag: u8) tbl.RootReq {
    return .{
        .kind = .keep_reasoning,
        .anchor = anchor(offset, 0, tag),
        .total_tokens = total,
        .delta_pages = owned,
        .root_checkpoint_pages = ckpt,
        .weight_revision_sha = rev,
    };
}

fn forkReq(parent: u64, kind: tbl.BranchKind, offset: u32, shared: u32, total: u32, delta: u32, tag: u8) tbl.ForkReq {
    return .{
        .parent_branch_id = parent,
        .kind = kind,
        .anchor = anchor(offset, shared, tag),
        .total_tokens = total,
        .delta_pages = delta,
        .weight_revision_sha = rev,
    };
}

test "WatermarkPolicy validates bounds fail-closed" {
    const cfg = tbl.Config{ .max_branches = 8, .max_physical_pages = 32 };
    try std.testing.expectError(error.ZeroMaxBranches, tbl.GcCompactor.init(std.testing.allocator, .{
        .max_branches = 0,
        .max_physical_pages = 32,
    }, .{ .page_high_watermark = 16, .page_low_watermark = 8, .branch_high_watermark = 4, .branch_low_watermark = 2 }));
    try std.testing.expectError(error.ZeroMaxPhysicalPages, tbl.GcCompactor.init(std.testing.allocator, .{
        .max_branches = 8,
        .max_physical_pages = 0,
    }, .{ .page_high_watermark = 16, .page_low_watermark = 8, .branch_high_watermark = 4, .branch_low_watermark = 2 }));
    try std.testing.expectError(error.InvalidPageWatermarks, tbl.GcCompactor.init(std.testing.allocator, cfg, .{
        .page_high_watermark = 10,
        .page_low_watermark = 12,
        .branch_high_watermark = 6,
        .branch_low_watermark = 3,
    }));
    try std.testing.expectError(error.PageWatermarkExceedsBudget, tbl.GcCompactor.init(std.testing.allocator, cfg, .{
        .page_high_watermark = 33,
        .page_low_watermark = 16,
        .branch_high_watermark = 6,
        .branch_low_watermark = 3,
    }));
    try std.testing.expectError(error.InvalidBranchWatermarks, tbl.GcCompactor.init(std.testing.allocator, cfg, .{
        .page_high_watermark = 24,
        .page_low_watermark = 12,
        .branch_high_watermark = 4,
        .branch_low_watermark = 5,
    }));
    try std.testing.expectError(error.BranchWatermarkExceedsBudget, tbl.GcCompactor.init(std.testing.allocator, cfg, .{
        .page_high_watermark = 24,
        .page_low_watermark = 12,
        .branch_high_watermark = 9,
        .branch_low_watermark = 4,
    }));
}

test "page watermark GC protects pinned, protected, and parent branches and compacts densely" {
    const cfg = tbl.Config{ .max_branches = 8, .max_physical_pages = 32 };
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, cfg);
    defer ledger.deinit();
    var gc = try tbl.GcCompactor.init(std.testing.allocator, cfg, .{
        .page_high_watermark = 24,
        .page_low_watermark = 16,
        .branch_high_watermark = 7,
        .branch_low_watermark = 3,
        .max_fragmentation_holes = 2,
    });
    defer gc.deinit();

    const root = try ledger.createRoot(rootReq(128, 128, 6, 6, 0x01));
    const keep_b = try ledger.forkBranch(forkReq(root, .keep_reasoning, 128, 6, 384, 8, 0x02));
    const strip_b = try ledger.forkBranch(forkReq(root, .stripped_reasoning, 128, 6, 256, 4, 0x03));
    const tool_a = try ledger.forkBranch(forkReq(strip_b, .tool_fork, 256, 10, 384, 5, 0x04));
    const tool_b = try ledger.forkBranch(forkReq(strip_b, .tool_fork, 256, 10, 384, 4, 0x05));

    _ = try ledger.pin(tool_b);
    var out: [8]u64 = undefined;
    const rec = try gc.compactIfNeeded(&ledger, &.{keep_b}, &out);

    try std.testing.expect(rec.triggered_by_pages);
    try std.testing.expect(!rec.triggered_by_branches);
    try std.testing.expectEqual(@as(u32, 1), rec.reclaimed_branches);
    try std.testing.expectEqual(@as(u32, 5), rec.reclaimed_pages);
    try std.testing.expectEqual(tool_a, out[0]);
    try std.testing.expect(!rec.page_watermark_satisfied);
    try std.testing.expectEqual(@as(u32, 0), rec.holes_after);
    try std.testing.expect(ledger.getBranch(keep_b) != null);
    try std.testing.expect(ledger.getBranch(tool_b) != null);
    try std.testing.expect(ledger.getBranch(strip_b) != null);
    try tbl.verifyLedgerInvariants(&ledger);

    _ = try ledger.unpin(tool_b);
    const rec2 = try gc.compactIfNeeded(&ledger, &.{}, &out);
    try std.testing.expect(!rec2.triggered_by_pages);
    try std.testing.expectEqual(@as(u32, 0), rec2.reclaimed_branches);

    const tool_c = try ledger.forkBranch(forkReq(strip_b, .tool_fork, 256, 10, 384, 6, 0x06));
    const rec3 = try gc.compactIfNeeded(&ledger, &.{}, &out);
    try std.testing.expect(rec3.triggered_by_pages);
    try std.testing.expect(rec3.page_watermark_satisfied);
    try std.testing.expect(rec3.pages_after <= 16);
    try std.testing.expectEqual(@as(u32, 0), rec3.holes_after);
    try std.testing.expect(ledger.getBranch(keep_b) == null);
    try std.testing.expect(ledger.getBranch(tool_b) == null);
    try std.testing.expect(ledger.getBranch(tool_c) != null);
    try tbl.verifyLedgerInvariants(&ledger);
}

test "branch watermark reclaims zero-page rolled-back leaves and compacts inverted parent indices" {
    const cfg = tbl.Config{ .max_branches = 6, .max_physical_pages = 32 };
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, cfg);
    defer ledger.deinit();
    var gc = try tbl.GcCompactor.init(std.testing.allocator, cfg, .{
        .page_high_watermark = 30,
        .page_low_watermark = 20,
        .branch_high_watermark = 5,
        .branch_low_watermark = 2,
        .max_fragmentation_holes = 1,
    });
    defer gc.deinit();

    const r1 = try ledger.createRoot(rootReq(128, 128, 2, 2, 0x10));
    const c1 = try ledger.forkBranch(forkReq(r1, .tool_fork, 128, 2, 256, 2, 0x11));
    const c2 = try ledger.forkBranch(forkReq(r1, .tool_fork, 128, 2, 256, 2, 0x12));
    const c3 = try ledger.forkBranch(forkReq(r1, .tool_fork, 128, 2, 256, 2, 0x13));
    const c4 = try ledger.forkBranch(forkReq(r1, .tool_fork, 128, 2, 256, 2, 0x14));

    _ = try ledger.rollbackToAnchor(c1, 128);
    _ = try ledger.rollbackToAnchor(c2, 128);
    _ = try ledger.rollbackToAnchor(c3, 128);
    _ = try ledger.touch(c4);

    var out: [6]u64 = undefined;
    const rec = try gc.compactIfNeeded(&ledger, &.{}, &out);
    try std.testing.expect(!rec.triggered_by_pages);
    try std.testing.expect(rec.triggered_by_branches);
    try std.testing.expect(rec.branch_watermark_satisfied);
    try std.testing.expectEqual(@as(u32, 3), rec.reclaimed_branches);
    try std.testing.expectEqual(@as(u32, 2), rec.branches_after);
    try std.testing.expectEqual(@as(u32, 0), rec.holes_after);
    try std.testing.expect(ledger.getBranch(c4) != null);
    try tbl.verifyLedgerInvariants(&ledger);

    _ = try ledger.pin(r1);
    const r2 = try ledger.createRoot(rootReq(128, 128, 2, 2, 0x20));
    const r2_child = try ledger.forkBranch(forkReq(r2, .edit_resume, 128, 2, 256, 2, 0x21));
    _ = try ledger.reclaimUnpinned(2, &out);

    const r2_child2 = try ledger.forkBranch(forkReq(r2, .edit_resume, 128, 2, 256, 2, 0x22));
    try std.testing.expect(ledger.getBranch(r2_child) != null);
    try std.testing.expect(ledger.getBranch(r2_child2) != null);

    var reclaim_one: [1]u64 = undefined;
    _ = try ledger.reclaimUnpinned(2, &reclaim_one);
    const best_r1_before = ledger.matchBestBranch(rev, @splat(0x10), 256).?;
    const best_r2_before = ledger.matchBestBranch(rev, @splat(0x20), 256).?;
    const frag = try gc.compactSlotsOnly(&ledger);
    try std.testing.expectEqual(@as(u32, 0), frag.reclaimed_branches);
    try std.testing.expectEqual(@as(u32, 0), frag.holes_after);
    try tbl.verifyLedgerInvariants(&ledger);
    try std.testing.expectEqual(best_r1_before.branch_id, ledger.matchBestBranch(rev, @splat(0x10), 256).?.branch_id);
    try std.testing.expectEqual(best_r2_before.branch_id, ledger.matchBestBranch(rev, @splat(0x20), 256).?.branch_id);
    _ = try ledger.unpin(r1);
}

test "compactIfNeeded counter overflow preflight leaves ledger, compactor, and output untouched" {
    const cfg = tbl.Config{ .max_branches = 6, .max_physical_pages = 20 };
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, cfg);
    defer ledger.deinit();
    var gc = try tbl.GcCompactor.init(std.testing.allocator, cfg, .{
        .page_high_watermark = 10,
        .page_low_watermark = 4,
        .branch_high_watermark = 5,
        .branch_low_watermark = 2,
    });
    defer gc.deinit();

    const root = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x30));
    const leaf1 = try ledger.forkBranch(forkReq(root, .tool_fork, 128, 4, 256, 4, 0x31));
    _ = try ledger.forkBranch(forkReq(root, .tool_fork, 128, 4, 256, 4, 0x32));

    var out = [_]u64{ 0xDEAD, 0xBEEF, 0xCAFE };
    const base_gc = gc.snapshotStats();
    const base_ledger = ledger.snapshotStats();

    gc.setStatsForTest(.{
        .compaction_generation = std.math.maxInt(u64),
        .total_compactions = 0,
        .total_relocated_slots = 0,
    });
    try std.testing.expectError(error.CounterOverflow, gc.compactIfNeeded(&ledger, &.{}, &out));
    try std.testing.expectEqual(base_ledger, ledger.snapshotStats());
    try std.testing.expectEqual(@as(u64, 0xDEAD), out[0]);

    gc.setStatsForTest(.{
        .compaction_generation = 1,
        .total_compactions = std.math.maxInt(u64),
        .total_relocated_slots = 0,
    });
    try std.testing.expectError(error.CounterOverflow, gc.compactIfNeeded(&ledger, &.{}, &out));
    try std.testing.expectEqual(base_ledger, ledger.snapshotStats());

    gc.setStatsForTest(base_gc);
    ledger.setCountersForTest(.{
        .total_forks = base_ledger.total_forks,
        .total_rollbacks = 0,
        .total_reclaimed_pages = std.math.maxInt(u64) - 1,
        .next_branch_id = base_ledger.next_branch_id,
        .next_generation = base_ledger.next_generation,
    });
    const before_ovf = ledger.snapshotStats();
    try std.testing.expectError(error.CounterOverflow, gc.compactIfNeeded(&ledger, &.{}, &out));
    try std.testing.expectEqual(before_ovf, ledger.snapshotStats());
    try std.testing.expect(ledger.getBranch(leaf1) != null);
    try std.testing.expectEqual(@as(u64, 0xDEAD), out[0]);
    try tbl.verifyLedgerInvariants(&ledger);
}

test "verifyLedgerInvariants detects accounting, refcount, UTF-8, and parent-link corruption" {
    const cfg = tbl.Config{ .max_branches = 4, .max_physical_pages = 16 };
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, cfg);
    defer ledger.deinit();

    const root = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x40));
    _ = try ledger.forkBranch(forkReq(root, .tool_fork, 128, 4, 256, 3, 0x41));
    try tbl.verifyLedgerInvariants(&ledger);

    ledger.used_physical_pages = 17;
    try std.testing.expectError(error.PhysicalPageBudgetExceeded, tbl.verifyLedgerInvariants(&ledger));
    ledger.used_physical_pages = 8;
    try std.testing.expectError(error.PhysicalPageCountMismatch, tbl.verifyLedgerInvariants(&ledger));
    ledger.used_physical_pages = 7;

    ledger.slots[0].child_count = 2;
    try std.testing.expectError(error.ChildCountMismatch, tbl.verifyLedgerInvariants(&ledger));
    ledger.slots[0].child_count = 1;

    ledger.slots[1].node.anchor.utf8_safe_boundary = false;
    try std.testing.expectError(error.UnsafeUtf8Boundary, tbl.verifyLedgerInvariants(&ledger));
    ledger.slots[1].node.anchor.utf8_safe_boundary = true;

    ledger.slots[1].node.branch_id = root;
    try std.testing.expectError(error.DuplicateBranchId, tbl.verifyLedgerInvariants(&ledger));
    ledger.slots[1].node.branch_id = 2;

    ledger.slots[0].parent_slot = 1;
    ledger.slots[0].node.parent_branch_id = 2;
    try std.testing.expectError(error.CycleDetected, tbl.verifyLedgerInvariants(&ledger));
    ledger.slots[0].parent_slot = null;
    ledger.slots[0].node.parent_branch_id = tbl.NO_PARENT;

    try tbl.verifyLedgerInvariants(&ledger);
}

fn exerciseGcCompactor(allocator: std.mem.Allocator) !void {
    const cfg = tbl.Config{ .max_branches = 8, .max_physical_pages = 24 };
    var ledger = try tbl.BranchLedger.init(allocator, cfg);
    defer ledger.deinit();
    var gc = try tbl.GcCompactor.init(allocator, cfg, .{
        .page_high_watermark = 18,
        .page_low_watermark = 10,
        .branch_high_watermark = 6,
        .branch_low_watermark = 3,
        .max_fragmentation_holes = 1,
    });
    defer gc.deinit();

    const root = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x50));
    const a = try ledger.forkBranch(forkReq(root, .keep_reasoning, 128, 4, 256, 6, 0x51));
    const b = try ledger.forkBranch(forkReq(root, .stripped_reasoning, 128, 4, 256, 4, 0x52));
    _ = try ledger.forkBranch(forkReq(b, .tool_fork, 256, 8, 384, 5, 0x53));
    var out: [8]u64 = undefined;
    _ = try gc.compactIfNeeded(&ledger, &.{a}, &out);
    try tbl.verifyLedgerInvariants(&ledger);
}

test "GcCompactor performs zero hot-path allocations and has zero OOM leaks" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 9 });
    const cfg = tbl.Config{ .max_branches = 8, .max_physical_pages = 24 };
    var ledger = try tbl.BranchLedger.init(failing.allocator(), cfg);
    defer ledger.deinit();
    var gc = try tbl.GcCompactor.init(failing.allocator(), cfg, .{
        .page_high_watermark = 16,
        .page_low_watermark = 10,
        .branch_high_watermark = 6,
        .branch_low_watermark = 2,
        .max_fragmentation_holes = 1,
    });
    defer gc.deinit();

    const root = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x60));
    const c1 = try ledger.forkBranch(forkReq(root, .tool_fork, 128, 4, 256, 6, 0x61));
    const c2 = try ledger.forkBranch(forkReq(root, .tool_fork, 128, 4, 256, 6, 0x62));
    _ = try ledger.touch(c2);
    var out: [8]u64 = undefined;
    const rec = try gc.compactIfNeeded(&ledger, &.{}, &out);
    try std.testing.expectEqual(@as(u32, 1), rec.reclaimed_branches);
    try std.testing.expectEqual(c1, out[0]);
    try std.testing.expectEqual(@as(u32, 0), rec.holes_after);
    try tbl.verifyLedgerInvariants(&ledger);
    try std.testing.expectEqual(@as(usize, 9), failing.alloc_index);

    try std.testing.checkAllAllocationFailures(std.testing.allocator, exerciseGcCompactor, .{});
}

test "compactSlotsOnly remaps child stored below parent slot and survives multi-round churn" {
    const cfg = tbl.Config{ .max_branches = 8, .max_physical_pages = 32 };
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, cfg);
    defer ledger.deinit();
    var gc = try tbl.GcCompactor.init(std.testing.allocator, cfg, .{
        .page_high_watermark = 22,
        .page_low_watermark = 12,
        .branch_high_watermark = 7,
        .branch_low_watermark = 3,
        .max_fragmentation_holes = 2,
    });
    defer gc.deinit();

    const r1 = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x70));
    const r2 = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x71));
    const r3 = try ledger.createRoot(rootReq(128, 128, 4, 4, 0x72));
    var out: [8]u64 = undefined;
    _ = try ledger.reclaimUnpinned(8, &out);
    try std.testing.expect(ledger.getBranch(r1) == null);
    try std.testing.expect(ledger.getBranch(r2) == null);
    try std.testing.expect(ledger.getBranch(r3) != null);

    const child = try ledger.forkBranch(forkReq(r3, .stripped_reasoning, 128, 4, 256, 3, 0x73));
    const grand = try ledger.forkBranch(forkReq(child, .tool_fork, 256, 7, 384, 2, 0x74));
    try std.testing.expect(ledger.slots[0].active and ledger.slots[0].node.branch_id == child);
    try std.testing.expect(ledger.slots[2].active and ledger.slots[2].node.branch_id == r3);

    const compact = try gc.compactSlotsOnly(&ledger);
    try std.testing.expectEqual(@as(u32, 0), compact.holes_after);
    try tbl.verifyLedgerInvariants(&ledger);
    try std.testing.expectEqual(r3, ledger.getBranch(child).?.parent_branch_id);
    try std.testing.expectEqual(child, ledger.getBranch(grand).?.parent_branch_id);

    const model = tbl.ModelLineage{
        .model_digest = @splat(0x11),
        .tokenizer_sha = @splat(0x22),
        .kv_dtype_tag = 42,
        .rope_digest = @splat(0x33),
    };
    const mrev = model.weightRevisionSha();
    var mledger = try tbl.BranchLedger.init(std.testing.allocator, cfg);
    defer mledger.deinit();
    var tracker = try tbl.TopologyTracker.init(std.testing.allocator, .{ .max_branches = 8, .max_merges = 8 });
    defer tracker.deinit();

    const base = try mledger.createRoot(.{
        .kind = .keep_reasoning,
        .anchor = anchor(128, 0, 0x80),
        .total_tokens = 128,
        .delta_pages = 4,
        .root_checkpoint_pages = 4,
        .weight_revision_sha = mrev,
    });
    const strip = try mledger.forkBranch(.{
        .parent_branch_id = base,
        .kind = .stripped_reasoning,
        .anchor = anchor(128, 4, 0x81),
        .total_tokens = 256,
        .delta_pages = 3,
        .weight_revision_sha = mrev,
    });

    for (0..4) |round| {
        const tag: u8 = @intCast(0x90 + round * 3);
        const f1 = try mledger.forkBranch(.{
            .parent_branch_id = strip,
            .kind = .tool_fork,
            .anchor = anchor(256, 7, tag),
            .total_tokens = 384,
            .delta_pages = 5,
            .weight_revision_sha = mrev,
        });
        const f2 = try mledger.forkBranch(.{
            .parent_branch_id = strip,
            .kind = .tool_fork,
            .anchor = anchor(256, 7, tag + 1),
            .total_tokens = 384,
            .delta_pages = 5,
            .weight_revision_sha = mrev,
        });
        const mp = try tracker.commitToolMerge(&mledger, .{
            .source_branch_ids = &.{ f1, f2 },
            .merged_kind = .edit_resume,
            .merged_total_tokens = 512,
            .merged_delta_pages = 5,
            .merged_prefix_sha256 = @splat(tag + 2),
            .merged_kv_payload_sha256 = @splat(tag + 0x20),
            .model = model,
        });
        _ = try gc.compactIfNeeded(&mledger, &.{mp.merged_branch_id}, &out);
        _ = tracker.pruneReclaimedSeals(&mledger);
        try tbl.verifyLedgerInvariants(&mledger);
        try std.testing.expect(mledger.getBranch(mp.merged_branch_id) != null);
    }
}
