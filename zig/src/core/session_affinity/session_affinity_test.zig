const std = @import("std");
const testing = std.testing;
const sa = @import("root.zig");

const rev_a: [32]u8 = @splat(0xa5);
const rev_b: [32]u8 = @splat(0x5a);
const seal_a: [32]u8 = @splat(0x3c);
const seal_b: [32]u8 = @splat(0xc3);
const zero_digest: [32]u8 = @splat(0);
const mib: u64 = 1024 * 1024;

fn fpA(hash: u64) sa.BlockFingerprint {
    return .{ .content_hash = hash, .weight_revision_sha = rev_a, .kv_format_id = 7 };
}

fn admitReq(hash: u64, page_id: u64, tokens: u32, bytes: u64, sid: u64, lineage: bool) sa.AdmitRequest {
    return .{
        .fingerprint = fpA(hash),
        .page_id = page_id,
        .token_count = tokens,
        .byte_len = bytes,
        .session_id = sid,
        .has_snapshot_lineage = lineage,
    };
}

fn workerCand(id: u32, free_b: u64, active: u32, seal: [32]u8, blocks: []const u64) sa.WorkerCandidate {
    return .{
        .worker_id = id,
        .free_kv_bytes = free_b,
        .total_kv_bytes = 16 * mib,
        .active_requests = active,
        .max_active_requests = 8,
        .exactness_seal = seal,
        .resident_blocks = blocks,
    };
}

test "1-shot burst scan resistance preserves 4-agent shared 64K prefix" {
    var table = try sa.PinTable.init(testing.allocator, .{
        .max_blocks = 80,
        .pin_budget_bytes = 80 * mib,
        .protected_budget_bytes = 64 * mib,
        .min_sessions = 2,
        .promote_hits = 3,
        .decay_interval = 128,
        .weight_revision_sha = rev_a,
        .kv_format_id = 7,
    });
    defer table.deinit();
    const shared_blocks: usize = 64;
    for (1..5) |agent_idx| {
        const sid: u64 = @intCast(agent_idx);
        for (0..shared_blocks) |b| {
            const hash: u64 = 0x1000 + @as(u64, @intCast(b));
            const res = try table.admit(admitReq(hash, 100 + @as(u64, @intCast(b)), 1024, mib, sid, true));
            if (agent_idx == 1) {
                try testing.expectEqual(sa.AdmitStatus.admitted, res.status);
                try testing.expectEqual(@as(?sa.Tier, .probation), res.tier);
            } else {
                try testing.expectEqual(sa.AdmitStatus.hit, res.status);
                try testing.expectEqual(@as(?sa.Tier, .protected), res.tier);
            }
        }
    }
    try testing.expectEqual(@as(usize, 64), table.stats().protected_blocks);
    try testing.expectEqual(@as(u64, 64 * mib), table.stats().protected_bytes);
    try testing.expect(table.stats().decay_epochs >= 1);
    for (0..64) |burst_idx| {
        const h: u64 = 0x90000 + @as(u64, @intCast(burst_idx));
        const res = try table.admit(admitReq(h, 5000 + burst_idx, 1024, mib, 1000 + burst_idx, false));
        try testing.expectEqual(sa.AdmitStatus.admitted, res.status);
        try testing.expectEqual(@as(?sa.Tier, .probation), res.tier);
        try testing.expect(table.stats().total_blocks <= 80);
        try testing.expect(table.stats().resident_bytes <= 80 * mib);
    }
    for (0..shared_blocks) |b| {
        const view = (try table.lookup(fpA(0x1000 + @as(u64, @intCast(b))))) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(sa.Tier.protected, view.tier);
        try testing.expectEqual(@as(u32, 4), view.distinct_sessions);
    }
    table.detachSession(4);
    const detached = (try table.lookup(fpA(0x1000))) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 3), detached.distinct_sessions);
    var tight = try sa.PinTable.init(testing.allocator, .{
        .max_blocks = 8,
        .pin_budget_bytes = 8 * mib,
        .protected_budget_bytes = 8 * mib,
        .min_sessions = 2,
        .promote_hits = 3,
        .decay_interval = 64,
        .weight_revision_sha = rev_a,
        .kv_format_id = 7,
    });
    defer tight.deinit();
    for (0..8) |b| {
        const h: u64 = 0x200 + @as(u64, @intCast(b));
        _ = try tight.admit(admitReq(h, b, 1024, mib, 1, false));
        const promoted = try tight.admit(admitReq(h, b, 1024, mib, 2, false));
        try testing.expectEqual(@as(?sa.Tier, .protected), promoted.tier);
    }
    for (0..32) |burst_idx| {
        const res = try tight.admit(admitReq(0x7000 + burst_idx, 700 + burst_idx, 1024, mib, 500 + burst_idx, false));
        try testing.expectEqual(sa.AdmitStatus.bypassed, res.status);
        try testing.expectEqual(@as(usize, 0), res.evicted_count);
    }
    try testing.expectEqual(@as(u64, 32), tight.stats().bypassed_admissions);
    try testing.expectEqual(@as(usize, 8), tight.stats().protected_blocks);
}

test "active leases refuse eviction, guard double-release, and track snapshot zeroing" {
    var table = try sa.PinTable.init(testing.allocator, .{
        .max_blocks = 2,
        .pin_budget_bytes = 2 * mib,
        .protected_budget_bytes = 2 * mib,
        .min_sessions = 4,
        .promote_hits = 10,
        .decay_interval = 64,
        .weight_revision_sha = rev_a,
        .kv_format_id = 7,
    });
    defer table.deinit();
    _ = try table.admit(admitReq(11, 101, 512, mib, 1, true));
    _ = try table.admit(admitReq(22, 202, 512, mib, 1, false));
    const lease1 = try table.acquireLease(fpA(11), 1);
    const lease2 = try table.acquireLease(fpA(11), 2);
    try testing.expectError(error.BlockLeased, table.evictBlock(11));
    try testing.expectError(error.ActiveLeasesRemaining, table.tryDeinit());
    var reclaimed: [4]sa.ReclaimedPage = undefined;
    const admitted = try table.admitWithReport(admitReq(33, 303, 512, mib, 3, true), &reclaimed);
    try testing.expectEqual(sa.AdmitStatus.admitted, admitted.status);
    try testing.expectEqual(@as(usize, 1), admitted.evicted_count);
    try testing.expectEqual(@as(u64, 22), reclaimed[0].content_hash);
    try testing.expect(!reclaimed[0].must_zero_before_reuse);
    try testing.expect(!admitted.must_zero_before_reuse);
    const lease3 = try table.acquireLease(fpA(33), 3);
    const blocked = try table.admit(admitReq(44, 404, 512, mib, 4, false));
    try testing.expectEqual(sa.AdmitStatus.bypassed, blocked.status);
    try table.releaseLease(lease1);
    try testing.expectError(error.DoubleRelease, table.releaseLease(lease1));
    try testing.expectError(error.BlockLeased, table.evictBlock(11));
    try testing.expectError(error.UnknownLease, table.releaseLease(.{ .lease_id = 9999, .content_hash = 11, .generation = lease2.generation }));
    try testing.expectError(error.InvalidLease, table.releaseLease(.{ .lease_id = 0, .content_hash = 11, .generation = lease2.generation }));
    try testing.expectError(error.InvalidLease, table.releaseLease(.{ .lease_id = lease2.lease_id, .content_hash = 99, .generation = lease2.generation }));
    try table.releaseLease(lease2);
    try testing.expectError(error.DoubleRelease, table.releaseLease(lease2));
    const ev = try table.evictBlock(11);
    try testing.expectEqual(@as(u64, 101), ev.page_id);
    try testing.expect(ev.must_zero_before_reuse);
    try table.releaseLease(lease3);
    const ev33 = try table.evictBlock(33);
    try testing.expect(ev33.must_zero_before_reuse);
    try testing.expectEqual(@as(u64, 2), table.stats().must_zero_reclaims);
}

test "weight-revision, kv-format, and exactness-seal mismatch fail closed" {
    var table = try sa.PinTable.init(testing.allocator, .{
        .max_blocks = 8,
        .pin_budget_bytes = 8 * mib,
        .protected_budget_bytes = 6 * mib,
        .min_sessions = 2,
        .promote_hits = 2,
        .decay_interval = 64,
        .weight_revision_sha = rev_a,
        .kv_format_id = 7,
    });
    defer table.deinit();
    _ = try table.admit(admitReq(1, 1, 256, mib, 1, true));
    _ = try table.admit(admitReq(2, 2, 256, mib, 1, false));
    const single_hit = (try table.touch(fpA(2), 1)) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(sa.Tier.protected, single_hit.tier);
    var flipped = rev_a;
    flipped[31] ^= 1;
    const bad_rev: sa.BlockFingerprint = .{ .content_hash = 1, .weight_revision_sha = flipped, .kv_format_id = 7 };
    const bad_fmt: sa.BlockFingerprint = .{ .content_hash = 1, .weight_revision_sha = rev_a, .kv_format_id = 8 };
    try testing.expectError(error.RevisionMismatch, table.lookup(bad_rev));
    try testing.expectError(error.RevisionMismatch, table.touch(bad_rev, 1));
    try testing.expectError(error.RevisionMismatch, table.acquireLease(bad_rev, 1));
    try testing.expectError(error.KvFormatMismatch, table.lookup(bad_fmt));
    try testing.expectError(error.KvFormatMismatch, table.touch(bad_fmt, 1));
    try testing.expectError(error.KvFormatMismatch, table.acquireLease(bad_fmt, 1));
    const held = try table.acquireLease(fpA(1), 1);
    var rot_reclaimed: [4]sa.ReclaimedPage = undefined;
    const rot = try table.rotateRevision(rev_b, 9, &rot_reclaimed);
    try testing.expectEqual(@as(usize, 1), rot.reclaimed_count);
    try testing.expectEqual(@as(usize, 0), rot.must_zero_reclaims);
    try testing.expectEqual(@as(usize, 1), rot.deferred_leased_count);
    try testing.expectEqual(@as(u64, 2), rot_reclaimed[0].content_hash);
    try testing.expectError(error.RevisionMismatch, table.lookup(fpA(1)));
    const new_fp1: sa.BlockFingerprint = .{ .content_hash = 1, .weight_revision_sha = rev_b, .kv_format_id = 9 };
    try testing.expectError(error.RevisionMismatch, table.lookup(new_fp1));
    try testing.expectError(error.BlockLeased, table.evictBlock(1));
    try table.releaseLease(held);
    try testing.expect((try table.evictBlock(1)).must_zero_before_reuse);
    try testing.expectEqual(@as(?sa.BlockView, null), try table.lookup(new_fp1));
    const blocks = [_]sa.PrefixBlock{
        .{ .content_hash = 10, .token_count = 512, .byte_len = mib },
        .{ .content_hash = 20, .token_count = 512, .byte_len = mib },
        .{ .content_hash = 30, .token_count = 512, .byte_len = mib },
        .{ .content_hash = 40, .token_count = 512, .byte_len = mib },
    };
    const gap_blocks = [_]u64{ 10, 20, 40 };
    const all_blocks = [_]u64{ 10, 20, 30, 40 };
    const workers = [_]sa.WorkerCandidate{
        workerCand(1, 16 * mib, 0, seal_b, &all_blocks),
        workerCand(2, 16 * mib, 0, zero_digest, &all_blocks),
        workerCand(3, mib, 0, seal_a, &gap_blocks),
        workerCand(4, 2 * mib, 1, seal_a, &gap_blocks),
        workerCand(5, 16 * mib, 8, seal_a, &all_blocks),
    };
    const dec = try sa.selectWorker(&workers, .{ .session_id = 42, .expected_exactness_seal = seal_a, .prefix_blocks = &blocks }, .{});
    try testing.expectEqual(@as(u32, 4), dec.worker_id);
    try testing.expectEqual(@as(usize, 2), dec.matched_blocks);
    try testing.expectEqual(@as(u64, 1024), dec.matched_tokens);
    try testing.expectEqual(@as(u64, 2 * mib), dec.matched_bytes);
    try testing.expectEqual(@as(u64, 2 * mib), dec.uncached_bytes);
    try testing.expectEqual(@as(usize, 1), dec.eligible_workers);
    try testing.expectEqual(@as(usize, 2), dec.rejected_seal_mismatch);
    try testing.expectEqual(@as(usize, 1), dec.rejected_insufficient_kv);
    try testing.expectEqual(@as(usize, 1), dec.rejected_overloaded);
    try testing.expectError(error.NoEligibleWorker, sa.selectWorker(workers[0..3], .{
        .session_id = 42,
        .expected_exactness_seal = seal_a,
        .prefix_blocks = &blocks,
    }, .{}));
}

fn nextPermutation(comptime T: type, items: []T) bool {
    if (items.len < 2) return false;
    var i: usize = items.len - 1;
    while (i > 0 and items[i - 1] >= items[i]) i -= 1;
    if (i == 0) return false;
    var j: usize = items.len - 1;
    while (items[j] <= items[i - 1]) j -= 1;
    std.mem.swap(T, &items[i - 1], &items[j]);
    std.mem.reverse(T, items[i..]);
    return true;
}

test "worker selection is 100% permutation invariant across all 5! = 120 orderings" {
    const blocks = [_]sa.PrefixBlock{
        .{ .content_hash = 101, .token_count = 1024, .byte_len = mib },
        .{ .content_hash = 102, .token_count = 1024, .byte_len = mib },
        .{ .content_hash = 103, .token_count = 1024, .byte_len = mib },
        .{ .content_hash = 104, .token_count = 1024, .byte_len = mib },
    };
    const base_workers = [_]sa.WorkerCandidate{
        workerCand(10, 8 * mib, 2, seal_a, &.{ 101, 102, 103 }),
        workerCand(4, 8 * mib, 2, seal_a, &.{ 101, 102, 103 }),
        workerCand(2, 16 * mib, 0, seal_b, &.{ 101, 102, 103, 104 }),
        workerCand(7, 10 * mib, 1, seal_a, &.{ 101, 102 }),
        workerCand(1, mib, 0, seal_a, &.{101}),
    };
    const req: sa.RouteRequest = .{
        .session_id = 77,
        .expected_exactness_seal = seal_a,
        .prefix_blocks = &blocks,
        .extra_decode_kv_bytes = mib,
    };
    var order = [_]usize{ 0, 1, 2, 3, 4 };
    var permutations: usize = 0;
    var expected: ?sa.RouteDecision = null;
    while (true) {
        var permuted: [5]sa.WorkerCandidate = undefined;
        var router = try sa.SessionRouter.init(testing.allocator, .{});
        defer router.deinit();
        for (order, 0..) |src_idx, dst_idx| {
            const w = base_workers[src_idx];
            permuted[dst_idx] = w;
            try router.registerWorker(.{
                .worker_id = w.worker_id,
                .free_kv_bytes = w.free_kv_bytes,
                .total_kv_bytes = w.total_kv_bytes,
                .active_requests = w.active_requests,
                .max_active_requests = w.max_active_requests,
                .exactness_seal = w.exactness_seal,
                .resident_blocks = w.resident_blocks,
            });
        }
        const slice_dec = try sa.selectWorker(&permuted, req, .{});
        const router_dec = try router.route(req);
        try testing.expectEqualDeep(slice_dec, router_dec);
        try testing.expectEqual(@as(u32, 4), slice_dec.worker_id);
        if (expected) |exp| try testing.expectEqualDeep(exp, slice_dec) else expected = slice_dec;
        permutations += 1;
        if (!nextPermutation(usize, &order)) break;
    }
    try testing.expectEqual(@as(usize, 120), permutations);
}

fn allocationExercise(allocator: std.mem.Allocator) !void {
    var table = try sa.PinTable.init(allocator, .{
        .max_blocks = 6,
        .pin_budget_bytes = 6 * mib,
        .protected_budget_bytes = 4 * mib,
        .min_sessions = 2,
        .promote_hits = 3,
        .decay_interval = 16,
        .weight_revision_sha = rev_a,
        .kv_format_id = 7,
    });
    defer table.deinit();
    for (0..8) |idx| {
        const h: u64 = 1000 + @as(u64, @intCast(idx));
        _ = try table.admit(admitReq(h, idx, 512, mib, 1, idx % 2 == 0));
        if (idx < 3) _ = try table.admit(admitReq(h, idx, 512, mib, 2, true));
    }
    const lease = try table.acquireLease(fpA(1000), 3);
    var reclaimed: [8]sa.ReclaimedPage = undefined;
    _ = try table.rotateRevision(rev_b, 8, &reclaimed);
    try table.releaseLease(lease);
    _ = try table.evictBlock(1000);
    var router = try sa.SessionRouter.init(allocator, .{ .max_workers = 4, .max_blocks_per_worker = 16, .max_sticky_sessions = 8 });
    defer router.deinit();
    try router.registerWorker(.{
        .worker_id = 1,
        .free_kv_bytes = 8 * mib,
        .total_kv_bytes = 16 * mib,
        .active_requests = 1,
        .max_active_requests = 8,
        .exactness_seal = seal_a,
        .resident_blocks = &.{ 10, 20 },
    });
    try router.registerWorker(.{
        .worker_id = 2,
        .free_kv_bytes = 8 * mib,
        .total_kv_bytes = 16 * mib,
        .active_requests = 1,
        .max_active_requests = 8,
        .exactness_seal = seal_a,
        .resident_blocks = &.{ 10, 20, 30 },
    });
    try router.addWorkerBlock(1, 30);
    try router.bindSession(50, 1);
    const blocks = [_]sa.PrefixBlock{
        .{ .content_hash = 10, .token_count = 256, .byte_len = mib },
        .{ .content_hash = 20, .token_count = 256, .byte_len = mib },
        .{ .content_hash = 30, .token_count = 256, .byte_len = mib },
    };
    const dec = try router.routeAndBind(.{ .session_id = 50, .expected_exactness_seal = seal_a, .prefix_blocks = &blocks });
    try testing.expectEqual(@as(u32, 1), dec.worker_id);
    try testing.expect(dec.sticky_hit);
    try router.updateWorkerLoad(1, 4 * mib, 2);
    try router.unregisterWorker(1);
    try testing.expectEqual(@as(usize, 0), router.stickyCount());
}

test "bounded allocation and zero leaks across all injected OOM points" {
    try testing.checkAllAllocationFailures(testing.allocator, allocationExercise, .{});
}

test "overflow, zero-capacity, and corrupt-budget negative controls" {
    const valid_cfg: sa.PinConfig = .{
        .max_blocks = 4,
        .pin_budget_bytes = 4 * mib,
        .protected_budget_bytes = 2 * mib,
        .min_sessions = 2,
        .promote_hits = 2,
        .decay_interval = 16,
        .weight_revision_sha = rev_a,
        .kv_format_id = 7,
    };
    const bad_cfgs = [_]sa.PinConfig{
        .{ .max_blocks = 0, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 2 * mib, .weight_revision_sha = rev_a, .kv_format_id = 7 },
        .{ .max_blocks = 4, .pin_budget_bytes = 0, .protected_budget_bytes = 0, .weight_revision_sha = rev_a, .kv_format_id = 7 },
        .{ .max_blocks = 4, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 0, .weight_revision_sha = rev_a, .kv_format_id = 7 },
        .{ .max_blocks = 4, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 5 * mib, .weight_revision_sha = rev_a, .kv_format_id = 7 },
        .{ .max_blocks = 4, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 2 * mib, .min_sessions = 0, .weight_revision_sha = rev_a, .kv_format_id = 7 },
        .{ .max_blocks = 4, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 2 * mib, .min_sessions = sa.pin_table.max_tracked_sessions + 1, .weight_revision_sha = rev_a, .kv_format_id = 7 },
        .{ .max_blocks = 4, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 2 * mib, .promote_hits = 0, .weight_revision_sha = rev_a, .kv_format_id = 7 },
        .{ .max_blocks = 4, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 2 * mib, .decay_interval = 0, .weight_revision_sha = rev_a, .kv_format_id = 7 },
        .{ .max_blocks = 4, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 2 * mib, .weight_revision_sha = rev_a, .kv_format_id = 0 },
        .{ .max_blocks = 4, .pin_budget_bytes = 4 * mib, .protected_budget_bytes = 2 * mib, .weight_revision_sha = zero_digest, .kv_format_id = 7 },
    };
    for (bad_cfgs) |cfg| try testing.expectError(error.InvalidConfig, sa.PinTable.init(testing.allocator, cfg));
    var table = try sa.PinTable.init(testing.allocator, valid_cfg);
    defer table.deinit();
    try testing.expectError(error.InvalidBlockSize, table.admit(admitReq(1, 1, 0, mib, 1, false)));
    try testing.expectError(error.InvalidBlockSize, table.admit(admitReq(1, 1, 16, 0, 1, false)));
    try testing.expectError(error.InvalidSessionId, table.admit(admitReq(1, 1, 16, mib, 0, false)));
    try testing.expectError(error.BlockExceedsBudget, table.admit(admitReq(1, 1, 16, 5 * mib, 1, false)));
    _ = try table.admit(admitReq(1, 1, 16, mib, 1, false));
    try testing.expectError(error.GeometryMismatch, table.admit(admitReq(1, 1, 32, mib, 2, false)));
    try testing.expectError(error.InvalidWeights, sa.selectWorker(&.{}, .{
        .session_id = 1,
        .expected_exactness_seal = seal_a,
        .prefix_blocks = &.{},
    }, .{ .prefix_reuse_weight = 0, .load_headroom_weight = 0, .kv_headroom_weight = 0, .sticky_affinity_bonus = 0 }));
    try testing.expectError(error.UnsealedRequest, sa.selectWorker(&.{}, .{ .session_id = 1, .expected_exactness_seal = zero_digest, .prefix_blocks = &.{} }, .{}));
    try testing.expectError(error.InvalidSessionId, sa.selectWorker(&.{}, .{ .session_id = 0, .expected_exactness_seal = seal_a, .prefix_blocks = &.{} }, .{}));
    const overflow_blocks = [_]sa.PrefixBlock{
        .{ .content_hash = 1, .token_count = 16, .byte_len = std.math.maxInt(u64) - 8 },
        .{ .content_hash = 2, .token_count = 16, .byte_len = 16 },
    };
    try testing.expectError(error.Overflow, sa.selectWorker(&.{}, .{ .session_id = 1, .expected_exactness_seal = seal_a, .prefix_blocks = &overflow_blocks }, .{}));
    const valid_worker = workerCand(1, 8 * mib, 0, seal_a, &.{});
    const dup_workers = [_]sa.WorkerCandidate{ valid_worker, valid_worker };
    try testing.expectError(error.DuplicateWorkerId, sa.selectWorker(&dup_workers, .{ .session_id = 1, .expected_exactness_seal = seal_a, .prefix_blocks = &.{} }, .{}));
    var bad_worker = valid_worker;
    bad_worker.free_kv_bytes = 17 * mib;
    try testing.expectError(error.InvalidWorkerState, sa.selectWorker(&.{bad_worker}, .{ .session_id = 1, .expected_exactness_seal = seal_a, .prefix_blocks = &.{} }, .{}));
    const single_block = [_]sa.PrefixBlock{.{ .content_hash = 9, .token_count = 16, .byte_len = 100 }};
    try testing.expectError(error.NoEligibleWorker, sa.selectWorker(&.{valid_worker}, .{
        .session_id = 1,
        .expected_exactness_seal = seal_a,
        .prefix_blocks = &single_block,
        .extra_decode_kv_bytes = std.math.maxInt(u64) - 50,
    }, .{}));
    try testing.expectError(error.InvalidConfig, sa.SessionRouter.init(testing.allocator, .{ .max_workers = 0 }));
    var bounded = try sa.SessionRouter.init(testing.allocator, .{ .max_workers = 1, .max_blocks_per_worker = 1, .max_sticky_sessions = 1 });
    defer bounded.deinit();
    try bounded.registerWorker(.{ .worker_id = 1, .free_kv_bytes = 4 * mib, .total_kv_bytes = 4 * mib, .active_requests = 0, .max_active_requests = 2, .exactness_seal = seal_a, .resident_blocks = &.{100} });
    try testing.expectError(error.WorkerCapacityExceeded, bounded.registerWorker(.{ .worker_id = 2, .free_kv_bytes = 4 * mib, .total_kv_bytes = 4 * mib, .active_requests = 0, .max_active_requests = 2, .exactness_seal = seal_a }));
    try testing.expectError(error.BlockCapacityExceeded, bounded.addWorkerBlock(1, 200));
    try bounded.bindSession(10, 1);
    try testing.expectError(error.StickyCapacityExceeded, bounded.bindSession(20, 1));
}

test "protected tier demotes strictly colder block and sticky affinity breaks score ties" {
    var table = try sa.PinTable.init(testing.allocator, .{
        .max_blocks = 4,
        .pin_budget_bytes = 4 * mib,
        .protected_budget_bytes = 1 * mib,
        .min_sessions = 2,
        .promote_hits = 3,
        .decay_interval = 64,
        .weight_revision_sha = rev_a,
        .kv_format_id = 7,
    });
    _ = try table.admit(admitReq(10, 1, 512, mib, 1, false));
    _ = try table.admit(admitReq(10, 1, 512, mib, 2, false));
    try testing.expectEqual(sa.Tier.protected, (try table.lookup(fpA(10))).?.tier);
    _ = try table.admit(admitReq(20, 2, 512, mib, 1, false));
    _ = try table.admit(admitReq(20, 2, 512, mib, 2, false));
    try testing.expectEqual(sa.Tier.probation, (try table.lookup(fpA(20))).?.tier);
    const hotter = try table.admit(admitReq(20, 2, 512, mib, 3, false));
    try testing.expectEqual(@as(?sa.Tier, .protected), hotter.tier);
    try testing.expectEqual(sa.Tier.probation, (try table.lookup(fpA(10))).?.tier);
    try table.tryDeinit();
    const blocks = [_]sa.PrefixBlock{
        .{ .content_hash = 501, .token_count = 512, .byte_len = mib },
        .{ .content_hash = 502, .token_count = 512, .byte_len = mib },
    };
    const sticky_list = [_]u64{99};
    const w1 = workerCand(1, 8 * mib, 1, seal_a, &.{ 501, 502 });
    var w2 = workerCand(2, 8 * mib, 1, seal_a, &.{ 501, 502 });
    w2.sticky_sessions = &sticky_list;
    const dec = try sa.selectWorker(&.{ w1, w2 }, .{
        .session_id = 99,
        .expected_exactness_seal = seal_a,
        .prefix_blocks = &blocks,
    }, .{});
    try testing.expectEqual(@as(u32, 2), dec.worker_id);
    try testing.expect(dec.sticky_hit);
}
