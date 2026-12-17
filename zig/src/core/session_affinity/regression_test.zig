const std = @import("std");
const testing = std.testing;
const sa = @import("root.zig");

const revision: [32]u8 = @splat(0xa5);
const seal: [32]u8 = @splat(0x3c);
const mib: u64 = 1024 * 1024;
const max_bytes = std.math.maxInt(u64);

fn fingerprint(hash: u64) sa.BlockFingerprint {
    return .{ .content_hash = hash, .weight_revision_sha = revision, .kv_format_id = 7 };
}

fn request(hash: u64, bytes: u64, session: u64) sa.AdmitRequest {
    return .{
        .fingerprint = fingerprint(hash),
        .page_id = hash,
        .token_count = 16,
        .byte_len = bytes,
        .session_id = session,
    };
}

fn pinConfig(blocks: usize, bytes: u64, protected_bytes: u64) sa.PinConfig {
    return .{
        .max_blocks = blocks,
        .pin_budget_bytes = bytes,
        .protected_budget_bytes = protected_bytes,
        .min_sessions = 2,
        .decay_interval = 1024,
        .weight_revision_sha = revision,
        .kv_format_id = 7,
    };
}

test "failed promotion preserves shared protected roots under subsequent admission" {
    var table = try sa.PinTable.init(testing.allocator, pinConfig(3, 5 * mib, 3 * mib));
    defer table.deinit();
    for (1..3) |session| _ = try table.admit(request(1, mib, session));
    for (1..5) |session| _ = try table.admit(request(2, 2 * mib, session));
    for (1..3) |session| _ = try table.admit(request(3, 2 * mib, session));
    const before = table.stats();
    try testing.expectEqual(@as(usize, 2), before.protected_blocks);
    try testing.expectEqual(@as(u64, 3 * mib), before.protected_bytes);
    const candidate = try table.admit(request(3, 2 * mib, 3));
    try testing.expectEqual(@as(?sa.Tier, .probation), candidate.tier);
    try testing.expectEqualDeep(before, table.stats());
    try testing.expectEqual(sa.Tier.protected, (try table.lookup(fingerprint(1))).?.tier);
    try testing.expectEqual(sa.Tier.protected, (try table.lookup(fingerprint(2))).?.tier);
    var reclaimed: [1]sa.ReclaimedPage = undefined;
    const incoming = try table.admitWithReport(request(4, mib, 1), &reclaimed);
    try testing.expectEqual(sa.AdmitStatus.admitted, incoming.status);
    try testing.expectEqual(@as(usize, 1), incoming.evicted_count);
    try testing.expectEqual(@as(u64, 3), reclaimed[0].content_hash);
    try testing.expectEqual(@as(u64, 2 * mib), incoming.evicted_bytes);
    try testing.expectEqual(sa.Tier.protected, (try table.lookup(fingerprint(1))).?.tier);
    try testing.expectEqual(sa.Tier.protected, (try table.lookup(fingerprint(2))).?.tier);
}

test "multi-victim promotion waits for leased roots then demotes only enough colder bytes" {
    var table = try sa.PinTable.init(testing.allocator, pinConfig(4, 6 * mib, 3 * mib));
    defer table.deinit();
    for (1..4) |hash| {
        for (1..3) |session| _ = try table.admit(request(hash, mib, session));
    }
    const first_lease = try table.acquireLease(fingerprint(1), 1);
    const second_lease = try table.acquireLease(fingerprint(2), 1);
    for (1..5) |session| _ = try table.admit(request(4, 2 * mib, session));
    try testing.expectEqual(@as(usize, 3), table.stats().protected_blocks);
    for (1..4) |hash| try testing.expectEqual(sa.Tier.protected, (try table.lookup(fingerprint(hash))).?.tier);
    try table.releaseLease(first_lease);
    const promoted = (try table.touch(fingerprint(4), 4)).?;
    try testing.expectEqual(sa.Tier.protected, promoted.tier);
    try testing.expectEqual(@as(usize, 2), table.stats().protected_blocks);
    try testing.expectEqual(@as(u64, 3 * mib), table.stats().protected_bytes);
    try testing.expectEqual(sa.Tier.probation, (try table.lookup(fingerprint(1))).?.tier);
    try testing.expectEqual(sa.Tier.protected, (try table.lookup(fingerprint(2))).?.tier);
    try testing.expectEqual(sa.Tier.probation, (try table.lookup(fingerprint(3))).?.tier);
    try table.releaseLease(second_lease);
}

test "pin admission evicts at maximum byte budget without overflowing" {
    var table = try sa.PinTable.init(testing.allocator, pinConfig(2, max_bytes, 1));
    defer table.deinit();
    _ = try table.admit(request(1, max_bytes, 1));
    try testing.expectEqual(max_bytes, table.stats().resident_bytes);
    var reclaimed: [1]sa.ReclaimedPage = undefined;
    const incoming = try table.admitWithReport(request(2, 1, 2), &reclaimed);
    try testing.expectEqual(sa.AdmitStatus.admitted, incoming.status);
    try testing.expectEqual(@as(usize, 1), incoming.evicted_count);
    try testing.expectEqual(max_bytes, incoming.evicted_bytes);
    try testing.expectEqual(@as(u64, 1), reclaimed[0].content_hash);
    try testing.expectEqual(@as(?sa.BlockView, null), try table.lookup(fingerprint(1)));
    try testing.expectEqual(@as(u64, 1), table.stats().resident_bytes);
    try testing.expectEqual(@as(usize, 1), table.stats().total_blocks);
}

test "pin admission bypasses a leased maximum block and accepts the exact remaining budget" {
    var table = try sa.PinTable.init(testing.allocator, pinConfig(2, max_bytes, 1));
    defer table.deinit();
    _ = try table.admit(request(1, max_bytes, 1));
    const lease = try table.acquireLease(fingerprint(1), 1);
    const incoming = try table.admit(request(2, 1, 2));
    try testing.expectEqual(sa.AdmitStatus.bypassed, incoming.status);
    try testing.expectEqual(@as(usize, 0), incoming.evicted_count);
    try testing.expectEqual(max_bytes, table.stats().resident_bytes);
    try table.releaseLease(lease);
    _ = try table.evictBlock(1);
    _ = try table.admit(request(1, max_bytes - 1, 1));
    const exact = try table.admit(request(2, 1, 2));
    try testing.expectEqual(sa.AdmitStatus.admitted, exact.status);
    try testing.expectEqual(@as(usize, 0), exact.evicted_count);
    try testing.expectEqual(max_bytes, table.stats().resident_bytes);
    try testing.expectEqual(@as(usize, 2), table.stats().total_blocks);
}

fn worker(id: u32, resident: bool) sa.WorkerCandidate {
    return .{
        .worker_id = id,
        .free_kv_bytes = max_bytes,
        .total_kv_bytes = max_bytes,
        .active_requests = 0,
        .max_active_requests = 1,
        .exactness_seal = seal,
        .resident_blocks = if (resident) &.{9} else &.{},
    };
}

fn register(router: *sa.SessionRouter, candidate: sa.WorkerCandidate) !void {
    try router.registerWorker(.{
        .worker_id = candidate.worker_id,
        .free_kv_bytes = candidate.free_kv_bytes,
        .total_kv_bytes = candidate.total_kv_bytes,
        .active_requests = candidate.active_requests,
        .max_active_requests = candidate.max_active_requests,
        .exactness_seal = candidate.exactness_seal,
        .resident_blocks = candidate.resident_blocks,
    });
}

fn routingCapacityCases(comptime managed: bool) !void {
    const blocks = [_]sa.PrefixBlock{.{ .content_hash = 9, .token_count = 16, .byte_len = 100 }};
    const req: sa.RouteRequest = .{
        .session_id = 1,
        .expected_exactness_seal = seal,
        .prefix_blocks = &blocks,
        .extra_decode_kv_bytes = max_bytes - 50,
    };
    for ([_]bool{ false, true }) |winner_first| {
        var router = try sa.SessionRouter.init(testing.allocator, .{});
        defer router.deinit();
        try register(&router, worker(1, false));
        try register(&router, worker(2, false));
        var ids = router.workers.keyIterator();
        const first_id = ids.next().?.*;
        const second_id = ids.next().?.*;
        const winner_id = if (winner_first) first_id else second_id;
        try router.addWorkerBlock(winner_id, 9);
        const candidates = [_]sa.WorkerCandidate{ worker(first_id, winner_first), worker(second_id, !winner_first) };
        const decision = if (managed) try router.route(req) else try sa.selectWorker(&candidates, req, .{});
        try testing.expectEqual(winner_id, decision.worker_id);
        try testing.expectEqual(@as(usize, 1), decision.eligible_workers);
        try testing.expectEqual(@as(usize, 1), decision.rejected_insufficient_kv);
        try testing.expectEqual(@as(u64, 0), decision.uncached_bytes);
        try testing.expectEqual(@as(u64, 100), decision.matched_bytes);
        try testing.expectEqual(max_bytes - 50, decision.required_free_bytes);
    }
    const incapable = worker(1, false);
    var router = try sa.SessionRouter.init(testing.allocator, .{});
    defer router.deinit();
    try register(&router, incapable);
    try testing.expectError(error.NoEligibleWorker, if (managed) router.route(req) else sa.selectWorker(&.{incapable}, req, .{}));
    const overflow = [_]sa.PrefixBlock{
        .{ .content_hash = 9, .token_count = 16, .byte_len = max_bytes },
        .{ .content_hash = 10, .token_count = 16, .byte_len = 1 },
    };
    var invalid_req = req;
    invalid_req.prefix_blocks = &overflow;
    try testing.expectError(error.Overflow, if (managed) router.route(invalid_req) else sa.selectWorker(&.{incapable}, invalid_req, .{}));
    var exact_req = req;
    exact_req.extra_decode_kv_bytes = max_bytes - 100;
    const exact = if (managed) try router.route(exact_req) else try sa.selectWorker(&.{incapable}, exact_req, .{});
    try testing.expectEqual(max_bytes, exact.required_free_bytes);
}

test "slice routing skips overflowing worker requirements before and after a valid winner" {
    try routingCapacityCases(false);
}

test "managed routing skips overflowing worker requirements before and after a valid winner" {
    try routingCapacityCases(true);
}
