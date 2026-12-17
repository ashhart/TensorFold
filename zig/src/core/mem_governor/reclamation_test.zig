//! Reconciliation failures preserve external ownership, committed chunks, output prefixes and recoverable actions.
const std = @import("std");
const mg = @import("mem_governor.zig");
const a = std.testing.allocator;

test "reconcile allocation failure retains every owner and committed prefill record" {
    for (0..3) |failure| {
        var gov = try mg.Governor.init(.active(10_000));
        defer gov.deinit(a);
        try gov.decodes.register(a, 1, 7000, 10);
        try gov.snapshots.register(a, 2, 500, false);
        const sess = try gov.prefills.addSession(a, 3, 1, 4, 2, @splat(0x12));
        try sess.beginChunk(a, 0, 2, &.{4}, 100);
        _ = try sess.commitChunk(a, &.{ 1, 2 }, "committed KV");
        try sess.beginChunk(a, 2, 2, &.{ 5, 6 }, 2200);
        try sess.recordPartialProgress(1);
        const lineage = sess.lineage_hash;
        const before = gov.measureTelemetry(0).usedBytes();
        var pages: std.ArrayListUnmanaged(u32) = .empty;
        defer pages.deinit(a);
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = failure });
        try std.testing.expectError(error.OutOfMemory, gov.reconcile(failing.allocator(), 0, &pages));
        try std.testing.expect(gov.snapshots.contains(2));
        try std.testing.expectEqual(@as(u64, 500), gov.snapshots.totalBytes());
        try std.testing.expectEqual(mg.SessionState.running, sess.state);
        try std.testing.expectEqual(@as(u32, 2), sess.committed_tokens);
        try std.testing.expectEqualSlices(u8, &lineage, &sess.lineage_hash);
        try std.testing.expectEqualSlices(u32, &.{ 5, 6 }, sess.staged.?.scratch_page_ids);
        try std.testing.expectEqual(before, gov.measureTelemetry(0).usedBytes());
        try std.testing.expectEqual(@as(usize, 0), pages.items.len);
    }
}

test "pending reclamation survives discarded reports and another OOM until the owners acknowledge" {
    var gov = try mg.Governor.init(.active(10_000));
    defer gov.deinit(a);
    const snapshot_backing = try a.alloc(u8, 500);
    var snapshot_live = true;
    defer if (snapshot_live) a.free(snapshot_backing);
    const scratch_backing = try a.alloc(u8, 2200);
    var scratch_live = true;
    defer if (scratch_live) a.free(scratch_backing);
    try gov.decodes.register(a, 1, 7000, 10);
    try gov.snapshots.register(a, 2, snapshot_backing.len, false);
    const sess = try gov.prefills.addSession(a, 3, 1, 4, 2, @splat(0x34));
    try sess.beginChunk(a, 0, 2, &.{4}, 100);
    _ = try sess.commitChunk(a, &.{ 1, 2 }, "sealed");
    try sess.beginChunk(a, 2, 2, &.{ 5, 6 }, scratch_backing.len);
    const before = gov.measureTelemetry(0).usedBytes();
    var report = try gov.reconcile(a, 0, null);
    try std.testing.expectEqual(@as(usize, 1), report.evicted_snapshots.items.len);
    try std.testing.expectEqual(@as(usize, 1), report.paused_prefills.items.len);
    report.deinit(a);
    try std.testing.expectEqual(before, gov.measureTelemetry(0).usedBytes());
    try std.testing.expectError(error.ReclamationPending, sess.resumeSession(sess.lineage_hash));
    try std.testing.expectError(error.ReclamationPending, gov.snapshots.acquireRef(2));
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
    try std.testing.expectError(error.OutOfMemory, gov.reconcile(failing.allocator(), 0, null));
    var pages: std.ArrayListUnmanaged(u32) = .empty;
    defer pages.deinit(a);
    var retry = try gov.reconcile(a, 0, &pages);
    defer retry.deinit(a);
    try std.testing.expectEqual(@as(u64, 2), retry.evicted_snapshots.items[0].snapshot_id);
    try std.testing.expectEqual(@as(u64, 3), retry.paused_prefills.items[0].request_id);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6 }, pages.items);
    a.free(snapshot_backing);
    snapshot_live = false;
    try std.testing.expect(gov.snapshots.acknowledge(2));
    a.free(scratch_backing);
    scratch_live = false;
    try std.testing.expect(sess.acknowledge(a));
    try std.testing.expect(!sess.acknowledge(a));
    try std.testing.expect(!gov.snapshots.acknowledge(2));
    try std.testing.expectEqual(@as(u64, 7006), gov.measureTelemetry(0).usedBytes());
    const resumed = try sess.resumeSession(sess.lineage_hash);
    try std.testing.expectEqual(@as(u32, 2), resumed.next_token_offset);
    try std.testing.expect(gov.decodes.contains(1));
}
