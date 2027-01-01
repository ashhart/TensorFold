//! Qwen4 paged host admission, prefix reuse and asynchronous failure tests.
const std = @import("std");
const helpers = @import("native_host_test.zig");
const t = helpers.t;
const a = helpers.a;
const Api = helpers.Api;
const L = helpers.L;
const fixture = helpers.fixture;
const admission = helpers.admission;
const P = helpers.P;
const Box = helpers.Box;

test "Qwen4 failed asynchronous snapshot save stays quarantined through teardown recovery" {
    var case_fixture = try fixture.Fixture.openWithConfig(@embedFile("fixtures/paged-dense.json"));
    defer case_fixture.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const case_path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{case_fixture.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var problem: @import("config.zig").Problem = .{};
    P.freed = 0;
    const opened = try H.open(a, std.testing.io, .{
        .dir = case_path,
        .model_type = "qwen4",
        .device = 1,
        .context = 768,
        .lanes = 2,
        .lanes_fixed = true,
        .drafts = false,
        .prompt_cache_gib = 0.01,
    }, &problem);
    var closed = false;
    defer {
        if (!closed) opened.close(opened.ctx);
        if (P.live) |live| live.storage.fail_drain = false;
        _ = H.recover();
    }
    const host: *H = @ptrCast(@alignCast(opened.ctx));
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast(i % 29);
    const chunk_starts = [_]u32{256};
    const request: Api.Request = .{
        .prompt = &tokens,
        .max_tokens = 2,
        .history_len = tokens.len,
        .chunks = &chunk_starts,
        .drafts = false,
    };

    // Queue snapshot copies. Let every prefill step to the first checkpoint drain, then fail the radix fence.
    P.live.?.storage.defer_copies = true;
    const prefill_step = @import("native_admission.zig").prefillWindow(host.e.?.o);
    const prefill_drains_before_checkpoint = @divExact(@as(usize, chunk_starts[0]), prefill_step);
    P.live.?.storage.drains_before_failure = prefill_drains_before_checkpoint;
    var failed_save: Box = .{};
    try opened.engine.submit(1, &request, .{ .ctx = &failed_save, .event = Box.event });
    try failed_save.waitFailed();
    if (host.e.?.healthy() or !host.e.?.pages.?.pool.quarantined.load(.acquire) or host.adapter.prefix.?.store.tree.snaps == 0)
        std.debug.print("snapshot save stage: healthy={} quarantined={} snapshots={} pending_copies={} copies={} writes={}\n", .{
            host.e.?.healthy(),                        host.e.?.pages.?.pool.quarantined.load(.acquire), host.adapter.prefix.?.store.tree.snaps,
            P.live.?.storage.pending_copies.items.len, P.live.?.storage.copies,                          P.live.?.storage.writes,
        });
    if (host.e.?.healthy() or !host.e.?.pages.?.pool.quarantined.load(.acquire))
        std.debug.print("snapshot save failure did not poison its engine/pool: healthy={} quarantined={}\n", .{ host.e.?.healthy(), host.e.?.pages.?.pool.quarantined.load(.acquire) });
    try t.expect(!host.e.?.healthy());
    try t.expect(host.e.?.pages.?.pool.quarantined.load(.acquire));
    try t.expect(host.adapter.prefix.?.store.tree.snaps > 0); // radix saw the legacy void fence complete
    const policy = host.host.share_store.?.query_policy.?;
    var inspect: Api.ImprintAsk = .{ .op = .where, .prompt = &tokens, .raw_prompt = &tokens };
    try t.expect(policy.query(policy.ctx, &inspect, host.host.disk.shared_namespace) == null);
    try t.expect(!host.e.?.pages.?.pool.fits(0));
    const blocked_copies = P.live.?.storage.copies;
    const blocked_writes = P.live.?.storage.writes;
    var rejected_reply: Box = .{};
    try t.expectError(error.Closed, opened.engine.submit(2, &request, .{ .ctx = &rejected_reply, .event = Box.event }));
    var rejected_stream = try L.Stream.init(a, .{ .id = "quarantined", .prompt = &tokens, .max_new = 2, .drafts = false });
    defer rejected_stream.deinit(a);
    try t.expectError(error.Qwen4EngineFailed, host.adapter.acquire(&rejected_stream));
    try t.expectEqual(blocked_copies, P.live.?.storage.copies);
    try t.expectEqual(blocked_writes, P.live.?.storage.writes);
    const pending_saves = P.live.?.storage.pending_copies.items.len;
    if (pending_saves == 0) std.debug.print("snapshot save stage queued no pending checkpoint copies\n", .{});
    try t.expect(pending_saves > 0);
    const store = &host.adapter.prefix.?.store;
    try t.expect(store.tree.snaps > 0);
    store.limit(.{ .pages = store.limits.pages, .snaps = 0 }); // evict while failed snapshot copies are still queued
    if (store.tree.snaps != 0 or host.host.load.pool.?.snapshot_pages != 0)
        std.debug.print("snapshot save eviction: snaps={d} charged_pages={?d}\n", .{ store.tree.snaps, host.host.load.pool.?.snapshot_pages });
    try t.expectEqual(@as(usize, 0), store.tree.snaps);
    try t.expectEqual(@as(?u64, 0), host.host.load.pool.?.snapshot_pages);
    const flushed = try store.flush(0);
    try t.expectEqual(@as(usize, 0), flushed.states);
    try t.expectEqual(@as(?u64, 0), host.host.load.pool.?.snapshot_pages);
    try t.expectEqual(pending_saves, P.live.?.storage.pending_copies.items.len);
    try t.expect(!host.e.?.pages.?.pool.fits(0));

    // The first close cannot prove the queued snapshot copies are done, so it retains the whole owner chain.
    P.live.?.storage.fail_drain = true;
    opened.close(opened.ctx);
    closed = true;
    const recovered_before_drain = H.recover();
    if (recovered_before_drain) std.debug.print("snapshot save recovery unexpectedly succeeded before drain\n", .{});
    try t.expect(!recovered_before_drain);
    try t.expect(host.e.?.pages.?.pool.notify != null);
    try t.expect(host.adapter.prefix.?.store.observer != null);
    try t.expect(host.host.disk.shared != null);
    try t.expect(host.host.share_store != null);
    if (P.freed != 0) std.debug.print("snapshot save owner freed before recovery: count={d}\n", .{P.freed});
    try t.expectEqual(@as(usize, 0), P.freed);
    P.live.?.storage.fail_drain = false;
    const recovered_after_drain = H.recover();
    if (!recovered_after_drain) std.debug.print("snapshot save recovery did not free retained owner\n", .{});
    try t.expect(recovered_after_drain);
    try t.expectEqual(@as(usize, 1), P.freed);
    if (P.live != null) std.debug.print("snapshot save recovery left the platform owner live (freed={d})\n", .{P.freed});
    try t.expect(P.live == null);
}
test "Qwen4 failed asynchronous snapshot restore cannot release or reuse its source pages" {
    var case_fixture = try fixture.Fixture.openWithConfig(@embedFile("fixtures/paged-dense.json"));
    defer case_fixture.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const case_path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{case_fixture.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var problem: @import("config.zig").Problem = .{};
    P.freed = 0;
    const opened = try H.open(a, std.testing.io, .{
        .dir = case_path,
        .model_type = "qwen4",
        .device = 1,
        .context = 768,
        .lanes = 2,
        .lanes_fixed = true,
        .drafts = false,
        .prompt_cache_gib = 0.01,
    }, &problem);
    var closed = false;
    defer {
        if (!closed) opened.close(opened.ctx);
        if (P.live) |live| live.storage.fail_drain = false;
        _ = H.recover();
    }
    const host: *H = @ptrCast(@alignCast(opened.ctx));
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast(i % 29);
    const request: Api.Request = .{ .prompt = &tokens, .max_tokens = 2, .history_len = tokens.len, .drafts = false };
    var first: Box = .{};
    try opened.engine.submit(1, &request, .{ .ctx = &first, .event = Box.event });
    try first.wait();
    try t.expect(host.adapter.prefix.?.store.tree.snaps > 0);

    // The next exact hit queues checkpoint-to-lane copies; its restore fence fails before those copies complete.
    P.live.?.storage.defer_copies = true;
    P.live.?.storage.drains_before_failure = 0;
    var failed_restore: Box = .{};
    const snapshots_before_restore = host.adapter.prefix.?.store.tree.snaps;
    try opened.engine.submit(2, &request, .{ .ctx = &failed_restore, .event = Box.event });
    try failed_restore.waitFailed();
    try t.expect(!host.e.?.healthy());
    try t.expect(host.e.?.pages.?.pool.quarantined.load(.acquire));
    try t.expect(!host.e.?.pages.?.pool.fits(0));
    const snapshots_after_restore = host.adapter.prefix.?.store.tree.snaps;
    try t.expectEqual(snapshots_before_restore, snapshots_after_restore); // retain source metadata and pages until the failed queue drains
    const snapshot_pages = try std.math.divCeil(u64, host.e.?.plan.prefix_snapshot_bytes, @intCast(host.e.?.plan.page_bytes));
    const expected_snapshot_pages: ?u64 = @as(u64, @intCast(snapshots_after_restore)) * snapshot_pages;
    try t.expectEqual(expected_snapshot_pages, host.host.load.pool.?.snapshot_pages);
    const policy = host.host.share_store.?.query_policy.?;
    var inspect: Api.ImprintAsk = .{ .op = .where, .prompt = &tokens, .raw_prompt = &tokens };
    try t.expect(policy.query(policy.ctx, &inspect, host.host.disk.shared_namespace) == null);

    P.live.?.storage.fail_drain = true;
    opened.close(opened.ctx);
    closed = true;
    try t.expect(!H.recover());
    try t.expectEqual(@as(usize, 0), P.freed);
    P.live.?.storage.fail_drain = false;
    try t.expect(H.recover());
    try t.expectEqual(@as(usize, 1), P.freed);
    try t.expect(P.live == null);
}
test "Qwen4 paged prefix cache refuses confidential retention unless the cache is disabled" {
    const pagedPrefixRefusal = @import("native_host_admission.zig").pagedPrefixRefusal;
    try t.expect(pagedPrefixRefusal(false, 1, 60) == null);
    try t.expect(pagedPrefixRefusal(true, 0, 60) == null);
    try t.expectEqualStrings(
        "TF_QWEN4_KV_PAGES prefix caching does not support --confidential-keep-seconds",
        pagedPrefixRefusal(true, 1, 60) orelse return error.ExpectedPagedPrefixRefusal,
    );
}
