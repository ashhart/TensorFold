//! Borrowed prompt-cache lifetime regressions for queued requests.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const queue = @import("lane_cache_queue.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const Snapshot = queue.Snapshot;

test "queued plain borrower protects its lent target-only state through full upgrade" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a, .draft_state = false, .full_extra_bytes = 100 };
    var store = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const target = store.entries.items[0];
    try std.testing.expect(!target.draftable and target.serial != 0);
    const borrowed = store.reborrow(target.serial) orelse return error.MissingTargetBorrow;

    var h: LaneHost = undefined;
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    h.gpa = a;
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    var current: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined };
    var waiting: Job = .{ .host = &h, .id = 2, .request = &plain, .sink = undefined, .entry = borrowed };
    _ = waiting.lending();
    try std.testing.expectEqual(target.serial, waiting.lent.?);
    try std.testing.expect(waiting.lent_pinned);
    try std.testing.expect(waiting.entry == null);
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);

    var snapshot: Snapshot = .{};
    defer snapshot.entries.deinit(a);
    try snapshot.protect(&h, &current, &waiting);
    try std.testing.expectEqual(@as(usize, 1), snapshot.entries.items.len);
    try std.testing.expectEqual(target, @constCast(snapshot.entries.items[0]));
    store.reservation_guard = snapshot.guard();

    f.draft_state = true;
    store.draft_query = true;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const full = store.findFor(&words, &.{}, &.{}, true) orelse return error.MissingFullRepresentation;
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    try std.testing.expect(store.entries.items[0] == target or store.entries.items[1] == target);
    try std.testing.expect(full.draftable);

    store.reservation_guard = null;
    waiting.reborrow();
    try std.testing.expect(waiting.entry == target);
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);
    const release = waiting.entry.?;
    waiting.entry = null;
    store.release(release);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
    try std.testing.expect(store.entries.items[0].draftable);
    try std.testing.expectEqual(store.entries.items[0].bytes, store.held);
}

test "cancelled lent request retires its protected target-only duplicate without reborrowing" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a, .draft_state = false, .full_extra_bytes = 100 };
    var store = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const target = store.entries.items[0];
    target.borrowers = 1;

    var h: LaneHost = .{ .gpa = a, .io = std.testing.io, .core = undefined, .info_ = .{} };
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    var current: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined };
    var waiting: Job = .{ .host = &h, .id = 2, .request = &plain, .sink = undefined, .entry = target };
    _ = waiting.lending();

    var snapshot: Snapshot = .{};
    defer snapshot.entries.deinit(a);
    try snapshot.protect(&h, &current, &waiting);
    try std.testing.expectEqual(@as(usize, 1), snapshot.entries.items.len);
    store.reservation_guard = snapshot.guard();
    f.draft_state = true;
    store.draft_query = true;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const full = store.findFor(&words, &.{}, &.{}, true) orelse return error.MissingFullRepresentation;
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);

    // Cancellation drops this lent hold and retries consolidation under the queue protection it reconstructs.
    store.reservation_guard = null;
    queue.abandonLent(&h, &waiting);
    try std.testing.expect(waiting.lent == null);
    try std.testing.expect(!waiting.lent_pinned);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
    try std.testing.expectEqual(full, store.entries.items[0]);
    try std.testing.expectEqual(full.bytes, store.held);
}

test "cancelling one of two lent requests preserves the serial needed by the other" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a, .draft_state = false, .full_extra_bytes = 100 };
    var store = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const target = store.entries.items[0];
    target.borrowers = 2;

    var h: LaneHost = .{ .gpa = a, .io = std.testing.io, .core = undefined, .info_ = .{} };
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    defer h.queued.deinit(a);
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    var cancelled: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined, .entry = target };
    var survivor: Job = .{ .host = &h, .id = 2, .request = &plain, .sink = undefined, .entry = target };
    _ = cancelled.lending();
    _ = survivor.lending();
    const serial = target.serial;
    try h.queued.append(a, &cancelled);
    try h.queued.append(a, &survivor);

    var publishing: Job = .{ .host = &h, .id = 3, .request = &plain, .sink = undefined };
    var guard: Snapshot = .{};
    defer guard.entries.deinit(a);
    try guard.protect(&h, &publishing, &cancelled);
    try guard.protect(&h, &publishing, &survivor);
    store.reservation_guard = guard.guard();
    f.draft_state = true;
    store.draft_query = true;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const full = store.findFor(&words, &.{}, &.{}, true) orelse return error.MissingFullRepresentation;
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    store.reservation_guard = null;

    // Request one leaves the queue; request two still names the serial when cleanup is retried.
    try std.testing.expectEqual(&cancelled, h.queued.orderedRemove(0));
    queue.abandonLent(&h, &cancelled);
    try std.testing.expect(cancelled.lent == null);
    try std.testing.expect(!cancelled.lent_pinned);
    try std.testing.expectEqual(serial, survivor.lent.?);
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    try std.testing.expect(store.entries.items[0] == target or store.entries.items[1] == target);

    survivor.reborrow();
    try std.testing.expectEqual(target, survivor.entry.?);
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);
    const borrowed = survivor.entry.?;
    survivor.entry = null;
    store.release(borrowed);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
    try std.testing.expect(store.entries.items[0].draftable);
    try std.testing.expectEqual(full.bytes, store.held);
}

test "ordinary release preserves a checkpoint still lent to another request" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a, .draft_state = false, .full_extra_bytes = 100 };
    var store = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const target = store.entries.items[0];
    const lent_entry = store.reborrow(target.serial) orelse return error.MissingLentBorrow;
    const ordinary_entry = store.reborrow(target.serial) orelse return error.MissingOrdinaryBorrow;
    try std.testing.expectEqual(@as(u32, 2), target.borrowers);

    var h: LaneHost = .{ .gpa = a, .io = std.testing.io, .core = undefined, .info_ = .{} };
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    var waiting: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined, .entry = lent_entry };
    var ordinary: Job = .{ .host = &h, .id = 2, .request = &plain, .sink = undefined, .entry = ordinary_entry };
    _ = waiting.lending();
    try std.testing.expect(waiting.lent_pinned);

    f.draft_state = true;
    store.draft_query = true;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const full = store.findFor(&words, &.{}, &.{}, true) orelse return error.MissingFullRepresentation;
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    store.draft_query = false;

    // This is the production release path for a failed or unstarted restore.
    ordinary.reported();
    try std.testing.expect(ordinary.entry == null);
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);

    waiting.reborrow();
    try std.testing.expectEqual(target, waiting.entry.?);
    try std.testing.expect(!waiting.lent_pinned);
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);
    const release = waiting.entry.?;
    waiting.entry = null;
    store.release(release);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
    try std.testing.expectEqual(full, store.entries.items[0]);
}

test "feature-off lent cancellation skips queue snapshot construction" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    try std.testing.expect(!store.representationAware());
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const target = store.entries.items[0];
    const borrowed = store.reborrow(target.serial) orelse return error.MissingTargetBorrow;

    var h: LaneHost = .{ .gpa = a, .io = std.testing.io, .core = undefined, .info_ = .{} };
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    var waiting: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined, .entry = borrowed };
    _ = waiting.lending();
    try std.testing.expectEqual(@as(u32, 0), target.borrowers);
    try std.testing.expect(!waiting.lent_pinned);

    queue.fail_snapshots = 1;
    defer queue.fail_snapshots = 0;
    queue.abandonLent(&h, &waiting);
    try std.testing.expectEqual(@as(u32, 1), queue.fail_snapshots);
    try std.testing.expect(waiting.lent == null);
    try std.testing.expect(!waiting.lent_pinned);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
}

test "expired checkpoint is reclaimed after its final lent borrower is cancelled" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a, .draft_state = false };
    var store = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const target = store.entries.items[0];
    const first_borrow = store.reborrow(target.serial) orelse return error.MissingFirstBorrow;
    const second_borrow = store.reborrow(target.serial) orelse return error.MissingSecondBorrow;

    var h: LaneHost = .{ .gpa = a, .io = std.testing.io, .core = undefined, .info_ = .{} };
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    defer h.queued.deinit(a);
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    var first: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined, .entry = first_borrow };
    var second: Job = .{ .host = &h, .id = 2, .request = &plain, .sink = undefined, .entry = second_borrow };
    _ = first.lending();
    _ = second.lending();
    try std.testing.expectEqual(@as(u32, 2), target.borrowers);
    try h.queued.append(a, &first);
    try h.queued.append(a, &second);

    store.expired(target.saved);
    try std.testing.expect(target.expired);
    try std.testing.expectEqual(&first, h.queued.orderedRemove(0));
    first.reborrow();
    defer if (first.marks.len > 0) a.free(first.marks);
    try std.testing.expect(first.lent == null and !first.lent_pinned);
    try std.testing.expect(first.entry == null); // the fresh lookup falls back because the lent entry expired
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);

    try std.testing.expectEqual(&second, h.queued.orderedRemove(0));
    queue.abandonLent(&h, &second);
    try std.testing.expect(first.lent == null and second.lent == null);
    try std.testing.expect(!first.lent_pinned and !second.lent_pinned);
    try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
    try std.testing.expectEqual(@as(u64, 0), store.held);
    try std.testing.expectEqual(@as(usize, 0), f.live);
}

test "lent cancellation keeps a duplicate when queue guard allocation fails" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a, .draft_state = false, .full_extra_bytes = 100 };
    var store = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const target = store.entries.items[0];
    const borrowed = store.reborrow(target.serial) orelse return error.MissingTargetBorrow;

    var h: LaneHost = .{ .gpa = a, .io = std.testing.io, .core = undefined, .info_ = .{} };
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    var waiting: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined, .entry = borrowed };
    _ = waiting.lending();
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);

    f.draft_state = true;
    store.draft_query = true;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const full = store.findFor(&words, &.{}, &.{}, true) orelse return error.MissingFullRepresentation;
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);

    queue.fail_snapshots = 1;
    defer queue.fail_snapshots = 0;
    queue.abandonLent(&h, &waiting);
    try std.testing.expectEqual(@as(u32, 0), queue.fail_snapshots);
    try std.testing.expect(waiting.lent == null and !waiting.lent_pinned);
    try std.testing.expectEqual(@as(u32, 0), target.borrowers);
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    try std.testing.expect(store.entries.items[0] == target or store.entries.items[1] == target);
    try std.testing.expect(store.entries.items[0] == full or store.entries.items[1] == full);
    try std.testing.expectEqual(target.bytes + full.bytes, store.held);
}

test "retry after a lent admission performs an independent cache lookup" {
    const Fake = @import("prompt_cache_fake.zig").Fake;
    const api = @import("engine_api.zig");
    const a = std.testing.allocator;
    var f: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    const words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(store.keepBorn(&words, @intCast(words.len), 4, null, &.{}, &.{}));
    const target = store.entries.items[0];
    const borrowed = store.reborrow(target.serial) orelse return error.MissingTargetBorrow;

    var h: LaneHost = .{ .gpa = a, .io = std.testing.io, .core = undefined, .info_ = .{} };
    h.cache = &store;
    h.frame_key = null;
    h.decoded_rows = false;
    const plain: api.Request = .{ .prompt = &words, .max_tokens = 1, .drafts = false };
    var retry: Job = .{ .host = &h, .id = 1, .request = &plain, .sink = undefined, .started = true, .entry = borrowed };
    _ = retry.lending();
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);

    // The memory-retry path reports the previous admission, abandons its lent hold, then looks up anew.
    retry.reported();
    queue.abandonLent(&h, &retry);
    try std.testing.expect(retry.lent == null and !retry.lent_pinned);
    try std.testing.expectEqual(@as(u32, 0), target.borrowers);

    const fresh = try store.lookup(a, &words, 4, &.{}, &.{}, &.{});
    defer if (fresh.marks.len > 0) a.free(fresh.marks);
    const fresh_entry = fresh.entry orelse return error.MissingFreshLookup;
    try std.testing.expectEqual(target, fresh_entry);
    try std.testing.expectEqual(@as(u32, 1), target.borrowers);
    store.release(fresh_entry);
    try std.testing.expectEqual(@as(u32, 0), target.borrowers);
}
