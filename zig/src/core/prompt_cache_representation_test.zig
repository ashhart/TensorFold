//! Request-representation compatibility, deduplication and reservation regressions.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Store = pc.Store;
const policy = @import("prompt_cache_policy.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;

fn noNeededEntry(_: *anyopaque, _: *const pc.Entry) bool {
    return false;
}

test "a drafting lookup skips target-only snapshots before cache admission" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa, .draft_state = false };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const plan = try s.begin(a, &prompt, 6, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{6}, plan.marks);
    _ = f.pass(&s, &prompt, plan);

    const drafted = try s.lookupUserFrame(a, &prompt, @intCast(prompt.len), 6, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, true);
    try std.testing.expect(drafted.entry == null);
    try std.testing.expectEqual(@as(u32, 0), drafted.why.resumed);
    try std.testing.expectEqual(@import("lanes").why.Reason.incompatible, drafted.why.reason);
    try std.testing.expectEqual(@import("prompt_cache_miss.zig").Reason.incompatible, drafted.miss.?.reason);

    const plain = try s.lookupUserFrame(a, &prompt, @intCast(prompt.len), 6, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, false);
    try std.testing.expectEqual(@as(u32, 6), plain.entry.?.at);
    s.release(plain.entry.?);
}

test "a drafting lookup resumes from the nearest retained drafter checkpoint" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    f.at = 4;
    try std.testing.expect(s.keep(&prompt, 4, null, &.{}, &.{}));
    f.at = 6;
    f.draft_state = false;
    try std.testing.expect(s.keep(&prompt, 6, null, &.{}, &.{}));

    const drafted = try s.lookupUserFrame(a, &prompt, @intCast(prompt.len), 6, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, true);
    try std.testing.expectEqual(@as(u32, 4), drafted.entry.?.at);
    s.release(drafted.entry.?);

    const plain = try s.lookupUserFrame(a, &prompt, @intCast(prompt.len), 6, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, false);
    try std.testing.expectEqual(@as(u32, 6), plain.entry.?.at);
    s.release(plain.entry.?);
}

test "a drafted keep adds a full representation beside a borrowed target-only duplicate" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa, .draft_state = false };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(s.keep(&prompt, 4, null, &.{}, &.{}));
    const plain = try s.lookupUserFrame(a, &prompt, @intCast(prompt.len), 4, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, false);
    try std.testing.expect(plain.entry != null and !plain.entry.?.draftable);
    try std.testing.expectEqual(@as(u32, 1), plain.entry.?.borrowers);

    f.draft_state = true;
    s.draft_query = true;
    try std.testing.expect(s.keep(&prompt, 4, null, &.{}, &.{}));
    const full = s.findFor(&prompt, &.{}, &.{}, true) orelse return error.MissingFullRepresentation;
    try std.testing.expect(full.draftable);
    try std.testing.expectEqual(@as(usize, 2), s.entries.items.len);
    try std.testing.expectEqual(@as(u32, 1), plain.entry.?.borrowers);
    try std.testing.expect(s.findFor(&prompt, &.{}, &.{}, false) == plain.entry.?);
    const old_bytes = plain.entry.?.bytes;
    const full_bytes = full.bytes;
    s.release(plain.entry.?);
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
    try std.testing.expectEqual(full_bytes, s.held);
    try std.testing.expectEqual(@as(usize, 1), f.live);
    try std.testing.expect(old_bytes > 0);
}

test "a full representation immediately retires an unborrowed target-only duplicate" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa, .draft_state = false };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(s.keep(&prompt, 4, null, &.{}, &.{}));
    const target_only = s.entries.items[0];
    target_only.shared = true;
    target_only.branched = true;
    target_only.rewind = true;
    target_only.intermediate = true;
    target_only.image_noted = true;
    target_only.born = 99;
    target_only.used = 99;
    target_only.resume_credit = 3;
    target_only.seen.created_ms = 100;
    target_only.seen.last_ms = std.math.maxInt(i64);
    target_only.seen.hits = 3;
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);

    f.draft_state = true;
    s.draft_query = true;
    try std.testing.expect(s.keep(&prompt, 4, null, &.{}, &.{}));
    const full = s.findFor(&prompt, &.{}, &.{}, true) orelse return error.MissingFullRepresentation;
    try std.testing.expect(full.draftable);
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
    try std.testing.expectEqual(@as(usize, 1), f.live);
    try std.testing.expectEqual(full.bytes, s.held);
    try std.testing.expect(full.shared and full.branched and full.rewind and full.intermediate and full.image_noted);
    try std.testing.expectEqual(@as(u32, @intCast(prompt.len)), full.born); // ext links retain their insertion-time generation
    try std.testing.expectEqual(@as(u64, 99), full.used);
    try std.testing.expectEqual(@as(u2, 3), full.resume_credit);
    try std.testing.expectEqual(@as(i64, 100), full.seen.created_ms);
    try std.testing.expectEqual(std.math.maxInt(i64), full.seen.last_ms);
    try std.testing.expectEqual(@as(u64, 3), full.seen.hits);
}

test "consolidating a later target-only duplicate preserves full-snapshot descendant links" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa, .draft_state = false, .full_extra_bytes = 100 };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };

    f.at = 4;
    try std.testing.expect(s.keepBorn(&prompt, 12, 4, null, &.{}, &.{}));
    const target_only = s.entries.items[0];
    target_only.borrowers = 1;

    f.draft_state = true;
    s.draft_query = true;
    try std.testing.expect(s.keepBorn(&prompt, 8, 4, null, &.{}, &.{}));
    const full = s.findFor(&prompt, &.{}, &.{}, true) orelse return error.MissingFullRepresentation;
    try std.testing.expectEqual(@as(u32, 8), full.born);

    f.at = 8;
    try std.testing.expect(s.keepBorn(&prompt, 10, 8, null, &.{}, &.{}));
    const descendant = for (s.entries.items) |e| {
        if (e.at == 8) break e;
    } else return error.MissingDescendant;
    try std.testing.expectEqual(@as(usize, 1), full.ext.items.len);
    try std.testing.expectEqual(descendant, full.ext.items[0]);
    try std.testing.expect(policy.extended(&s, full));
    try std.testing.expect(policy.extendedScan(&s, full));

    s.release(target_only);
    try std.testing.expectEqual(@as(u32, 8), full.born);
    try std.testing.expectEqual(@as(usize, 1), full.ext.items.len);
    try std.testing.expect(policy.extended(&s, full));
    try std.testing.expectEqual(policy.extendedScan(&s, full), policy.extended(&s, full));
}

test "prospective redundancy requires equal or greater resume position" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var old: pc.Entry = .{ .tokens = @constCast(prompt[0..5]), .at = 4, .saved = undefined, .bytes = 1, .born = 5, .used = 1, .last = @constCast(prompt[0..]) };
    try std.testing.expect(!policy.redundantAt(&s, &old, &prompt, 10, 2, true));
    try std.testing.expect(policy.redundantAt(&s, &old, &prompt, 10, 4, true));
    try std.testing.expect(!policy.redundantAt(&s, &old, &prompt, 10, null, true));
}

test "a later target-only conversation still marks a full checkpoint as branched" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa, .draft_state = true };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    f.at = 4;
    try std.testing.expect(s.keepBorn(&prompt, 6, 4, null, &.{}, &.{}));
    const full = s.entries.items[0];
    f.at = 8;
    f.draft_state = false;
    try std.testing.expect(s.keepBorn(&prompt, 10, 8, null, &.{}, &.{}));
    try std.testing.expect(!policy.extended(&s, full));
    try std.testing.expect(policy.continuedLater(&s, full));
}

test "a constrained reservation assigns zero bytes and slots to a target-only omitted drafter mark" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa, .draft_state = false };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 104);
    defer s.deinit();
    s.most = 1;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(s.keepBorn(&prompt, @intCast(prompt.len), 4, null, &.{}, &.{}));
    try std.testing.expectEqual(@as(u64, 104), s.held);
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);

    var promise: @import("prompt_cache_reserve.zig").Room = .{};
    s.reservation_guard = .{ .ctx = &f, .needed = noNeededEntry, .exact = true, .promise = &promise };
    defer s.reservation_guard = null;
    const drafted = try s.lookupUserFrame(gpa, &prompt, @intCast(prompt.len), 4, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, true);
    defer gpa.free(drafted.marks);
    try std.testing.expect(drafted.entry == null); // target-only states are not drafted restore points
    try std.testing.expect(!s.entries.items[0].draftable); // the planned mark itself is target-only by policy
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
    try std.testing.expectEqual(@as(u64, 104), s.held);
    try std.testing.expectEqual(@as(u64, 0), promise.bytes);
    try std.testing.expectEqual(@as(usize, 0), promise.slots);
    try std.testing.expectEqual(@as(u64, 0), s.counts.evicted);
    s.reservation_guard = null;
}

test "legacy full-policy families ignore dormant representation callbacks" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa, .draft_state = false };
    var vtable = f.draftAwareSnapshots().vtable.*;
    vtable.representation_aware = null;
    var s = Store.init(gpa, .{ .ptr = &f, .vtable = &vtable }, .{ .lookahead = 1, .min_prompt = 0 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(s.keep(&prompt, 4, null, &.{}, &.{}));
    const old = s.entries.items[0];
    try std.testing.expect(old.draftable); // legacy full policy exposes no representation split
    try std.testing.expect(s.draftableAt(4, true));
    try std.testing.expect(s.findFor(&prompt, &.{}, &.{}, true) == old);
    s.draft_query = true;
    f.draft_state = true;
    try std.testing.expect(s.keep(&prompt, 4, null, &.{}, &.{}));
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
    try std.testing.expectEqual(@as(usize, 1), f.live);
}

test "prompt lookups assign request generations for persistent write cadence" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0 }, 1 << 20);
    defer s.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = [_]u32{ 1, 2, 3, 4 };
    const first = try s.lookupUserFrame(a, &prompt, 4, 4, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, false);
    try std.testing.expectEqual(@as(u64, 1), s.next_request);
    try std.testing.expectEqual(@as(u64, 1), s.request_gen);
    a.free(first.marks);
    const second = try s.lookupUserFrame(a, &prompt, 4, 4, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, false);
    try std.testing.expectEqual(@as(u64, 2), s.next_request);
    try std.testing.expectEqual(@as(u64, 2), s.request_gen);
    a.free(second.marks);
    s.clear();
    try std.testing.expectEqual(@as(u64, 0), s.request_gen);
}

test "a full upgrade reserves its additional bytes without evicting a borrowed target-only entry" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa, .draft_state = false, .full_extra_bytes = 100 };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 250);
    defer s.deinit();
    s.most = 4;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    f.at = 4;
    try std.testing.expect(s.keep(&prompt, 4, null, &.{}, &.{}));
    const plain = try s.lookupUserFrame(a, &prompt, @intCast(prompt.len), 4, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, false);
    try std.testing.expect(plain.entry != null and !plain.entry.?.draftable);
    const charged = s.held;
    try std.testing.expectEqual(@as(u64, 104), charged);

    f.at = 4;
    f.draft_state = true;
    const drafted = try s.lookupUserFrame(a, &prompt, @intCast(prompt.len), 4, 0, 0, &.{}, &.{}, &.{}, &.{}, 0, true);
    try std.testing.expect(drafted.entry == null);
    s.draft_query = true;
    try std.testing.expectEqual(charged, s.held);
    try std.testing.expect(!s.keepBorn(&prompt, @intCast(prompt.len), 4, null, &.{}, &.{}));
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
    try std.testing.expect(s.entries.items[0] == plain.entry.?);
    try std.testing.expectEqual(@as(u32, 1), plain.entry.?.borrowers);
    s.release(plain.entry.?);
}

test "target-only continuations do not make a full drafter checkpoint redundant" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.draftAwareSnapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    f.at = 4;
    s.draft_query = true;
    f.draft_state = true;
    try std.testing.expect(s.keepBorn(&prompt, 4, 4, null, &.{}, &.{}));
    const full = s.entries.items[0];
    f.at = 8;
    f.draft_state = false;
    try std.testing.expect(s.keepBorn(&prompt, 8, 8, null, &.{}, &.{}));
    try std.testing.expect(!@import("prompt_cache_policy.zig").extended(&s, full));
    try std.testing.expect(!@import("prompt_cache_policy.zig").redundant(&s, full, &prompt, 8));
}
