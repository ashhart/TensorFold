//! A re-sent document with a new question: a miss learns its fork, and the next question resumes it.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const fake = @import("prompt_cache_test.zig");
const Fake = fake.Fake;
const fresh = fake.fresh;
const Store = pc.Store;

const sys = [_]u32{ 1, 2, 3, 4 };
const doc = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 };
const q1 = [_]u32{ 91, 92 };
const q2 = [_]u32{ 93, 94 };
const q3 = [_]u32{ 95, 96 };
const tail = [_]u32{ 70, 71 }; // the template's generation prompt after the user message
const p1 = sys ++ doc ++ q1 ++ tail;
const p2 = sys ++ doc ++ q2 ++ tail;
const p3 = sys ++ doc ++ q3 ++ tail;
const history = sys.len + doc.len + q1.len; // the end of the user message: 22
const fork = sys.len + doc.len; // where the questions part: 20

test "a re-sent document learns its fork on a miss, and the next question resumes it" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    // The question sits 3 tokens before the history's mark, nearer than min_gap: the fork keeps anyway.
    var s = Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .fork = true }, 1 << 20);
    defer s.deinit();

    var p = try s.begin(a, &p1, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 0), p.from);
    try std.testing.expectEqualSlices(u32, &.{history}, p.marks);
    try std.testing.expectEqual(fresh(&p1), f.pass(&s, &p1, p));

    // Still a miss (nothing is kept at the fork yet), and the pass keeps the state the next question resumes.
    p = try s.begin(a, &p2, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 0), p.from);
    try std.testing.expectEqualSlices(u32, &.{ fork - 1, history }, p.marks);
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));

    p = try s.begin(a, &p3, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, fork - 1), p.from);
    try std.testing.expectEqual(fresh(&p3), f.pass(&s, &p3, p));
    try std.testing.expectEqual(@as(u64, 1), s.counts.hits);
}

test "two salts sharing a prefix each fork only from their own kept prompts" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .fork = true }, 1 << 20);
    defer s.deinit();

    // Salt 7's pass keeps the document's state; salt 8 cannot see it, so its fork stays empty.
    s.salt = 7;
    var p = try s.begin(a, &p1, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{history}, p.marks);
    try std.testing.expectEqual(fresh(&p1), f.pass(&s, &p1, p));

    s.salt = 8;
    p = try s.begin(a, &p2, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 0), p.from);
    try std.testing.expectEqualSlices(u32, &.{history}, p.marks); // no fork mark: the kept prompt is another salt's
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));

    // Salt 7 still learns its fork from its own kept prompt and its next question resumes it.
    s.salt = 7;
    p = try s.begin(a, &p2, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ fork - 1, history }, p.marks);
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));
    p = try s.begin(a, &p3, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, fork - 1), p.from);
    try std.testing.expectEqual(fresh(&p3), f.pass(&s, &p3, p));
    try std.testing.expectEqual(@as(u64, 1), s.counts.hits);
}

test "without the fork rule a re-sent document keeps no state to resume" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer s.deinit();

    var p = try s.begin(a, &p1, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(fresh(&p1), f.pass(&s, &p1, p));
    p = try s.begin(a, &p2, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{history}, p.marks);
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));
    p = try s.begin(a, &p3, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 0), p.from);
    try std.testing.expectEqual(@as(u64, 0), s.counts.hits);
}

test "a follow-up that resumes the rewind state keeps its fork, near the history as it is" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .fork = true }, 1 << 20);
    defer s.deinit();
    const rewind = sys.len; // the start of the latest user message, as server/prompt.zig names it

    var p = try s.beginRewind(a, &p1, history, rewind, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ rewind - 1, history }, p.marks);
    try std.testing.expectEqual(fresh(&p1), f.pass(&s, &p1, p));

    // It resumes the rewind state and parts at the question: that fork keeps, though 3 tokens from the history.
    p = try s.beginRewind(a, &p2, history, rewind, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, rewind - 1), p.from);
    try std.testing.expectEqualSlices(u32, &.{ fork - 1, history }, p.marks);
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));

    p = try s.beginRewind(a, &p3, history, rewind, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, fork - 1), p.from);
    try std.testing.expectEqual(fresh(&p3), f.pass(&s, &p3, p));
}

test "a planned family keeps the fork on its grid, however near the history's mark" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .planned = true, .grid = 4, .min_prompt = 0, .fork = true }, 1 << 20);
    defer s.deinit();

    var p = try s.begin(a, &p1, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{20}, p.marks); // the history's 22 on the grid, keyed with the question's token
    try std.testing.expectEqual(fresh(&p1), f.pass(&s, &p1, p));

    // The fork's 19 snaps to 16, 4 from the history's 20 and nearer than min_gap: compared snapped, it keeps.
    p = try s.begin(a, &p2, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 0), p.from);
    try std.testing.expectEqualSlices(u32, &.{ 16, 20 }, p.marks);
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));

    p = try s.begin(a, &p3, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 16), p.from);
    try std.testing.expectEqual(fresh(&p3), f.pass(&s, &p3, p));
}

test "a miss keeps no fork where the prompts part before half the history, or share nothing" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .fork = true }, 1 << 20);
    defer s.deinit();
    _ = f.pass(&s, &p1, try s.begin(a, &p1, history, &.{}, &.{}, null, &.{}));

    const early = sys[0..2].* ++ [_]u32{ 8, 8 } ++ doc ++ q1 ++ tail; // parts at 2, under half the history
    const other: [p1.len]u32 = @splat(7); // shares no token
    for ([_][]const u32{ &early, &other }) |prompt| {
        const p = try s.begin(a, prompt, history, &.{}, &.{}, null, &.{});
        try std.testing.expectEqual(@as(u32, 0), p.from);
        try std.testing.expectEqualSlices(u32, &.{history}, p.marks);
        try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    }
}

fn idleGuard(_: *anyopaque, _: *const pc.Entry) bool {
    return false;
}

fn protectFirst(_: *anyopaque, e: *const pc.Entry) bool {
    return e.tokens.len > 0 and e.tokens[0] == 900;
}

test "guarded full cache reserves and keeps fork mark instead of trimming it" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    // Fake bytes = 100 + at: four ~122-byte states fit (~488); budget 500 fills at 4 states.
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .fork = true }, 500);
    defer s.deinit();
    for (0..3) |k| {
        var leaf: [24]u32 = undefined;
        for (&leaf, 0..) |*t, i| t.* = @intCast(200 + k * 50 + i);
        _ = f.pass(&s, &leaf, try s.begin(a, &leaf, 22, &.{}, &.{}, null, &.{}));
    }
    _ = f.pass(&s, &p1, try s.begin(a, &p1, history, &.{}, &.{}, null, &.{}));
    try std.testing.expectEqual(@as(usize, 4), s.entries.items.len);

    // Guarded lookup on a full cache must evict stale leaves for both endpoint and fork, not trim fork.
    s.reservation_guard = .{ .ctx = &f, .needed = idleGuard };
    defer s.reservation_guard = null;
    const p = try s.begin(a, &p2, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ fork, history }, p.marks);
    try std.testing.expectEqual(@as(u64, 0), s.counts.trimmed);
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));

    // Follow-up prompt resumes the kept fork state cleanly.
    const q = try s.begin(a, &p3, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, fork), q.from);
    try std.testing.expectEqual(fresh(&p3), f.pass(&s, &p3, q));
    try std.testing.expect(s.held <= s.budget);
}

test "guarded fork reservation never evicts protected states when only endpoint fits" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    // Budget 350 fits protected (122) + endpoint (122), not protected + endpoint + fork (364).
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .fork = true }, 350);
    defer s.deinit();
    var prot: [24]u32 = undefined;
    for (&prot, 0..) |*t, i| t.* = @intCast(900 + i);
    _ = f.pass(&s, &prot, try s.begin(a, &prot, 22, &.{}, &.{}, null, &.{}));
    _ = f.pass(&s, &p1, try s.begin(a, &p1, history, &.{}, &.{}, null, &.{}));

    s.reservation_guard = .{ .ctx = &f, .needed = protectFirst, .exact = true };
    defer s.reservation_guard = null;
    const l = try s.lookup(a, &p2, history, &.{}, &.{}, &.{});
    defer if (l.entry) |e| s.release(e);
    try std.testing.expectEqualSlices(u32, &.{history}, l.marks);
    try std.testing.expectEqual(@as(u64, 1), s.counts.trimmed);
    try std.testing.expect(s.find(&prot, &.{}, &.{}) != null);
}

test "fork discovers deeper shared entry even when resumed ancestor's last prompt diverged earlier" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .fork = true }, 1 << 20);
    defer s.deinit();

    // Common ancestor at sys.len (4), kept via rewind on p1, then clobbered by sibling branching at 4.
    _ = f.pass(&s, &p1, try s.beginRewind(a, &p1, history, sys.len, &.{}, &.{}, null, &.{}));
    const sibling = sys ++ [_]u32{ 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 70, 71 };
    const ps = try s.beginRewind(a, &sibling, history, sys.len, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, sys.len), ps.from);
    try std.testing.expectEqual(fresh(&sibling), f.pass(&s, &sibling, ps));

    // Now p2 resumes the ancestor (whose e.last is sibling, diverging at 4), yet p1 in the store shares 20 tokens.
    const p = try s.beginRewind(a, &p2, history, sys.len, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, sys.len), p.from);
    try std.testing.expectEqualSlices(u32, &.{ fork, history }, p.marks);
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));

    const q = try s.beginRewind(a, &p3, history, sys.len, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, fork), q.from);
    try std.testing.expectEqual(fresh(&p3), f.pass(&s, &p3, q));
}

test "fork retains long shared prefix past resume even when unique suffix exceeds shared prefix" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .fork = true }, 1 << 20);
    defer s.deinit();

    const shared_len: usize = 1600;
    const base = try a.alloc(u32, shared_len + 200);
    for (base, 0..) |*t, i| t.* = @intCast(1000 + i);
    _ = f.pass(&s, base, try s.begin(a, base, @intCast(base.len - 2), &.{}, &.{}, null, &.{}));

    // Second prompt has the same 1600-token prefix plus a 2400-token suffix (1600 < 3998 / 2).
    const long_p = try a.alloc(u32, shared_len + 2400);
    @memcpy(long_p[0..shared_len], base[0..shared_len]);
    for (long_p[shared_len..], 0..) |*t, i| t.* = @intCast(50_000 + i);
    const p = try s.begin(a, long_p, @intCast(long_p.len - 2), &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ shared_len, @intCast(long_p.len - 2) }, p.marks);
    try std.testing.expectEqual(fresh(long_p), f.pass(&s, long_p, p));

    // Third prompt with another suffix resumes at the 1600-token fork.
    const next_p = try a.alloc(u32, shared_len + 300);
    @memcpy(next_p[0..shared_len], base[0..shared_len]);
    for (next_p[shared_len..], 0..) |*t, i| t.* = @intCast(90_000 + i);
    const q = try s.begin(a, next_p, @intCast(next_p.len - 2), &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, shared_len), q.from);
    try std.testing.expectEqual(fresh(next_p), f.pass(&s, next_p, q));
}

test "newly kept fork state is not superseded by its own request's endpoint ahead of stale leaves" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    // Space for 3 states (~364 bytes): stale leaf + fork (120) + endpoint (122) = 364.
    var s = Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .fork = true }, 420);
    defer s.deinit();

    var stale: [24]u32 = undefined;
    for (&stale, 0..) |*t, i| t.* = @intCast(300 + i);
    _ = f.pass(&s, &stale, try s.begin(a, &stale, 22, &.{}, &.{}, null, &.{}));
    _ = f.pass(&s, &p1, try s.begin(a, &p1, history, &.{}, &.{}, null, &.{}));

    // p2 learns fork=20 and keeps endpoint=22; p1's stale leaf or `stale` goes, not the brand-new fork.
    const p = try s.begin(a, &p2, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ fork, history }, p.marks);
    try std.testing.expectEqual(fresh(&p2), f.pass(&s, &p2, p));

    // An unrelated prompt needs room: must evict an older dead-end leaf, NOT the newly kept fork at 20.
    var other: [24]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = @intCast(600 + i);
    _ = f.pass(&s, &other, try s.begin(a, &other, 22, &.{}, &.{}, null, &.{}));

    const q = try s.begin(a, &p3, history, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, fork), q.from);
    try std.testing.expectEqual(fresh(&p3), f.pass(&s, &p3, q));
}

test {
    _ = @import("prompt_cache_fork.zig");
}
