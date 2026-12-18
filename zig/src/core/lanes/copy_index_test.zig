//! The copy index against a brute-force scan of the history at every step, its caps, memory and skip bar.
const std = @import("std");
const ci = @import("copy_index.zig");

const t = std.testing;
const Params = ci.Params;
const Match = ci.Match;

/// The definition, scanned directly: the newest `chain` earlier ends sharing the anchor, longest backward match.
fn oracle(h: []const u32, p: Params, max: u32) ?Match {
    if (!p.enabled or max == 0 or h.len < p.anchor) return null;
    const n = h.len;
    var best: ?Match = null;
    var seen: u32 = 0;
    var e = n - 1;
    while (e >= p.anchor and seen < p.chain) : (e -= 1) {
        if (!std.mem.eql(u32, h[e - p.anchor .. e], h[n - p.anchor ..])) continue;
        seen += 1;
        var l: usize = 0;
        while (l < p.max_match and l < e and h[e - 1 - l] == h[n - 1 - l]) l += 1;
        if (best == null or l > best.?.len) best = .{ .end = @intCast(e), .len = @intCast(l), .count = 0 };
    }
    var m = best orelse return null;
    if (m.len < p.min_match) return null;
    m.count = @intCast(@min(n - m.end, max));
    return m;
}

fn on(p: Params) Params {
    var q = p;
    q.enabled = true;
    return q;
}

test "copy index: equals the brute-force scan at every step" {
    const shapes = [_]Params{
        on(.{ .anchor = 2, .min_match = 2, .max_match = 8, .chain = 1, .capacity = 400 }),
        on(.{ .anchor = 2, .min_match = 3, .max_match = 5, .chain = 3, .capacity = 400 }),
        on(.{ .anchor = 3, .min_match = 4, .max_match = 64, .chain = 64, .capacity = 400 }),
        on(.{ .anchor = 4, .min_match = 6, .max_match = 16, .chain = 16, .capacity = 400 }),
        on(.{ .anchor = 2, .min_match = 2, .max_match = 400, .chain = 400, .capacity = 400 }),
    };
    var steps: usize = 0;
    for (shapes, 0..) |p, si| for ([_]u32{ 2, 3, 5, 40 }) |alphabet| for (0..6) |seed| {
        var c = try ci.CopyIndex.init(t.allocator, p);
        defer c.deinit();
        var r = std.Random.DefaultPrng.init(seed * 977 + alphabet * 31 + si);
        for (0..p.capacity) |_| {
            try c.append(r.random().uintLessThan(u32, alphabet));
            for ([_]u32{ 1, 4, 16, 1000 }) |max| {
                const got = c.propose(max);
                try t.expectEqual(oracle(c.history(), p, max), got);
                if (got) |m| try t.expectEqualSlices(u32, c.history()[m.end..][0..m.count], c.copy(m));
                steps += 1;
            }
        }
    };
    try t.expectEqual(@as(usize, 5 * 4 * 6 * 400 * 4), steps);
}

test "copy index: the newest equal match wins and a longer older one beats a newer shorter one" {
    const p = on(.{ .anchor = 2, .min_match = 2, .max_match = 16, .capacity = 64 });
    var c = try ci.CopyIndex.init(t.allocator, p);
    defer c.deinit();
    // 7 8 9 | 1 8 9 | 7 8 9 : ends 3 and 9 match "8 9", end 3 also "7 8 9", the end of the history
    try c.extend(&.{ 7, 8, 9, 50, 1, 8, 9, 51, 3, 8, 9, 52, 7, 8, 9 });
    try t.expectEqual(Match{ .end = 3, .len = 3, .count = 4 }, c.propose(4).?);
    var d = try ci.CopyIndex.init(t.allocator, p);
    defer d.deinit();
    try d.extend(&.{ 1, 8, 9, 50, 2, 8, 9, 51, 3, 8, 9 });
    try t.expectEqual(Match{ .end = 7, .len = 2, .count = 4 }, d.propose(9).?);
}

test "copy index: matches stop at the first difference, the cap and the history's start" {
    const p = on(.{ .anchor = 2, .min_match = 2, .max_match = 5, .capacity = 64 });
    var c = try ci.CopyIndex.init(t.allocator, p);
    defer c.deinit();
    try c.extend(&.{ 4, 1, 2, 3, 6, 9, 1, 2, 3 });
    try t.expectEqual(Match{ .end = 4, .len = 3, .count = 5 }, c.propose(8).?);
    try t.expectEqualSlices(u32, &.{ 6, 9, 1, 2, 3 }, c.copy(c.propose(8).?));
    var d = try ci.CopyIndex.init(t.allocator, p);
    defer d.deinit();
    try d.extend(&.{ 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7 });
    try t.expectEqual(@as(u32, 5), d.propose(3).?.len);
    try t.expectEqual(@as(u32, 3), d.propose(3).?.count);
    var e = try ci.CopyIndex.init(t.allocator, on(.{ .anchor = 2, .min_match = 2, .max_match = 64, .capacity = 64 }));
    defer e.deinit();
    try e.extend(&.{ 5, 5, 5, 5 });
    try t.expectEqual(Match{ .end = 3, .len = 3, .count = 1 }, e.propose(8).?);
    try e.append(6);
    try t.expectEqual(@as(?Match, null), e.propose(8));
}

test "copy index: off by default, it proposes nothing and never skips" {
    try t.expect(!(Params{}).enabled and (Params{}).skip_match == 0);
    var c = try ci.CopyIndex.init(t.allocator, .{ .capacity = 64 });
    defer c.deinit();
    try c.extend(&.{ 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7 });
    try t.expectEqual(@as(?Match, null), c.propose(8));
    try t.expect(!c.skips(.{ .end = 7, .len = 7, .count = 7 }, 7));
    try t.expect(oracle(c.history(), .{}, 8) == null and oracle(c.history(), on(.{}), 8) != null);
}

test "copy index: memory is fixed at init, a full index refuses and keeps its state" {
    const p = on(.{ .anchor = 2, .min_match = 2, .capacity = 300 });
    var counting = std.testing.FailingAllocator.init(t.allocator, .{});
    var probe = try ci.CopyIndex.init(counting.allocator(), p);
    const at_init = counting.allocated_bytes;
    probe.deinit();
    try t.expectEqual(ci.CopyIndex.bytes(p), at_init);
    try t.expectEqual(@as(u64, 4 * (600 + 1 + 1024)), ci.CopyIndex.bytes(p));
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 3 });
    var c = try ci.CopyIndex.init(failing.allocator(), p);
    defer c.deinit();
    var r = std.Random.DefaultPrng.init(5);
    for (0..299) |_| try c.append(r.random().uintLessThan(u32, 3));
    try t.expectError(error.CapacityExceeded, c.extend(&.{ 1, 2 }));
    try t.expectEqual(@as(u32, 299), c.len);
    try c.append(1);
    const before = c.propose(8);
    try t.expectError(error.CapacityExceeded, c.append(2));
    try t.expectError(error.CapacityExceeded, c.extend(&.{2}));
    try t.expectEqual(@as(u32, 300), c.len);
    try t.expectEqual(before, c.propose(8));
    try t.expectEqual(oracle(c.history(), p, 8), before);
    try t.expectEqual(@as(usize, 3), failing.alloc_index);
}

test "copy index: refuses params it cannot honor and fails cleanly at every allocation" {
    const bad = [_]Params{
        .{ .anchor = 1, .min_match = 1 },
        .{ .anchor = 17, .min_match = 17, .max_match = 64 },
        .{ .anchor = 4, .min_match = 3 },
        .{ .min_match = 8, .max_match = 7 },
        .{ .chain = 0 },
        .{ .capacity = 0 },
        .{ .capacity = (1 << 28) + 1 },
        .{ .skip_match = 5 },
    };
    for (bad) |p| try t.expectError(error.BadParams, ci.CopyIndex.init(t.allocator, p));
    try t.checkAllAllocationFailures(t.allocator, struct {
        fn run(a: std.mem.Allocator) !void {
            var c = try ci.CopyIndex.init(a, on(.{ .capacity = 32 }));
            c.deinit();
        }
    }.run, .{});
}

test "copy index: the skip bar, the copied span and the one-token loop guard" {
    const p = on(.{ .anchor = 2, .min_match = 2, .max_match = 64, .capacity = 128, .skip_match = 10, .skip_span = 6 });
    var c = try ci.CopyIndex.init(t.allocator, p);
    defer c.deinit();
    const body = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    try c.extend(&body);
    try c.append(99);
    try c.extend(body[0..10]);
    const m = c.propose(8).?;
    try t.expectEqual(Match{ .end = 10, .len = 10, .count = 8 }, m);
    try t.expect(c.skips(m, 8));
    try t.expect(!c.skips(m, 0));
    try t.expect(c.skips(.{ .end = 10, .len = 10, .count = 6 }, 8));
    try t.expect(!c.skips(.{ .end = 10, .len = 10, .count = 5 }, 8));
    try t.expect(c.skips(.{ .end = 10, .len = 10, .count = 3 }, 3));
    try t.expect(!c.skips(.{ .end = 10, .len = 9, .count = 8 }, 8));
    var off = p;
    off.skip_match = 0;
    var d = try ci.CopyIndex.init(t.allocator, off);
    defer d.deinit();
    try d.extend(c.history());
    try t.expect(!d.skips(m, 8));
    var loop = try ci.CopyIndex.init(t.allocator, p);
    defer loop.deinit();
    for (0..30) |_| try loop.append(7);
    const lm = loop.propose(8).?;
    try t.expect(lm.len >= 10 and !loop.skips(lm, 8));
    var run = try ci.CopyIndex.init(t.allocator, p);
    defer run.deinit();
    try run.extend(&.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 3, 3, 3, 3, 3, 3, 3, 3, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    const rm = run.propose(8).?;
    try t.expectEqualSlices(u32, &.{ 3, 3, 3, 3, 3, 3, 3, 3 }, run.copy(rm));
    try t.expect(rm.len >= 10 and run.skips(rm, 8));
    var tail = try ci.CopyIndex.init(t.allocator, p);
    defer tail.deinit();
    try tail.extend(&.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9, 9, 9, 9, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    const tm = tail.propose(7).?;
    try t.expectEqualSlices(u32, &.{ 9, 9, 9, 9, 9, 9, 9 }, tail.copy(tm));
    try t.expect(tm.len >= 10 and !tail.skips(tm, 8));
    var ctx = try ci.CopyIndex.init(t.allocator, p);
    defer ctx.deinit();
    const five: [10]u32 = @splat(5);
    try ctx.extend(&([_]u32{ 0, 8 } ++ five ++ [_]u32{ 1, 2, 3, 4, 6, 7, 9, 8 } ++ five));
    const cm = ctx.propose(8).?;
    try t.expectEqual(Match{ .end = 12, .len = 11, .count = 8 }, cm);
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 6, 7, 9, 8 }, ctx.copy(cm));
    try t.expect(!ctx.skips(cm, 8));
}

test "copy index: rejected skip verify backs off exponentially and accepted verify resets immediately" {
    try t.expectError(error.BadParams, ci.CopyIndex.init(t.allocator, on(.{ .skip_backoff_max = 8 })));
    try t.expectError(error.BadParams, ci.CopyIndex.init(t.allocator, on(.{ .skip_backoff_initial = 4, .skip_backoff_max = 2 })));
    const body = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    const off_p = on(.{ .anchor = 2, .min_match = 2, .max_match = 64, .capacity = 128, .skip_match = 10, .skip_span = 6 });
    var no_backoff = try ci.CopyIndex.init(t.allocator, off_p);
    defer no_backoff.deinit();
    try no_backoff.extend(&body);
    try no_backoff.append(99);
    try no_backoff.extend(body[0..10]);
    const m0 = no_backoff.propose(8).?;
    no_backoff.observeSkipVerify(0);
    try t.expect(no_backoff.skips(m0, 8));
    var on_p = off_p;
    on_p.skip_backoff_initial = 2;
    on_p.skip_backoff_max = 6;
    var c = try ci.CopyIndex.init(t.allocator, on_p);
    defer c.deinit();
    try c.extend(&body);
    try c.append(99);
    try c.extend(body[0..10]);
    const m = c.propose(8).?;
    try t.expect(c.skips(m, 8));
    c.observeSkipVerify(0);
    try t.expectEqual(@as(u32, 2), c.skip_cooldown);
    try t.expect(!c.skips(m, 8));
    try t.expectEqual(m, c.propose(8).?);
    c.observeRound();
    try t.expect(!c.skips(m, 8));
    c.observeRound();
    try t.expect(c.skips(m, 8));
    c.observeSkipVerify(0);
    try t.expectEqual(@as(u32, 4), c.skip_cooldown);
    for (0..4) |_| c.observeRound();
    try t.expect(c.skips(m, 8));
    c.observeSkipVerify(0);
    try t.expectEqual(@as(u32, 6), c.skip_cooldown);
    c.observeSkipVerify(1);
    try t.expectEqual(@as(u32, 0), c.skip_cooldown);
    try t.expectEqual(@as(u32, 0), c.skip_wait);
    try t.expect(c.skips(m, 8));
    c.observeSkipVerify(0);
    try t.expectEqual(@as(u32, 2), c.skip_cooldown);
}
