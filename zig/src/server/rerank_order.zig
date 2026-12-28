const std = @import("std");

pub const Scored = struct { score: f64, yes: f64, no: f64 };

pub fn sort(scored: []const Scored, order: []usize) void {
    std.debug.assert(scored.len == order.len);
    for (order, 0..) |*o, i| o.* = i;
    if (order.len <= 24) {
        std.sort.insertion(usize, order, scored, struct {
            fn before(s: []const Scored, x: usize, y: usize) bool {
                return s[x].score > s[y].score;
            }
        }.before);
        return;
    }
    for (scored[1..], scored[0 .. scored.len - 1]) |current, previous| {
        if (current.score > previous.score) {
            std.sort.pdq(usize, order, scored, struct {
                fn before(s: []const Scored, x: usize, y: usize) bool {
                    const a = s[x].score;
                    const b = s[y].score;
                    return a > b or (a == b and x < y);
                }
            }.before);
            return;
        }
    }
}

test "rerank order matches stable descending insertion including ties" {
    var rng = std.Random.DefaultPrng.init(0xf1ee7);
    var scores: [513]Scored = undefined;
    for (&scores, 0..) |*entry, i| {
        const s: f64 = @floatFromInt(rng.random().uintLessThan(u8, 16));
        entry.* = .{ .score = if (i % 13 == 0) -0.0 else s / 16.0, .yes = 0, .no = 0 };
    }
    var actual: [scores.len]usize = undefined;
    var expected: [scores.len]usize = undefined;
    for ([_]usize{ 0, 1, 16, 32, 128, scores.len }) |n| {
        const rows: []const Scored = scores[0..n];
        for (expected[0..n], 0..) |*o, i| o.* = i;
        std.sort.insertion(usize, expected[0..n], rows, struct {
            fn before(s: []const Scored, x: usize, y: usize) bool {
                return s[x].score > s[y].score;
            }
        }.before);
        sort(rows, actual[0..n]);
        try std.testing.expectEqualSlices(usize, expected[0..n], actual[0..n]);
    }
}

test "rerank order matches insertion on ranked and ascending batches" {
    var scores: [64]Scored = undefined;
    var actual: [scores.len]usize = undefined;
    var expected: [scores.len]usize = undefined;
    for ([_]bool{ false, true }) |ascending| {
        for (&scores, 0..) |*entry, i| {
            const rank: f64 = @floatFromInt(if (ascending) i / 2 else (scores.len - i) / 2);
            entry.* = .{ .score = rank, .yes = 0, .no = 0 };
        }
        for (&expected, 0..) |*o, i| o.* = i;
        std.sort.insertion(usize, &expected, @as([]const Scored, &scores), struct {
            fn before(s: []const Scored, x: usize, y: usize) bool {
                return s[x].score > s[y].score;
            }
        }.before);
        sort(&scores, &actual);
        try std.testing.expectEqualSlices(usize, &expected, &actual);
    }
}
