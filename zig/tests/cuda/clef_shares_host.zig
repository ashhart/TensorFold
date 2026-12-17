//! Clef-2's rank shares of a record's rows (tools/clef2_cuda/shares.h, the library's own C) at every length.
const std = @import("std");

extern fn clef_flash_cut(n: c_int) c_int;
extern fn clef_query_share(n: c_int, rank: c_int, world: c_int, lo: *c_int, hi: *c_int) void;
extern fn clef_token_shard(n: c_int, rank: c_int, world: c_int, shard: *c_int, row: *c_int, rows: *c_int) c_int;

/// The cut before short records were clamped (it returned 32 at n = 17), which every length past 32 still matches.
fn unclamped(n: c_int) c_int {
    const cost = struct {
        fn of(t: c_int) i64 {
            return @min(t * 16, 2048) + 64;
        }
    }.of;
    const tiles = @divFloor(n + 15, 16);
    var total: i64 = 0;
    var t: c_int = 1;
    while (t <= tiles) : (t += 1) total += cost(t);
    var tail: i64 = 0;
    t = tiles;
    while (t > 0 and 2 * (tail + cost(t)) <= total) : (t -= 1) tail += cost(t);
    return t * 16;
}

test "Clef-2 four-rank query cut is a 16-row boundary inside short records, and unchanged past 32 rows" {
    const want = [_][2]c_int{ .{ 1, 0 }, .{ 15, 0 }, .{ 16, 16 }, .{ 17, 16 }, .{ 20, 16 }, .{ 31, 16 }, .{ 32, 32 }, .{ 33, 32 } };
    for (want) |p| try std.testing.expectEqual(p[1], clef_flash_cut(p[0]));
    try std.testing.expectEqual(@as(c_int, 32), unclamped(17));
    var n: c_int = 33;
    while (n <= 8192) : (n += 1) try std.testing.expectEqual(unclamped(n), clef_flash_cut(n));
}

test "Clef-2 query shares cover each KV group's rows once, inside the record, at two and four ranks" {
    var n: c_int = 1;
    while (n <= 8192) : (n += 1) for ([_]c_int{ 2, 4 }) |world| {
        // Each group's non-empty shares, sorted by their first row, must run from row 0 to row n without a gap.
        var spans: [2][2][2]c_int = undefined;
        var count: [2]usize = .{ 0, 0 };
        var r: c_int = 0;
        while (r < world) : (r += 1) {
            var lo: c_int = -1;
            var hi: c_int = -1;
            clef_query_share(n, r, world, &lo, &hi);
            try std.testing.expect(0 <= lo and lo <= hi and hi <= n);
            if (lo == hi) continue;
            try std.testing.expectEqual(@as(c_int, 0), @mod(lo, 16));
            const g: usize = @intCast(@mod(r, 2));
            spans[g][count[g]] = .{ lo, hi };
            count[g] += 1;
        }
        for (&spans, count) |*s, k| {
            if (k == 2 and s[1][0] < s[0][0]) std.mem.swap([2]c_int, &s[0], &s[1]);
            var at: c_int = 0;
            for (s[0..k]) |span| {
                try std.testing.expectEqual(at, span[0]);
                at = span[1];
            }
            try std.testing.expectEqual(n, at);
        }
    };
}

test "Clef-2 token shards cover a record's rows once, at least four a rank whenever the token split runs" {
    var n: c_int = 1;
    while (n <= 8192) : (n += 1) for ([_]c_int{ 2, 4 }) |world| {
        var at: c_int = 0;
        var fewest: c_int = std.math.maxInt(c_int);
        var on: [4]c_int = undefined;
        var r: c_int = 0;
        while (r < world) : (r += 1) {
            var shard: c_int = -1;
            var row: c_int = -1;
            var rows: c_int = -1;
            on[@intCast(r)] = clef_token_shard(n, r, world, &shard, &row, &rows);
            try std.testing.expect(shard >= 1 and world * shard >= n and world * shard < n + world);
            try std.testing.expectEqual(r * shard, row);
            try std.testing.expect(rows >= 0 and rows <= shard);
            if (rows > 0) try std.testing.expectEqual(at, row);
            at += rows;
            fewest = @min(fewest, rows);
        }
        try std.testing.expectEqual(n, at);
        for (on[0..@intCast(world)]) |x| try std.testing.expectEqual(on[0], x);
        try std.testing.expectEqual(@as(c_int, @intFromBool(fewest >= 4)), on[0]);
    };
    var shard: c_int = 0;
    var row: c_int = 0;
    var rows: c_int = 0;
    try std.testing.expectEqual(@as(c_int, 1), clef_token_shard(20, 3, 4, &shard, &row, &rows));
    try std.testing.expectEqual([3]c_int{ 5, 15, 5 }, [3]c_int{ shard, row, rows });
    for ([_]c_int{ 1, 13, 15, 17, 18 }) |short| try std.testing.expectEqual(@as(c_int, 0), clef_token_shard(short, 0, 4, &shard, &row, &rows));
}
