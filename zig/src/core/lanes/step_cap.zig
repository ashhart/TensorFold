//! A capped prompt step's cut (the lane host's `max_rows`): extra cuts inside the family's cold chunk, on its row grid.
const std = @import("std");

/// A forward of at most this many rows can take a family's small-row kernels, whose bits differ from wide ones.
pub const narrow_rows = 16;

/// A step from `at` to the cold cut `cold`: about `cap` rows on `grid`, and no narrow tail of a wide cold chunk.
pub fn end(at: usize, cold: usize, cap: u32, grid: usize) usize {
    std.debug.assert(grid > 0 and cold > at);
    const rest = cold - at;
    const least = grid * (narrow_rows / grid + 1); // the fewest rows on the grid that still make a wide forward
    const most = @max(least, @as(usize, cap) / grid * grid);
    if (cap == 0 or rest <= most or rest <= least + narrow_rows) return cold;
    return at + @min(most, (rest - narrow_rows - 1) / grid * grid);
}

test "a cap cuts inside the cold chunk on the grid; 0 and a wide cap run to the cold cut" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 4096), end(0, 4096, 0, 128));
    try t.expectEqual(@as(usize, 512), end(0, 4096, 512, 128));
    try t.expectEqual(@as(usize, 4096), end(3584, 4096, 512, 128));
    try t.expectEqual(@as(usize, 4096), end(0, 4096, 8192, 128)); // never past the cold cut
    try t.expectEqual(@as(usize, 384), end(0, 4096, 500, 128)); // floored to the grid
    try t.expectEqual(@as(usize, 128), end(0, 4096, 64, 128)); // at least one grid step
    try t.expectEqual(@as(usize, 4096 + 100), end(4096, 4196, 512, 128)); // a short last chunk ends at the prompt
}

test "a capped pass hits every cold cut, whatever the caps between them" {
    const cold = [_]usize{ 4096, 8192, 9000 };
    const caps = [_]u32{ 512, 0, 128, 1000, 4096, 512 };
    var at: usize = 0;
    var c: usize = 0;
    var i: usize = 0;
    var hit: usize = 0;
    while (at < cold[cold.len - 1]) : (i += 1) {
        at = end(at, cold[c], caps[i % caps.len], 128);
        if (at == cold[c]) {
            hit += 1;
            c += 1;
        } else try std.testing.expect(at % 128 == 0);
    }
    try std.testing.expectEqual(cold.len, hit);
}

test "no capped step leaves or runs a tail of 16 rows or fewer that the cold pass ran in a wider forward" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 896), end(512, 1034, 512, 128)); // 1024 would leave 10 rows
    try t.expectEqual(@as(usize, 1034), end(896, 1034, 128, 128)); // no earlier cut: 10 rows past the cap
    try t.expectEqual(@as(usize, 1024), end(512, 1041, 512, 128)); // 17 rows are wide
    for ([_]usize{ 1, 8, 16, 24, 128 }) |grid| for ([_]u32{ 1, 24, 64, 130, 300 }) |cap| for (1..420) |cold| {
        var at: usize = 0;
        while (at < cold) {
            const to = end(at, cold, cap, grid);
            try t.expect(to > at and to <= cold and (to == cold or to % grid == 0));
            try t.expect(to - at > narrow_rows or cold <= narrow_rows);
            try t.expect(to - at <= @max(cap, grid + 2 * narrow_rows));
            at = to;
        }
    };
}
