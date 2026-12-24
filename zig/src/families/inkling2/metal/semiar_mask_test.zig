//! Semi-AR block-causal mask: the rows each pass fills, where they sit, and which keys each of its queries attends.
const std = @import("std");
const t = std.testing;
const mask = @import("semiar_mask.zig");
const policy = @import("semiar_policy.zig");

test "Semi-AR mask: a pass fills the pending row with its masks, then the block so far with the next masks" {
    const fills = [_]usize{ 8, 16, 16 };
    const earlier = [_]usize{ 0, 0, 8 };
    for (fills, earlier, 0..) |rows, committed, pass| {
        try t.expectEqual(rows, mask.passRows(@intCast(pass)));
        try t.expectEqual(committed, mask.committedRows(@intCast(pass)));
        try t.expectEqual(policy.draftedRows(@intCast(pass)), rows + committed - 1);
    }
}

test "Semi-AR mask: the row positions count from the anchor, the pending row's own and then the block drafted so far" {
    const anchor: i64 = 2050;
    try t.expectEqual(anchor, mask.ropePosition(anchor, 0, 0));
    try t.expectEqual(anchor + 7, mask.ropePosition(anchor, 0, 7));
    try t.expectEqual(anchor, mask.ropePosition(anchor, 1, 0));
    try t.expectEqual(anchor + 15, mask.ropePosition(anchor, 1, 15));
    try t.expectEqual(anchor + 8, mask.ropePosition(anchor, 2, 0));
    try t.expectEqual(anchor + 23, mask.ropePosition(anchor, 2, 15));
    try t.expectEqual(@as(i64, -3), mask.ropePosition(-10, 1, 7));
}

test "Semi-AR mask: a query sees the context above its lower bound, the block two passes back, and its own rows by half" {
    const anchor: i64 = 2050;
    const contexts = [_][2]i64{ .{ 3, 2047 }, .{ 1900, 150 }, .{ 3, 40 }, .{ 2000, 40 } };
    for ([_]u32{ 0, 1, 2 }) |pass| {
        const rows = mask.passRows(pass);
        const back = mask.committedRows(pass);
        const first: usize = if (pass == 0) 0 else back;
        for (contexts) |span| for ([_]i64{ 2048, 64, 23, 8 }) |window| for ([_]i64{ 0, 1900, 2040 }) |from| {
            const lo0 = span[0];
            const context: usize = @intCast(span[1]);
            for (0..rows) |q| {
                const here = mask.ropePosition(anchor, pass, q);
                const lowest = @max(@as(i64, 0), @max(from, here - (window - 1)));
                // The rows this query may see, marked by position rather than by key index.
                var visible: [2072]bool = @splat(false);
                for (0..context) |row| visible[row] = @as(i64, @intCast(row)) + lo0 >= lowest;
                for (0..back) |row| {
                    const at = @as(usize, @intCast(anchor - lo0)) + row;
                    visible[at] = here - (anchor + @as(i64, @intCast(row))) < window;
                }
                const own: usize = if (pass == 0 or q >= 8) rows else 8;
                for (0..own) |row| visible[@as(usize, @intCast(anchor - lo0)) + first + row] = true;
                // Past the context the keys follow positions from the anchor: the earlier block, then this pass's rows.
                for (0..context + back + rows) |key| {
                    const at: usize = if (key < context) key else @intCast(anchor - lo0 + @as(i64, @intCast(key - context)));
                    try t.expectEqual(visible[at], mask.canAttend(anchor, from, pass, q, key, context, lo0, window));
                }
            }
        };
    }
    // A continuation's first half never sees its second, its second half sees both, and the first pass is two-way.
    try t.expect(mask.canAttend(100, 0, 1, 0, 7, 0, 0, 2048));
    try t.expect(!mask.canAttend(100, 0, 1, 0, 8, 0, 0, 2048));
    try t.expect(mask.canAttend(100, 0, 1, 8, 15, 0, 0, 2048));
    try t.expect(mask.canAttend(100, 0, 1, 15, 0, 0, 0, 2048));
    try t.expect(mask.canAttend(100, 0, 0, 0, 7, 0, 0, 2048));
    try t.expect(!mask.canAttend(100, 0, 0, 0, 8, 0, 0, 2048));
    try t.expect(mask.canAttend(100, 0, 2, 0, 7, 0, 0, 2048));
    try t.expect(!mask.canAttend(100, 0, 2, 0, 23, 0, 0, 2048));
    try t.expect(mask.canAttend(100, 0, 2, 8, 23, 0, 0, 2048));
    try t.expect(!mask.canAttend(100, 0, 2, 8, 24, 0, 0, 2048));
}

test "Semi-AR mask: the sliding window evicts the context a query is a full window away from, and nothing nearer" {
    const anchor: i64 = 2050;
    try t.expect(mask.canAttend(anchor, 0, 1, 7, 2047 + 7, 2047, 3, 2048));
    try t.expect(!mask.canAttend(anchor, 0, 1, 7, 2047 + 8, 2047, 3, 2048));
    try t.expect(mask.canAttend(anchor, 0, 1, 8, 2047 + 15, 2047, 3, 2048));
    try t.expect(!mask.canAttend(anchor, 0, 1, 15, 14, 2047, 3, 2048));
    try t.expect(mask.canAttend(anchor, 0, 1, 15, 15, 2047, 3, 2048));
    try t.expect(mask.canAttend(anchor, 0, 1, 15, 16, 2047, 3, 2048));
    try t.expect(!mask.canAttend(anchor, 1900, 1, 15, 15, 2047, 3, 2048));
    try t.expect(mask.canAttend(anchor, 1900, 1, 15, 1900 - 3, 2047, 3, 2048));
    try t.expect(!mask.canAttend(anchor, 1900, 1, 15, 1899 - 3, 2047, 3, 2048));
}
