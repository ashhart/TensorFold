//! Semi-AR draft heads: the target's whole head against a hot head's gathered BF16 rows, their bytes, ids and chunks.
const std = @import("std");
const t = std.testing;
const c = @import("../semiar_config.zig");
const vocab = @import("../semiar_vocab.zig");
const head = @import("semiar_head.zig");

test "Semi-AR heads: the target's own head scores 200,058 rows in 98 chunks and takes no buffer of the drafter's" {
    const full = head.Head.full();
    try t.expect(!full.gathered());
    try t.expectEqual(c.valid_vocab, full.rows);
    try t.expectEqual(@as(usize, 0), full.bytes());
    try t.expectEqual(@as(u32, 200_057), full.token(200_057));
    try t.expectEqual(@as(usize, 200_057) * c.hidden * 2, full.source(200_057));
    try t.expectEqual(@as(usize, 98), full.chunks());
    try t.expectEqual(@as(usize, 646), head.chunk * full.chunks() - full.rows);
}

test "Semi-AR heads: a hot head is the target's BF16 rows of its 65,536 listed tokens, in the file's order" {
    const ids = try t.allocator.alloc(u32, vocab.size);
    defer t.allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 1) % c.valid_vocab);
    const hot = try head.Head.hot(ids);
    try t.expect(hot.gathered());
    try t.expectEqual(@as(u32, 65_536), hot.rows);
    try t.expectEqual(@as(usize, 301_989_888), hot.bytes());
    try t.expectEqual(@as(usize, 32), hot.chunks());
    // The order is the file's, which is not sorted: row 26's token is smaller than row 25's.
    try t.expect(ids[26] < ids[25]);
    for ([_]usize{ 0, 1, 25, 26, 31, 32, 65_535 }) |row| {
        try t.expectEqual(ids[row], hot.token(row));
        try t.expectEqual(@as(usize, ids[row]) * c.hidden * 2, hot.source(row));
        try t.expect(hot.source(row) + c.hidden * 2 <= c.padded_vocab * c.hidden * 2);
    }
}

test "Semi-AR heads: arbitrary hot BF16 row counts stay bounded by the live vocabulary" {
    const ids = try t.allocator.alloc(u32, c.valid_vocab + 1);
    defer t.allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(i % c.valid_vocab);
    try t.expectEqual(@as(usize, 64 * c.hidden * 2), (try head.Head.hot(ids[0..64])).bytes());
    try t.expectEqual(@as(usize, 32), (try head.Head.hot(ids[0..65_535])).chunks());
    try t.expectError(error.SemiARHeadRange, head.Head.hot(ids[0..0]));
    try t.expectError(error.SemiARHeadRange, head.Head.hot(ids));
}
