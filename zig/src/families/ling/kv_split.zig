//! The latent caches split over two ranks by 512-key chunks: chunk c is page c / world on rank c % world.
const std = @import("std");

/// Keys a chunk (and a page) holds: GLM's latent chunk.
pub const chunk = 512;
/// Two ranks split their caches past this many positions (the native window).
pub const split_from = 262144;

fn chunksFor(n: usize) usize {
    return (n + chunk - 1) / chunk;
}

pub const Split = struct {
    world: usize,
    rank: usize,

    /// The chunks below chunk `n` this rank holds.
    pub fn owned(s: Split, n: usize) usize {
        return (n + s.world - 1 - s.rank) / s.world;
    }

    /// Rows a layer's cache of `capacity` positions takes here: this rank's chunks, then the spare page.
    pub fn rows(s: Split, capacity: usize) usize {
        return (s.owned(chunksFor(capacity)) + 1) * chunk;
    }

    /// This rank's rows of the positions below `at`: they lead its cache, its chunks in order.
    pub fn below(s: Split, at: usize) usize {
        const full = at / chunk;
        const n = s.owned(full) * chunk;
        return if (full % s.world == s.rank) n + at % chunk else n;
    }

    /// The cache write's table (i32, a page per 512 positions): this rank's page for its chunks, else the spare page.
    pub fn table(s: Split, out: []i32) void {
        const spare = s.owned(out.len);
        for (out, 0..) |*p, c| p.* = @intCast(if (c % s.world == s.rank) c / s.world else spare);
    }
};

/// The split at two ranks past split_from, so 1M positions fit on two GB10s with a bf16 cache; else none.
pub fn of(rank: usize, world: usize, context: usize) ?Split {
    return if (world == 2 and context > split_from) .{ .world = world, .rank = rank } else null;
}

test "a split cache: chunks alternate over two ranks, each rank's rows below a position lead its cache" {
    const s: [2]Split = .{ .{ .world = 2, .rank = 0 }, .{ .world = 2, .rank = 1 } };
    try std.testing.expectEqual(@as(usize, 2), s[0].owned(3));
    try std.testing.expectEqual(@as(usize, 1), s[1].owned(3));
    try std.testing.expectEqual(@as(usize, 3 * 512), s[0].rows(1088));
    try std.testing.expectEqual(@as(usize, 2 * 512), s[1].rows(1088));
    try std.testing.expectEqual(@as(usize, 512), s[0].below(700));
    try std.testing.expectEqual(@as(usize, 188), s[1].below(700));
    try std.testing.expectEqual(@as(usize, 588), s[0].below(1100));
    for (0..5000) |at| try std.testing.expectEqual(at, s[0].below(at) + s[1].below(at));
    var t: [5]i32 = undefined;
    s[0].table(&t);
    try std.testing.expectEqualSlices(i32, &.{ 0, 3, 1, 3, 2 }, &t);
    s[1].table(&t);
    try std.testing.expectEqualSlices(i32, &.{ 2, 0, 2, 1, 2 }, &t);
}

test "two ranks split their caches past the native window only" {
    try std.testing.expect(of(0, 2, split_from) == null and of(1, 1, 1 << 20) == null);
    try std.testing.expectEqual(@as(usize, 1), of(1, 2, split_from + 1).?.rank);
    // at 1M a rank holds half of 2,048 chunks plus its spare page: 1,025 x 512 rows a layer
    try std.testing.expectEqual(@as(usize, 1025 * 512), of(1, 2, 1 << 20).?.rows(1 << 20));
}
