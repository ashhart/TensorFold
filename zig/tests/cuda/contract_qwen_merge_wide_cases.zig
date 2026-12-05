//! TF_QWEN_MERGE_WIDE's contract cases: the head counts, row counts and device row counts the merge launches with.
const std = @import("std");

pub const max_chunks = 64;
/// The 27B's query heads, the cases' default.
pub const q_heads = 24;

/// Sparse: some chunks weigh nothing (weight zero or below, maximum -Inf or NaN), one head none, one only its last.
pub const Weights = enum { live, sparse };
/// Cached positions a stream (row r: stream r % lens.len, r % 3 + 1 window keys), rows, query heads, and the device
/// row count (null: no count, every row is live; a count below rows leaves the blocks past it).
pub const Case = struct { lens: []const usize, rows: usize, heads: usize = q_heads, live: ?usize = null, weights: Weights = .live };

/// Chunk counts 1, 2, 63 and 64 (two chunk widths), and 61.
pub const lens = [_]usize{ 0, 50, 200, 8000, 8100, 100000, 262140 };
pub const cases = [_]Case{
    .{ .lens = lens[0..1], .rows = 1 },
    .{ .lens = lens[1..3], .rows = 2 },
    .{ .lens = &lens, .rows = 7, .weights = .sparse },
    .{ .lens = &lens, .rows = 16 },
    .{ .lens = lens[2..5], .rows = 33, .weights = .sparse },
    .{ .lens = &lens, .rows = 64 },
    .{ .lens = &lens, .rows = 64, .live = 40 },
    .{ .lens = &lens, .rows = 5, .live = 3, .weights = .sparse },
    // heads below the 27B's, and rows past 64 up to the partials' 128 (cuda_round.zig's most_verify)
    .{ .lens = &lens, .rows = 3, .heads = 8, .weights = .sparse },
    .{ .lens = &lens, .rows = 9, .heads = 16 },
    .{ .lens = &lens, .rows = 65 },
    .{ .lens = &lens, .rows = 128 },
    // the row guard at the most rows: none live, one, all but the last (with the most heads), and all
    .{ .lens = &lens, .rows = 128, .live = 0 },
    .{ .lens = &lens, .rows = 128, .live = 1, .weights = .sparse },
    .{ .lens = &lens, .rows = 128, .heads = 32, .live = 127 },
    .{ .lens = &lens, .rows = 128, .live = 128 },
};

/// Rows the launch's blocks write: the device count, else every row.
pub fn live(c: Case) usize {
    return c.live orelse c.rows;
}

/// Chunks a row of `keys` keys has (qwen35.cuh's chunk_keys: 128-key multiples, at most 64 chunks).
pub fn chunksOf(keys: usize) usize {
    const ck = @max(128, (keys + max_chunks * 128 - 1) / (max_chunks * 128) * 128);
    return (keys + ck - 1) / ck;
}

pub fn rowChunks(c: Case, r: usize) usize {
    return chunksOf(c.lens[r % c.lens.len] + r % 3 + 1);
}

fn has(comptime pred: fn (Case) bool) bool {
    for (cases) |c| if (pred(c)) return true;
    return false;
}

test "Qwen merge wide cases: the admitted head and row counts and every device row count edge" {
    const q = @import("qwen35");
    const most_rows = q.round.most_verify; // the partials' rows (cuda_scratch.zig), so the merge's grid rows at most
    const most_heads = q.geometry.max_query_heads;
    for (cases) |c| { // 4 heads at least: the controls act on heads 2 and 3
        try std.testing.expect(c.rows >= 1 and c.rows <= most_rows and c.heads >= 4 and c.heads <= most_heads);
        if (c.live) |n| try std.testing.expect(n <= c.rows);
    }
    try std.testing.expect(has(struct {
        fn f(c: Case) bool {
            return c.rows == most_rows and c.live == null;
        }
    }.f));
    try std.testing.expect(has(struct {
        fn f(c: Case) bool {
            return c.heads == most_heads;
        }
    }.f));
    // a head count below the 27B's and one between, so the grid's x is not only 24
    inline for (.{ 8, 16, q_heads }) |h| try std.testing.expect(has(struct {
        fn f(c: Case) bool {
            return c.heads == h;
        }
    }.f));
    // the row guard: a count of no rows, one row, all but the last and all, at the most rows
    inline for (.{ 0, 1, most_rows - 1, most_rows }) |n| try std.testing.expect(has(struct {
        fn f(c: Case) bool {
            return c.rows == most_rows and c.live == n;
        }
    }.f));
    // and a row count between 64 and the most
    try std.testing.expect(has(struct {
        fn f(c: Case) bool {
            return c.rows > 64 and c.rows < most_rows;
        }
    }.f));
}
