//! A stream's HCA store by position: where a window key goes, the blocks a chunk completes, and each row's keys.
const std = @import("std");
const hca = @import("hca.zig");

/// The compressed rows first, then a window key row a position, for up to `positions` positions.
pub const Store = struct {
    positions: u32,

    /// The compressed rows the store holds: one a full block.
    pub fn compressed(s: Store) u32 {
        return s.positions / hca.ratio;
    }

    pub fn rows(s: Store) u32 {
        return s.compressed() + s.positions;
    }

    /// The store row of position p's window key.
    pub fn windowRow(s: Store, p: u64) u64 {
        return s.compressed() + p;
    }

    /// The widest list a row of the store takes: a full window and every compressed row.
    pub fn width(s: Store) u32 {
        return hca.window + s.compressed();
    }

    /// Position p's keys, the window's rows then the compressed rows 0 .. as `hca.keys` counts them; the count.
    pub fn keys(s: Store, p: u64, list: []i32) error{ StoreFull, ListShort }!usize {
        if (p >= s.positions) return error.StoreFull;
        const ws = hca.windowStart(p);
        const win: usize = @intCast(p + 1 - ws);
        const n: usize = @intCast(hca.keys(p));
        if (list.len < n) return error.ListShort;
        for (list[0..win], 0..) |*k, i| k.* = @intCast(s.windowRow(ws + i));
        for (list[win..n], 0..) |*k, j| k.* = @intCast(j);
        return n;
    }

    /// Rows p0 .. p0 + n - 1's lists, each `w` wide in tok (0 past its count), and their counts.
    pub fn lists(s: Store, p0: u64, n: usize, w: usize, tok: []i32, cnt: []i32) error{ StoreFull, ListShort }!void {
        if (tok.len < n * w or cnt.len < n) return error.ListShort;
        @memset(tok[0 .. n * w], 0);
        for (cnt[0..n], 0..) |*c, i| c.* = @intCast(try s.keys(p0 + i, tok[i * w ..][0..w]));
    }
};

/// The blocks whose last position falls in p0 .. p0 + n - 1: the compressed rows a chunk adds, from `first`.
pub fn blocks(p0: u64, n: u64) struct { first: u64, count: u64 } {
    return .{ .first = p0 / hca.ratio, .count = (p0 + n) / hca.ratio - p0 / hca.ratio };
}

const t = std.testing;

test "a row's keys: its window from max(0, p - 127) and every block it has finished, as hca.keys counts them" {
    const s: Store = .{ .positions = 1000 };
    var list: [hca.window + 1000 / hca.ratio]i32 = undefined;
    try t.expectEqual(@as(u32, 7), s.compressed());
    for (0..s.positions) |p| {
        const n = try s.keys(p, &list);
        try t.expectEqual(hca.keys(p), n);
        const ws = hca.windowStart(p);
        for (list[0..@intCast(p + 1 - ws)], 0..) |k, i| try t.expectEqual(@as(i32, @intCast(7 + ws + i)), k);
        for (list[@intCast(p + 1 - ws)..n], 0..) |k, j| try t.expectEqual(@as(i32, @intCast(j)), k);
    }
    try t.expectEqual(@as(usize, 1), try s.keys(0, &list));
    try t.expectEqual(@as(usize, 129), try s.keys(127, &list)); // block 0 ends at 127: its row joins the window
    try t.expectEqual(@as(usize, 129), try s.keys(128, &list));
    try t.expectError(error.StoreFull, s.keys(1000, &list));
    try t.expectError(error.ListShort, s.keys(128, list[0..128])); // 129 keys
}

test "lists in chunks equal the lists of the whole, and the chunks' blocks are each block once" {
    const s: Store = .{ .positions = 600 };
    const w = s.width();
    const whole_tok = try t.allocator.alloc(i32, s.positions * w);
    defer t.allocator.free(whole_tok);
    const whole_cnt = try t.allocator.alloc(i32, s.positions);
    defer t.allocator.free(whole_cnt);
    try s.lists(0, s.positions, w, whole_tok, whole_cnt);
    const tok = try t.allocator.alloc(i32, s.positions * w);
    defer t.allocator.free(tok);
    const cnt = try t.allocator.alloc(i32, s.positions);
    defer t.allocator.free(cnt);
    for ([_][]const usize{ &.{600}, &.{ 1, 599 }, &.{ 127, 1, 128, 344 }, &.{ 300, 300 } }) |cuts| {
        var p0: usize = 0;
        var seen: u64 = 0;
        for (cuts) |n| {
            try s.lists(p0, n, w, tok[p0 * w ..], cnt[p0..]);
            const b = blocks(p0, n);
            try t.expectEqual(seen, b.first);
            for (b.first..b.first + b.count) |j| try t.expect(j * hca.ratio + hca.ratio - 1 >= p0 and j * hca.ratio + hca.ratio - 1 < p0 + n);
            seen += b.count;
            p0 += n;
        }
        try t.expectEqual(@as(u64, s.positions / hca.ratio), seen);
        try t.expectEqualSlices(i32, whole_tok, tok);
        try t.expectEqualSlices(i32, whole_cnt, cnt);
    }
}
