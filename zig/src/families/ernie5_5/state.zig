//! A stream's HCA store by position: where a window key goes, the blocks a chunk completes, and each row's keys.
const std = @import("std");
const hca = @import("hca.zig");

/// The compressed rows first (one a block, up to `positions`), then the window keys' ring; the compressor's ring apart.
pub const Store = struct {
    positions: u32,
    /// The most rows a call takes (0: `positions`); the rings keep what a call that wide reads.
    chunk: u32 = 0,

    /// The compressed rows the store holds: one a full block.
    pub fn compressed(s: Store) u32 {
        return s.positions / hca.ratio;
    }

    pub fn rows(s: Store) u32 {
        return s.compressed() + s.windowRing();
    }

    /// Window key rows kept: a call's rows and the window's 127 before its first.
    pub fn windowRing(s: Store) u32 {
        if (s.chunk == 0) return s.positions;
        return @intCast(@min(s.positions, @as(u64, s.chunk) + hca.window - 1));
    }

    /// Compressor rows kept (kv and score a position): whole blocks back to the one a call's first row is in.
    pub fn stRing(s: Store) u32 {
        if (s.chunk == 0) return s.positions;
        const most = (@as(u64, s.chunk) + 2 * (hca.ratio - 1)) / hca.ratio * hca.ratio;
        return if (most >= s.positions) s.positions else @intCast(most);
    }

    /// The window ring's rows a stream of `cap` positions holds: below the ring a position is its own row.
    pub fn windowRows(s: Store, cap: u64) u32 {
        return @intCast(@min(s.windowRing(), cap));
    }

    /// The compressor ring's rows a stream of `cap` positions holds, as windowRows.
    pub fn stRows(s: Store, cap: u64) u32 {
        return @intCast(@min(s.stRing(), cap));
    }

    /// The store row of position p's window key.
    pub fn windowRow(s: Store, p: u64) u64 {
        return s.compressed() + p % s.windowRing();
    }

    /// The compressor's row of position p.
    pub fn stRow(s: Store, p: u64) u64 {
        return p % s.stRing();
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

/// A run of a call's rows on a ring: its ring row, its first row in the call, how many.
pub const Piece = struct { at: u64, off: u64, n: u64 };

/// Positions p0 .. p0 + n - 1 on a ring of `ring` rows (n at most ring): the run to the ring's end, then the rest.
pub fn pieces(p0: u64, n: u64, ring: u64) [2]Piece {
    std.debug.assert(n <= ring);
    const at = p0 % ring;
    const first = @min(n, ring - at);
    return .{ .{ .at = at, .off = 0, .n = first }, .{ .at = 0, .off = first, .n = n - first } };
}

const t = std.testing;

test "the rings: a call up to chunk rows wide reads no row it or the window's last 127 overwrite" {
    for ([_]u32{ 1, 2, 127, 128, 129, 255, 256, 300 }) |chunk| {
        const s: Store = .{ .positions = 4096, .chunk = chunk };
        try t.expect(s.windowRing() == chunk + 127 and s.stRing() % hca.ratio == 0 and s.stRing() >= chunk + 127);
        try t.expect(s.stRing() < chunk + 127 + hca.ratio);
        var seen = try t.allocator.alloc(u64, s.stRing());
        defer t.allocator.free(seen);
        for ([_]usize{ 0, 1, 126, 127, 128, 383, 1000, 2047, 4096 - chunk }) |p0| for ([_]usize{ 1, chunk -| 1, chunk }) |n| {
            if (n == 0 or p0 + n > s.positions) continue;
            const end = p0 + n;
            // the window rows a call holds at once: its own, back to its first row's window start, each on its own row
            @memset(seen, std.math.maxInt(u64));
            for (@as(usize, @intCast(hca.windowStart(p0)))..end) |p| {
                const r = s.windowRow(p) - s.compressed();
                try t.expect(r < s.windowRing() and seen[@intCast(r)] == std.math.maxInt(u64));
                seen[@intCast(r)] = p;
            }
            // the compressor rows: its own, back to the first block it finishes, each block's 128 in a row
            @memset(seen, std.math.maxInt(u64));
            const b = blocks(p0, n);
            const b0: usize = @intCast(b.first);
            for (b0 * hca.ratio..end) |p| {
                const r = s.stRow(p);
                try t.expect(r < s.stRing() and seen[@intCast(r)] == std.math.maxInt(u64));
                seen[@intCast(r)] = p;
            }
            for (b0..b0 + @as(usize, @intCast(b.count))) |j| try t.expectEqual(s.stRow(j * hca.ratio) + hca.ratio - 1, s.stRow(j * hca.ratio + hca.ratio - 1));
        };
    }
}

test "the rings: a stream of cap positions reads and writes only the ring rows it holds" {
    for ([_]u32{ 1, 127, 256, 1024 }) |chunk| for ([_]usize{ 1, 127, 128, 300, 383, 384, 1151, 1152, 4096 }) |cap| {
        const s: Store = .{ .positions = 4096, .chunk = chunk };
        for (0..cap) |p| {
            try t.expect(s.windowRow(p) < s.compressed() + s.windowRows(cap));
            try t.expect(s.stRow(p) < s.stRows(cap));
        }
    };
}

test "the rings: chunk 0 and a chunk past every position keep every row, as before" {
    for ([_]Store{ .{ .positions = 1000 }, .{ .positions = 1000, .chunk = 900 }, .{ .positions = 1000, .chunk = 2000 } }) |s| {
        try t.expectEqual(@as(u32, 1000), s.windowRing());
        try t.expectEqual(@as(u32, 1000), s.stRing());
        try t.expectEqual(@as(u32, 7 + 1000), s.rows());
        for (0..1000) |p| {
            try t.expectEqual(@as(u64, 7 + p), s.windowRow(p));
            try t.expectEqual(@as(u64, p), s.stRow(p));
        }
    }
}

test "a row's keys on the ring: its window's ring rows in position order, then the compressed rows" {
    const s: Store = .{ .positions = 4096, .chunk = 64 }; // a window ring of 191 rows
    var list: [hca.window + 4096 / hca.ratio]i32 = undefined;
    for ([_]usize{ 0, 127, 190, 191, 300, 4095 }) |p| {
        const n = try s.keys(p, &list);
        try t.expectEqual(hca.keys(p), n);
        const ws: usize = @intCast(hca.windowStart(p));
        for (list[0 .. p + 1 - ws], ws..) |k, q| try t.expectEqual(@as(i32, @intCast(32 + q % 191)), k);
        for (list[p + 1 - ws .. n], 0..) |k, j| try t.expectEqual(@as(i32, @intCast(j)), k);
    }
}

test "pieces: a run to the ring's end, then the rest from its start, each position once" {
    try t.expectEqual([2]Piece{ .{ .at = 5, .off = 0, .n = 3 }, .{ .at = 0, .off = 3, .n = 0 } }, pieces(5, 3, 10));
    try t.expectEqual([2]Piece{ .{ .at = 8, .off = 0, .n = 2 }, .{ .at = 0, .off = 2, .n = 5 } }, pieces(18, 7, 10));
    try t.expectEqual([2]Piece{ .{ .at = 0, .off = 0, .n = 10 }, .{ .at = 0, .off = 10, .n = 0 } }, pieces(20, 10, 10));
    for (0..40) |p0| for (0..11) |n| {
        const ps = pieces(p0, n, 10);
        try t.expectEqual(@as(u64, n), ps[0].n + ps[1].n);
        for (ps) |pc| for (0..@intCast(pc.n)) |i| try t.expectEqual((p0 + pc.off + i) % 10, pc.at + i);
    };
}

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
