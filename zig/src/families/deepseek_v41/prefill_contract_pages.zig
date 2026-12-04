//! The compressed pool paged as `_fused`'s `prow` reads it: a scrambled page table, decoy pages, planted faults.
const std = @import("std");
const ref = @import("prefill_contract_ref.zig");
const pool_rows = ref.pool_rows;
const row_bytes = ref.row_bytes;
const scale_bytes = ref.scale_bytes;
const max_selected = ref.max_selected;
const D = ref.D;
const Fix = ref.Fix;

/// The most edge rows `pageEdges` writes (at the smallest page).
pub const edge_max = 2 * max_pages + 2;

/// The logical rows on either side of each page edge, then the pool's first and last: 2 x (pages - 1) + 2 rows.
pub fn pageEdges(psh: u5, buf: *[edge_max]i32) []const i32 {
    const per = @as(usize, 1) << psh;
    var n: usize = 0;
    for (1..pool_rows / per) |p| {
        buf[n] = @intCast(p * per - 1);
        buf[n + 1] = @intCast(p * per);
        n += 2;
    }
    buf[n] = 0;
    buf[n + 1] = pool_rows - 1;
    return buf[0 .. n + 2];
}

/// A list's first entries set to the page edges, as many as it holds.
pub fn openOnEdges(list: []i32, psh: u5) void {
    var buf: [edge_max]i32 = undefined;
    const edges = pageEdges(psh, &buf);
    const n = @min(list.len, edges.len);
    @memcpy(list[0..n], edges[0..n]);
}

/// The served pool records: 576 value bytes, then 8 scale bytes, one 584-byte row (block.Pool.row_bytes).
pub const record_bytes = 584;
/// Pages that hold no logical row: the page table never names them, so a misread lands on rows of their own.
pub const decoy_pages = 3;
/// The smallest page the suite uses (PSH 7, ratio 2's family) leaves the pool this many logical pages.
pub const max_pages = pool_rows >> 7;

/// A planted fault in the pool's layout or its page table (the read side, `_fused`'s `prow`, is the kernel's own).
pub const PageFault = enum {
    none,
    /// the core handed the table one entry late (each logical page through its successor's entry)
    late,
    /// two page-table entries swapped after the rows were stored
    swap,
    /// each page's rows stored one slot late (row i at i + 1, the last at 0)
    row,
    /// the rows stored with half the page the core reads (PSH - 1 on the store side)
    shift,
};

/// The pool `_fused` reads paged: logical row t at (PT[t >> PSH] << PSH) + (t & mask), pages scrambled among decoys.
pub const Pages = struct {
    psh: u5,
    /// the table the core reads: one entry a logical page, then one more naming a page no logical page maps to
    table: []i32,
    /// [physical rows][584]: values, then scales
    rec: []u8,

    pub fn logical(psh: u5) usize {
        return @as(usize, pool_rows) >> psh;
    }
    pub fn physical(psh: u5) usize {
        return logical(psh) + decoy_pages;
    }
    pub fn rows(psh: u5) usize {
        return physical(psh) << psh;
    }

    /// The physical row the core reads for logical row t: `prow`'s formula.
    pub fn at(p: *const Pages, t: usize) usize {
        const mask = (@as(usize, 1) << p.psh) - 1;
        return (@as(usize, @intCast(p.table[t >> p.psh])) << p.psh) + (t & mask);
    }

    /// Stores f's compressed rows (cv, cs) through a scrambled table; every other physical row is a random decoy.
    pub fn init(a: std.mem.Allocator, f: *const Fix, psh: u5, fault: PageFault, seed: u64) !Pages {
        std.debug.assert(psh >= 1 and @as(usize, pool_rows) >> psh >= 4);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x9a6e5);
        const rng = prng.random();
        const lp = logical(psh);
        const pp = physical(psh);
        const perm = try a.alloc(i32, pp);
        for (perm, 0..) |*x, i| x.* = @intCast(i);
        rng.shuffle(i32, perm);
        // the last logical page at the last physical page (the pool's end); page 0 never at physical 0
        const last = std.mem.indexOfScalar(i32, perm, @intCast(pp - 1)).?;
        std.mem.swap(i32, &perm[last], &perm[lp - 1]);
        if (perm[0] == 0) std.mem.swap(i32, &perm[0], &perm[1]);
        // the rows are stored through perm[0 .. lp]; the core reads p.table, the same entries unless a fault moves them
        var p: Pages = .{ .psh = psh, .table = perm[0 .. lp + 1], .rec = try a.alloc(u8, rows(psh) * record_bytes) };
        for (0..rows(psh)) |i| ref.Fix.randomRow(p.rec[i * record_bytes ..][0..row_bytes], p.rec[i * record_bytes + row_bytes ..][0..scale_bytes], rng);
        const mask = (@as(usize, 1) << psh) - 1;
        for (0..pool_rows) |t| {
            const page: usize = @intCast(perm[t >> psh]);
            const row = switch (fault) {
                .none, .swap, .late => (page << psh) + (t & mask),
                .row => (page << psh) + ((t + 1) & mask),
                .shift => (page << (psh - 1)) + (t & (mask >> 1)),
            };
            const dst = p.rec[row * record_bytes ..][0..record_bytes];
            @memcpy(dst[0..row_bytes], f.cv[t * row_bytes ..][0..row_bytes]);
            @memcpy(dst[row_bytes..], f.cs[t * scale_bytes ..][0..scale_bytes]);
        }
        if (fault == .swap) std.mem.swap(i32, &p.table[1], &p.table[2]);
        if (fault == .late) p.table = perm[1 .. lp + 2]; // the core's PT stays at its own (16-byte aligned) address
        return p;
    }
};

test "paged: each logical row's record sits where prow reads it, pages scrambled among decoys" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]u5{ 7, 8 }) |psh| {
        var f = try Fix.init(a, .{ .rows = 3, .n = 24 * D, .k = 37 }, .{ .heads = 24, .comp = true, .ring = 256, .psh = psh });
        try f.fill(.random, 11);
        const p = try Pages.init(a, &f, psh, .none, 11);
        const lp = Pages.logical(psh);
        try std.testing.expectEqual(lp + 1, p.table.len);
        try std.testing.expectEqual(Pages.rows(psh) * record_bytes, p.rec.len);
        try std.testing.expect(p.table[0] != 0);
        try std.testing.expectEqual(@as(i32, @intCast(Pages.physical(psh) - 1)), p.table[lp - 1]);
        try std.testing.expect(std.mem.indexOfScalar(i32, p.table[0..lp], p.table[lp]) == null); // the extra entry: a decoy
        const mask = (@as(usize, 1) << psh) - 1;
        for (0..pool_rows) |t| {
            // prow, written out: the table's page for t's logical page, then t's slot in it
            const row = (@as(usize, @intCast(p.table[t >> psh])) << psh) + (t & mask);
            try std.testing.expectEqual(row, p.at(t));
            const r = p.rec[row * record_bytes ..][0..record_bytes];
            try std.testing.expectEqualSlices(u8, f.cv[t * row_bytes ..][0..row_bytes], r[0..row_bytes]);
            try std.testing.expectEqualSlices(u8, f.cs[t * scale_bytes ..][0..scale_bytes], r[row_bytes..]);
        }
    }
}

test "paged: each planted layout fault leaves logical rows off where prow reads them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try Fix.init(a, .{ .rows = 3, .n = 24 * D, .k = 37 }, .{ .heads = 24, .comp = true, .ring = 256, .psh = 7 });
    try f.fill(.random, 12);
    for ([_]PageFault{ .late, .swap, .row, .shift }) |fault| {
        const p = try Pages.init(a, &f, 7, fault, 12);
        var off: usize = 0;
        for (0..pool_rows) |t| off += @intFromBool(!std.mem.eql(u8, f.cv[t * row_bytes ..][0..row_bytes], p.rec[p.at(t) * record_bytes ..][0..row_bytes]));
        try std.testing.expect(off >= pool_rows / 4);
    }
}

test "paged: every third row's list opens on the page edges, the others stay random" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try Fix.init(arena.allocator(), .{ .rows = 4, .n = 16 * D, .k = 37 }, .{ .heads = 16, .comp = true, .ring = 256, .psh = 7 });
    try f.fill(.random, 13);
    var buf: [edge_max]i32 = undefined;
    const edges = pageEdges(7, &buf);
    try std.testing.expectEqual(@as(usize, 16), edges.len);
    try std.testing.expectEqualSlices(i32, &.{ 127, 128, 255, 256 }, edges[0..4]);
    try std.testing.expectEqualSlices(i32, edges, f.tok[3 * max_selected ..][0..edges.len]);
    try std.testing.expect(!std.mem.eql(i32, edges, f.tok[1 * max_selected ..][0..edges.len]));
}
