//! Pooled index rows over a page table, as Qwen4's paged score twin reads them through flashnext_pages.cuh.
const std = @import("std");

/// Pooled rows a page holds: ratio 8, so 128 positions a page (Pg.ptok).
pub const per = 16;
pub const ratio = 8;
pub const ptok = per * ratio;
/// The pooled part's start in each page (a nonzero offset past slots the twin never reads) and a page's elements.
pub const lead = 128;
pub const page_elems = lead + per * 128 + 64;

/// Logical page i at page i, at page pages - i (page 0 unread), or reversed with page 0 named as page 1.
pub const Mapping = enum { contiguous, reversed, wrong };

pub const Pages = struct {
    pool: []u16,
    table: []i32,
    pub fn deinit(p: Pages, a: std.mem.Allocator) void {
        a.free(p.pool);
        a.free(p.table);
    }
};

pub fn pages(blocks: usize) usize {
    return (blocks + per - 1) / per;
}

/// `blocks` pooled rows of 128 elements written where their table puts them; every other element a bf16 NaN.
pub fn scatter(a: std.mem.Allocator, pooled: []const u16, blocks: usize, mapping: Mapping) !Pages {
    const n = pages(blocks);
    if (mapping == .wrong and n < 2) return error.OnePage;
    const pool = try a.alloc(u16, (n + 1) * page_elems);
    errdefer a.free(pool);
    @memset(pool, 0x7fc0);
    const table = try a.alloc(i32, n);
    for (table, 0..) |*id, i| id.* = @intCast(if (mapping == .contiguous) i else n - i);
    for (0..blocks) |b| @memcpy(pool[row(table, b)..][0..128], pooled[b * 128 ..][0..128]);
    if (mapping == .wrong) table[0] = table[1];
    return .{ .pool = pool, .table = table };
}

/// Pooled row `b`'s first element in the pool: page_row(pg, b, ptok / RATIO, 128) past the pooled offset.
pub fn row(table: []const i32, b: usize) usize {
    return lead + @as(usize, @intCast(table[b / (ptok / ratio)])) * page_elems + (b % (ptok / ratio)) * 128;
}

test "Qwen4 QSA scores paged layout: every mapping keeps its rows apart, a wrong table reads another page's" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(per, ptok / ratio);
    try std.testing.expect(ptok % 4 == 0 and page_elems >= lead + per * 128);
    for ([_]usize{ 129, 513, 4097 }) |blocks| {
        const pooled = try a.alloc(u16, blocks * 128);
        defer a.free(pooled);
        for (pooled, 0..) |*v, i| v.* = @truncate(i *% 2654435761 >> 7 & 0x3fff);
        for ([_]Mapping{ .contiguous, .reversed, .wrong }) |m| {
            const p = try scatter(a, pooled, blocks, m);
            defer p.deinit(a);
            var same: usize = 0;
            for (0..blocks) |b| same += @intFromBool(std.mem.eql(u16, p.pool[row(p.table, b)..][0..128], pooled[b * 128 ..][0..128]));
            // the wrong table loses exactly the first page's rows: they read the second page's
            try std.testing.expectEqual(if (m == .wrong) blocks - per else blocks, same);
            if (m == .reversed) for (p.table) |id| try std.testing.expect(id != 0);
            // the elements no row covers stay NaN, past the last row of the last page too
            var covered: usize = 0;
            for (p.pool) |v| covered += @intFromBool(v != 0x7fc0);
            try std.testing.expect(covered <= blocks * 128);
        }
    }
    try std.testing.expectError(error.OnePage, scatter(a, &.{}, 0, .wrong));
}

test "Qwen4 QSA scores paged layout: equal stress rows pass the wrong table, distinct rows show the redirect" {
    const a = std.testing.allocator;
    for ([_]usize{ 129, 513, 4097 }) |blocks| {
        // the device's stress fill: every pooled row the same 128 values, so a redirected page reads equal bytes
        const stress = try a.alloc(u16, blocks * 128);
        defer a.free(stress);
        for (stress, 0..) |*v, i| v.* = if (i % 128 < 64) @as(u16, 0x42fe) else @as(u16, 0xc300);
        for ([_]Mapping{ .contiguous, .reversed, .wrong }) |m| {
            const p = try scatter(a, stress, blocks, m);
            defer p.deinit(a);
            var same: usize = 0;
            for (0..blocks) |b| same += @intFromBool(std.mem.eql(u16, p.pool[row(p.table, b)..][0..128], stress[b * 128 ..][0..128]));
            // equal pages: the exact-table oracles stay exact, and the wrong table's rows read equal bytes too
            try std.testing.expectEqual(blocks, same);
            if (m == .wrong) try std.testing.expectEqual(p.table[0], p.table[1]);
        }
        // the device witness's own data: 0x3f80 upward is a distinct positive bf16 real a row
        const distinct = try a.alloc(u16, blocks * 128);
        defer a.free(distinct);
        for (distinct, 0..) |*v, i| v.* = 0x3f80 + @as(u16, @truncate(i / 128));
        const p = try scatter(a, distinct, blocks, .reversed);
        defer p.deinit(a);
        const wrong = try a.dupe(i32, p.table);
        defer a.free(wrong);
        wrong[0] = wrong[1];
        for (0..per) |b| {
            // the wrong table's first page reads the second page's bytes: not its own, so the redirect is visible
            try std.testing.expectEqualSlices(u16, distinct[(per + b) * 128 ..][0..128], p.pool[row(wrong, b)..][0..128]);
            try std.testing.expect(!std.mem.eql(u16, distinct[b * 128 ..][0..128], p.pool[row(wrong, b)..][0..128]));
        }
        // every page's lead and 64-element tail stay NaN: unread poison cannot stand in for the difference
        for (0..pages(blocks)) |pg| {
            for (0..lead) |i| try std.testing.expectEqual(@as(u16, 0x7fc0), p.pool[pg * page_elems + i]);
            for (0..64) |i| try std.testing.expectEqual(@as(u16, 0x7fc0), p.pool[pg * page_elems + lead + per * 128 + i]);
        }
    }
}
