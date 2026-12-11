//! Kolibri 1.1's prefill exit (B1: "the remaining twenty layers only run on the last 8,193 tokens").
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const fwd = @import("forward.zig");
const indexed = @import("indexed.zig");

/// The layer after the last one keeping a full-length cache (kv_source_layers): 30 for Kolibri 1.1, else none.
pub fn layer(c: config.Config) usize {
    if (!c.v11) return c.layers;
    var e = c.layers;
    while (e > 0 and !(c.full[e - 1] and c.kv_from[e - 1] == null)) e -= 1;
    return e;
}

/// Rows the last row's logits need from `layer` on: 1 + (window - 1) per later sliding layer (B1: 8,193).
pub fn rows(c: config.Config) usize {
    var n: usize = 1;
    for (layer(c)..c.layers) |i| n += if (c.full[i]) 0 else c.window - 1;
    return n;
}

/// Where a chunk ending at `end` runs the late layers from: the field of the next kept mark or the end; 0: all.
pub fn from(c: config.Config, end: usize, marks: []const u32, len: usize) usize {
    if (layer(c) == c.layers) return 0;
    var target = len;
    for (marks) |mk| if (mk >= end and mk < target) {
        target = mk;
    };
    return target -| rows(c);
}

/// Whether a prefill stopped at `at` (a chunk's end) left a whole state there: the late layers ran its field.
pub fn whole(c: config.Config, at: usize, marks: []const u32, len: usize) bool {
    return from(c, at, marks, len) <= at -| rows(c);
}

/// Rows [off, n) to the front: what the late layers read (pos, slot, residual, input, their pools' block picks).
pub fn cut(m: *fwd.Model, s: cuda.Stream, ch: fwd.Chain, n: usize, off: usize) !fwd.Chain {
    const keep = n - off;
    const c = m.c;
    var moves: std.ArrayList([2]u64) = .empty; // (buffer, bytes a row), staged through m.s.y (no overlap)
    defer moves.deinit(m.gpa);
    for ([_]u64{ m.s.pos, m.s.slot }) |b| try moves.append(m.gpa, .{ b, 4 });
    try moves.append(m.gpa, .{ m.s.res, c.hidden * 4 });
    try moves.append(m.gpa, .{ m.s.x, c.hidden * 2 });
    if (m.ix) |*x| if (x.pool) |*p| for (p.picks, p.counts, 0..) |b, cn, o| if (b != 0) {
        var read = false; // only pools a late layer rescores (Kolibri 1.1: 29's)
        for (x.roles[layer(c)..]) |e| read = read or (e.pool_owner != null and e.pool_owner.? == o);
        if (!read) continue;
        try moves.append(m.gpa, .{ b, p.kb * 4 });
        try moves.append(m.gpa, .{ cn, 4 });
    };
    for (moves.items) |mv| {
        const bytes = keep * mv[1];
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(m.s.y, mv[0] + off * mv[1], bytes, s.handle), "cuMemcpyDtoDAsync");
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(mv[0], m.s.y, bytes, s.handle), "cuMemcpyDtoDAsync");
    }
    const late: fwd.Chain = .{ .slot = ch.slot, .p0 = ch.p0 + off, .tokens = ch.tokens[off..n], .late = ch.late };
    if (m.ix) |*x| x.now = try indexed.Split.of(x.cap, &.{late});
    return late;
}

test "kolibri1_1 exit: layer 30, 8,193 rows (1 + 16 sliding x 512); Kolibri-1 has none" {
    var why: config.Why = .{};
    const c = try config.parse(std.testing.allocator, config.kolibri11.pinned, &why);
    try std.testing.expectEqual(@as(usize, 30), layer(c));
    try std.testing.expectEqual(@as(usize, 8193), rows(c));
    const old = try config.parse(std.testing.allocator, config.pinned, &why);
    try std.testing.expectEqual(old.layers, layer(old));
    try std.testing.expectEqual(@as(usize, 0), from(old, 30000, &.{}, 30000));
}

test "kolibri1_1 exit: a chunk's late rows serve the next kept mark or the end; a stop keeps a whole state only there" {
    var why: config.Why = .{};
    const c = try config.parse(std.testing.allocator, config.kolibri11.pinned, &why);
    try std.testing.expectEqual(@as(usize, 20000 - 8193), from(c, 8192, &.{}, 20000));
    try std.testing.expectEqual(@as(usize, 12000 - 8193), from(c, 8192, &.{ 4000, 12000, 15000 }, 20000));
    try std.testing.expectEqual(@as(usize, 0), from(c, 4000, &.{4000}, 20000)); // a mark at 4,000: every row before it
    try std.testing.expect(whole(c, 12000, &.{12000}, 20000));
    try std.testing.expect(!whole(c, 16384, &.{12000}, 20000)); // the field of 16,384 was cut for the end's
    try std.testing.expect(whole(c, 8000, &.{}, 20000) == false and whole(c, 20000, &.{}, 20000));
    try std.testing.expect(!whole(c, 8192, &.{}, 20000)); // cancelled after the first chunk: late rows from 11,807
}

test "a request holds its prompt, its reply and the verify reserve in whole pages of 512 positions" {
    const pagesFor = @import("backend.zig").pagesFor;
    try std.testing.expectEqual(@as(usize, 1), pagesFor(1, 1));
    try std.testing.expectEqual(@as(usize, 1), pagesFor(400, 96));
    try std.testing.expectEqual(@as(usize, 2), pagesFor(400, 97));
    try std.testing.expectEqual(@as(usize, 65), pagesFor(32768, 0));
}
