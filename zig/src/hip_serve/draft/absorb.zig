//! Drafter absorb pages and multi-stream batched absorbs: prompt-tile invariance across page sizes and shared launches.
const std = @import("std");
const hip = @import("hip");
const context = @import("context.zig");
const frame = @import("frame.zig");

/// Rows an absorb page holds at most: the most a gather takes by value.
pub const page_rows = hip.draft_ops.most_rows;
/// Rows an absorb runs a launch at most: non-contiguous gather cap (`most_rows`) and contiguous batch cap.
pub const most_rows = page_rows;
pub const most_contig: usize = 256;

/// A page of an absorbed span: its first row in the span, and its rows.
pub const Page = struct { at: usize, n: usize };

/// The page of a span of `total` rows that starts at its row `at`; null once the span is done.
pub fn page(total: usize, at: usize) ?Page {
    if (at >= total) return null;
    return .{ .at = at, .n = @min(total - at, page_rows) };
}

/// An absorb's ops: the prompt's tiles keep one family at any rows, so a ring row's bytes ignore its page's size.
pub fn ops(o: hip.ops.Ops) hip.ops.Ops {
    var p = o;
    p.prefill = true;
    return p;
}

/// Ring state for asynchronous absorb position uploads across `frame.absorb_slots` pinned/device slices.
pub const Ring = struct { slot: usize = 0, queued: usize = 0 };

/// Maximum contiguous rows packed into one absorb launch using existing frame arena capacity.
pub fn limit(streams: usize, block: usize) usize {
    return @max(most_rows, @min(most_contig, streams * block));
}

/// A stream's target rows: `n` from position `start` of a tap ring of `tap_rows` rows (`rows`: start + rows[i]).
pub const Item = struct { ctx: *context.Ctx, taps: u64, tap_rows: usize, start: u64, n: usize, rows: ?[]const u32 = null };

/// Cuts items' spans in order into launches of at most `limit` rows (non-contiguous items still cap at `most_rows`).
const Cut = struct {
    items: []const Item,
    spans: []const context.Span,
    limit: usize = most_rows,
    item: usize = 0,
    done: usize = 0,

    fn next(c: *Cut, parts: *[most_rows]frame.Part) []const frame.Part {
        var n: usize = 0;
        var rows: usize = 0;
        while (c.item < c.items.len and rows < c.limit and n < parts.len) {
            const it = c.items[c.item];
            const span = c.spans[c.item];
            const item_cap = if (it.rows != null) most_rows else c.limit;
            const k = @min(span.n - c.done, @min(c.limit - rows, item_cap));
            if (k > 0) {
                const skip: usize = @intCast(span.start - it.start);
                parts[n] = .{
                    .taps = it.taps,
                    .tap_rows = it.tap_rows,
                    .start = if (it.rows != null) it.start else span.start + c.done,
                    .rows = if (it.rows) |rs| rs[skip + c.done ..][0..k] else null,
                    .n = k,
                    .put = span.start + c.done,
                    .ring = it.ctx.ring,
                };
                n += 1;
                rows += k;
                c.done += k;
            }
            if (c.done == span.n) {
                c.item += 1;
                c.done = 0;
            }
        }
        return parts[0..n];
    }
};

/// The items' rows into their contexts, as many streams a launch as fit; `d` is the Draft that owns the scalars.
pub fn run(d: anytype, items: []const Item) !void {
    const window = d.c.window;
    for (items) |it| if (it.rows) |rs| if (rs.len != it.n or it.n > window) return error.BadDraftRows;
    var spans: [64]context.Span = undefined;
    var at: usize = 0;
    while (at < items.len) {
        var n: usize = 0;
        var rows: usize = 0;
        while (at + n < items.len and n < spans.len) : (n += 1) {
            const it = items[at + n];
            const kept = @min(it.n, window);
            if (rows + kept > window or repeats(items[at..][0..n], it)) break;
            spans[n] = if (it.n == 0) .{ .start = it.start, .n = 0 } else context.open(it.ctx, it.start, it.n, window);
            rows += kept;
        }
        if (rows > 0) try group(d, items[at..][0..n], spans[0..n], rows);
        // a context covers its rows only once their launches are queued
        for (items[at..][0..n], spans[0..n]) |it, s| if (s.n > 0) context.close(it.ctx, s, window);
        at += n;
    }
}

/// Whether an earlier item feeds the same context: its span opens only after that one closed.
fn repeats(prior: []const Item, it: Item) bool {
    for (prior) |p| if (p.ctx == it.ctx) return true;
    return false;
}

fn group(d: anytype, items: []const Item, spans: []const context.Span, total: usize) !void {
    const l = d.layout;
    // ring-buffer absorb position uploads across absorb_slots so back-to-back absorbs need not drain the stream
    if (d.absorb_ring.queued >= frame.absorb_slots) {
        try d.t.stream.synchronize();
        d.queued = false;
        d.absorb_ring.queued = 0;
    }
    const slot = d.absorb_ring.slot;
    d.absorb_ring.slot = (slot + 1) % frame.absorb_slots;
    d.absorb_ring.queued += 1;
    const abs_off = l.absorb + slot * 4 * d.c.window;
    const pos: []i32 = @alignCast(std.mem.bytesAsSlice(i32, d.scalars.bytes[abs_off..][0 .. 4 * total]));
    var at: usize = 0;
    for (spans) |s| {
        try context.absorbPositions(s.start, pos[at..][0..s.n]);
        at += s.n;
    }
    try hip.raw.upload(d.scalars_dev, abs_off, d.scalars.bytes[abs_off..][0 .. 4 * total], d.t.stream.handle);
    d.queued = true;
    var all_contig = true;
    for (items) |it| if (it.rows != null) {
        all_contig = false;
        break;
    };
    var cut: Cut = .{ .items = items, .spans = spans, .limit = if (all_contig) limit(d.frame_streams, d.c.block) else most_rows };
    var parts: [most_rows]frame.Part = undefined;
    var done: usize = 0;
    while (done < total) {
        const some = cut.next(&parts);
        d.arena.reset();
        try frame.absorb(d.t.ops(&d.arena), d.net(), some, d.scalars_dev.base() + abs_off + 4 * done);
        done += frame.partRows(some);
    }
}

test "streams share launches in order; a long span is cut, kept rows follow their ring rows" {
    var ctx = [_]context.Ctx{ .{ .ring = 1 }, .{ .ring = 2 }, .{ .ring = 3 }, .{ .ring = 4 } };
    const kept = [_]u32{ 0, 2, 5 };
    const items = [_]Item{
        .{ .ctx = &ctx[0], .taps = 10, .tap_rows = 100, .start = 7, .n = 4 },
        .{ .ctx = &ctx[1], .taps = 20, .tap_rows = 100, .start = 40, .n = 3, .rows = &kept },
        .{ .ctx = &ctx[2], .taps = 30, .tap_rows = 100, .start = 9, .n = 0 },
        .{ .ctx = &ctx[3], .taps = 40, .tap_rows = 100, .start = 0, .n = 100 },
    };
    // the last item's window dropped its first 20 rows
    const spans = [_]context.Span{ .{ .start = 7, .n = 4 }, .{ .start = 40, .n = 3 }, .{ .start = 9, .n = 0 }, .{ .start = 20, .n = 80 } };
    var cut: Cut = .{ .items = &items, .spans = &spans };
    var parts: [most_rows]frame.Part = undefined;
    const a = cut.next(&parts);
    try std.testing.expectEqual(@as(usize, 3), a.len);
    try std.testing.expectEqual(most_rows, frame.partRows(a));
    try std.testing.expectEqual(frame.Part{ .taps = 10, .tap_rows = 100, .start = 7, .rows = null, .n = 4, .put = 7, .ring = 1 }, a[0]);
    try std.testing.expectEqual(@as(u64, 40), a[1].start);
    try std.testing.expectEqualSlices(u32, &kept, a[1].rows.?);
    try std.testing.expectEqual(@as(u64, 20), a[2].start);
    const b = cut.next(&parts);
    try std.testing.expectEqual(@as(usize, 1), b.len);
    try std.testing.expectEqual(@as(u64, 20 + 57), b[0].put);
    try std.testing.expectEqual(@as(usize, 80 - 57), b[0].n);
    try std.testing.expectEqual(@as(usize, 0), cut.next(&parts).len);
}

test "contiguous absorbs pack past most_rows up to the contiguous launch limit" {
    var ctx = [_]context.Ctx{ .{ .ring = 1 }, .{ .ring = 2 } };
    const items = [_]Item{
        .{ .ctx = &ctx[0], .taps = 10, .tap_rows = 100, .start = 0, .n = 50 },
        .{ .ctx = &ctx[1], .taps = 20, .tap_rows = 100, .start = 5, .n = 46 },
    };
    const spans = [_]context.Span{ .{ .start = 0, .n = 50 }, .{ .start = 5, .n = 46 } };
    var cut: Cut = .{ .items = &items, .spans = &spans, .limit = most_contig };
    var parts: [most_rows]frame.Part = undefined;
    const a = cut.next(&parts);
    try std.testing.expectEqual(@as(usize, 2), a.len);
    try std.testing.expectEqual(@as(usize, 96), frame.partRows(a));
    try std.testing.expectEqual(@as(usize, 0), cut.next(&parts).len);
}
