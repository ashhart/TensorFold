//! A stream's prompt state kept for reuse: full layers' first `at` keys, values and summaries, the rings' live rows.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const st = @import("state.zig");

/// One kept state: its bytes on the GPU (private) and the prompt tokens it holds.
pub const Snap = mtl.kv_snapshot.Snap;

/// One contiguous piece of a cache (offset into its kv or index buffer) and its length.
const Piece = struct { index: bool, off: usize, len: usize };

/// Positions [lo, hi) of a ring of `ring` slots, `width` bytes each, from `base`: one piece, or two where it wraps.
fn ring(index: bool, base: usize, ring_: usize, width: usize, lo: usize, hi: usize, out: *std.ArrayList(Piece), gpa: std.mem.Allocator) !void {
    for (mtl.kv_snapshot.ringSpans(base, ring_, width, lo, hi).slice()) |s| {
        try out.append(gpa, .{ .index = index, .off = s.off, .len = s.len });
    }
}

/// The pieces a state at `at` holds, in the snapshot's order: what the next rows read, nothing older.
fn pieces(c: *const cfg.Config, cache: *const st.Cache, at: usize, out: *std.ArrayList(Piece), gpa: std.mem.Allocator) !void {
    const row: usize = c.kvWidth() * 2;
    const proxy: usize = @as(usize, c.proxy) * 2;
    for (c.layer[0 .. c.layers + c.mtp], 0..) |l, i| {
        if (l.kind == .sliding) { // the window behind the next row
            const lo = at -| c.window;
            try ring(false, cache.keys(i), st.slidingRing(c), row, lo, at, out, gpa);
            try ring(false, cache.values(c, i), st.slidingRing(c), row, lo, at, out, gpa);
            continue;
        }
        try out.append(gpa, .{ .index = false, .off = cache.keys(i), .len = at * row });
        try out.append(gpa, .{ .index = false, .off = cache.values(c, i), .len = at * row });
        try out.append(gpa, .{ .index = true, .off = cache.summaries(i), .len = at / c.region * proxy });
        const filling = at - at % c.region; // the indexer's k and z rows of the region still filling
        try ring(true, cache.indexKeys(c, i), st.index_ring, proxy, filling, at, out, gpa);
        try ring(true, cache.indexZ(c, i), st.index_ring, proxy, filling, at, out, gpa);
    }
}

/// Bytes a state after `at` prompt tokens takes.
pub fn bytes(c: *const cfg.Config, at: usize) u64 {
    const row: u64 = c.kvWidth() * 2;
    const proxy: u64 = @as(u64, c.proxy) * 2;
    var total: u64 = 0;
    for (c.layer[0 .. c.layers + c.mtp]) |l| total += if (l.kind == .sliding) 2 * @min(at, c.window) * row else 2 * at * row + at / c.region * proxy + 2 * (at % c.region) * proxy;
    return total;
}

/// Copy `cache`'s state at its length into a new snapshot.
pub fn save(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, c: *const cfg.Config, cache: *const st.Cache) !Snap {
    const n = bytes(c, cache.len);
    const buf = try mtl.kv_snapshot.allocPrivate(device, n, 0);
    errdefer buf.deinit();
    try copy(gpa, queue, c, cache, buf, true);
    return mtl.kv_snapshot.finishSave(buf, cache.len, n, cache.follow);
}

/// Make `cache` (empty, any capacity past the state) hold `snap`'s state.
pub fn restore(gpa: std.mem.Allocator, queue: mtl.Queue, c: *const cfg.Config, snap: *const Snap, cache: *st.Cache) !void {
    if (snap.freed or snap.at >= cache.capacity) return error.Step5SnapshotGone;
    cache.len = snap.at;
    errdefer cache.len = 0;
    try copy(gpa, queue, c, cache, snap.buf, false);
}

/// The pieces between the cache and a snapshot buffer, one blit pass, waited on.
fn copy(gpa: std.mem.Allocator, queue: mtl.Queue, c: *const cfg.Config, cache: *const st.Cache, buf: mtl.Buffer, out: bool) !void {
    var list: std.ArrayList(Piece) = .empty;
    defer list.deinit(gpa);
    try pieces(c, cache, cache.len, &list, gpa);
    const Ctx = struct { cache: *const st.Cache, items: []const Piece, buf: mtl.Buffer, out: bool };
    try mtl.kv_snapshot.blitWait(queue, "step5", Ctx{ .cache = cache, .items = list.items, .buf = buf, .out = out }, struct {
        fn run(ctx: Ctx, e: mtl.BlitEncoder) void {
            var at: usize = 0;
            for (ctx.items) |p| {
                if (p.len == 0) continue;
                const live = if (p.index) ctx.cache.index else ctx.cache.kv;
                if (ctx.out) e.copy(live, p.off, ctx.buf, at, p.len) else e.copy(ctx.buf, at, live, p.off, p.len);
                at += p.len;
            }
        }
    }.run);
}

test "a state's bytes match its pieces, rings wrapped or not" {
    var c = cfg.Config{};
    c.layers = 4;
    c.mtp = 0;
    for (c.layer[0..4], 0..) |*l, i| l.* = .{ .kind = if (i == 3) .full else .sliding, .span = 0, .theta = 0, .limit = 0, .shared_limit = 0, .moe = false };
    var cache = st.Cache{ .kv = undefined, .index = undefined, .logits = undefined, .hidden = undefined, .capacity = 1 << 20 };
    for ([_]usize{ 5, 300, 1000, 2600, 100_003 }) |at| {
        var list: std.ArrayList(Piece) = .empty;
        defer list.deinit(std.testing.allocator);
        try pieces(&c, &cache, at, &list, std.testing.allocator);
        var sum: u64 = 0;
        for (list.items) |p| sum += p.len;
        try std.testing.expectEqual(bytes(&c, at), sum);
    }
}
