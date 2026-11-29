//! A loop stream's kept state in snapshot order via kept_state.zig: copy pieces over loop.CacheLayout, no device.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");
const kept_state = @import("kept_state.zig");

/// One copy: `len` bytes at `slot` in a stream's cache and at `saved` in its snapshot, both byte offsets.
pub const Piece = struct { slot: u64, saved: u64, len: u64 };

/// Positions a visit keeps at `at`: all of them on a global layer, the window less one on a sliding layer.
pub fn kept(c: *const config.Text, layer: *const plan_.Layer, at: u64) u64 {
    return kept_state.kept(layer.kind == .global, c.window, at);
}

/// The positions one K (or V) head of a visit holds: its ring, as the cache layout sized it.
pub fn ring(layer: *const plan_.Layer, slot: loop.SnapshotSlot) u64 {
    return slot.kv_bytes / (2 * rowBytes(layer) * layer.heads.kv);
}

/// One position of one head: `dim` bf16 values (the caches are head-major, [kv head][ring][dim]).
fn rowBytes(layer: *const plan_.Layer) u64 {
    return @as(u64, layer.heads.dim) * 2;
}

/// Every visit's caches as kept_state.zig sees them: slot-relative byte offsets for K and V.
pub fn visits(p: *const plan_.Plan, l: *const loop.CacheLayout, out: *[config.max_visits]kept_state.Visit) []const kept_state.Visit {
    for (out[0..p.n_visits], p.visits[0..p.n_visits]) |*kv, visit| {
        const layer = p.at(visit.layer);
        const slot = l.at(visit.cache_slot);
        kv.* = .{
            .k = slot.kv_offset,
            .v = slot.kv_offset + slot.kv_bytes / 2,
            .heads = layer.heads.kv,
            .ring = ring(layer, slot),
            .row = rowBytes(layer),
            .global = layer.kind == .global,
        };
    }
    return out[0..p.n_visits];
}

/// Snapshot bytes at `at`: every visit's kept K and V rows (via kept_state.bytes) and the slot's whole conv region.
pub fn bytes(c: *const config.Text, p: *const plan_.Plan, l: *const loop.CacheLayout, at: u64) u64 {
    var vs: [config.max_visits]kept_state.Visit = undefined;
    return l.bytes - l.at(0).conv_offset + kept_state.bytes(visits(p, l, &vs), c.window, at);
}

/// The state kept at `at` to `visitor.piece`: kept_state.Walk's K/V pieces in packed order, then all conv states.
pub fn walk(c: *const config.Text, p: *const plan_.Plan, l: *const loop.CacheLayout, at: u64, visitor: anytype) !u64 {
    var vs: [config.max_visits]kept_state.Visit = undefined;
    var w = kept_state.Walk.init(visits(p, l, &vs), c.window, at);
    while (w.next()) |piece| try visitor.piece(.{ .slot = piece.cache, .saved = piece.offset, .len = piece.len });
    const conv = l.at(0).conv_offset;
    const conv_len = l.bytes - conv;
    try visitor.piece(.{ .slot = conv, .saved = w.offset, .len = conv_len });
    return w.offset + conv_len;
}

const t = std.testing;
const config_test = @import("config_test.zig");

const Shape = struct {
    arena: std.heap.ArenaAllocator,
    c: config.Config,
    p: plan_.Plan,

    fn init(s: *Shape, json: []const u8) !void {
        s.arena = .init(t.allocator);
        errdefer s.arena.deinit();
        var why: config.Why = .{};
        s.c = try config.parse(s.arena.allocator(), json, &why);
        var prec: [config.max_layers]plan_.Precision = @splat(.nvfp4);
        s.p = try plan_.build(&s.c.text, prec[0..s.c.text.layers]);
    }
};

/// Every piece a walk hands out.
const Pieces = struct {
    list: std.ArrayList(Piece) = .empty,

    pub fn piece(x: *Pieces, p: Piece) !void {
        try x.list.append(t.allocator, p);
    }
};

test "hip snapshot walk: a visit's ring is the cache layout's and hip_attention's" {
    const attention = @import("hip_attention.zig");
    for ([_][]const u8{ config_test.mini, config_test.tiny_mini }) |json| {
        var s: Shape = undefined;
        try s.init(json);
        defer s.arena.deinit();
        for ([_]u32{ 8192, 32768, 131072, 1_048_576 }) |context| {
            const l = try loop.CacheLayout.init(&s.c.text, &s.p, context);
            for (s.p.visits[0..s.p.n_visits]) |visit| {
                const layer = s.p.at(visit.layer);
                const geometry = if (layer.kind == .global)
                    attention.Layer.global(context)
                else
                    attention.Layer.sliding(s.c.text.window, @min(2048, context));
                try t.expectEqual(@as(u64, geometry.ring), ring(layer, l.at(visit.cache_slot)));
                try t.expectEqual(geometry.cacheBytes(layer.heads.kv), l.at(visit.cache_slot).kv_bytes / 2);
            }
        }
    }
}

test "hip snapshot walk: the bytes at full context on Mini and tiny-inkling2-mini" {
    const want = [2][4]u64{
        .{ 439_877_632, 1_245_184_000, 4_466_409_472, 34_531_180_544 },
        .{ 45_562_880, 171_392_000, 674_708_480, 5_372_328_960 },
    };
    for ([_][]const u8{ config_test.mini, config_test.tiny_mini }, want) |json, row| {
        var s: Shape = undefined;
        try s.init(json);
        defer s.arena.deinit();
        for ([_]u32{ 8192, 32768, 131072, 1_048_576 }, row) |context, bytes_want| {
            const l = try loop.CacheLayout.init(&s.c.text, &s.p, context);
            try t.expectEqual(bytes_want, bytes(&s.c.text, &s.p, &l, context));
            try t.expect(bytes(&s.c.text, &s.p, &l, context) < loop.snapshotBytes(&l)); // compact, not the whole layout
        }
    }
}

test "hip snapshot walk: Mini's compact snapshot is 171,442,176 B plus 32,768 B a position once the window is full" {
    var s: Shape = undefined;
    try s.init(config_test.mini);
    defer s.arena.deinit();
    const l = try loop.CacheLayout.init(&s.c.text, &s.p, 8192);
    try t.expectEqual(@as(u64, 3_833_856), l.bytes - l.at(0).conv_offset);
    try t.expectEqual(@as(u64, 3_833_856), bytes(&s.c.text, &s.p, &l, 0));
    try t.expectEqual(@as(u64, 3_833_856 + 100 * 48 * 2 * 2048), bytes(&s.c.text, &s.p, &l, 100));
    for ([_]u64{ 1023, 1024, 5000, 8192 }) |at| try t.expectEqual(171_442_176 + at * 32_768, bytes(&s.c.text, &s.p, &l, at));
}

test "hip snapshot walk: tiny-inkling2-mini's pieces split at the ring wrap and tile the snapshot" {
    var s: Shape = undefined;
    try s.init(config_test.tiny_mini);
    defer s.arena.deinit();
    const l = try loop.CacheLayout.init(&s.c.text, &s.p, 8192);
    const at: u64 = 2176 + 50; // past the sliding ring of 2,176 positions: the last 127 wrap after 77
    var got: Pieces = .{};
    defer got.list.deinit(t.allocator);
    const total = try walk(&s.c.text, &s.p, &l, at, &got);
    try t.expectEqual(bytes(&s.c.text, &s.p, &l, at), total);
    // 25 sliding visits x 2 halves x 2 heads x 2 runs, 5 global visits x 2 x 2 x 1 run, then the conv region
    try t.expectEqual(@as(usize, 25 * 2 * 2 * 2 + 5 * 2 * 2 + 1), got.list.items.len);
    // visit 0 slides: K head 0 holds positions 2099..2225, rows 2099..2175 then 0..49
    const v0 = l.at(0);
    try t.expectEqual(Piece{ .slot = v0.kv_offset + 2099 * 256, .saved = 0, .len = 77 * 256 }, got.list.items[0]);
    try t.expectEqual(Piece{ .slot = v0.kv_offset, .saved = 77 * 256, .len = 50 * 256 }, got.list.items[1]);
    // K head 1 starts one ring of 2,176 rows later; V starts half the visit's bytes in
    try t.expectEqual(v0.kv_offset + 2176 * 256 + 2099 * 256, got.list.items[2].slot);
    try t.expectEqual(v0.kv_offset + v0.kv_bytes / 2 + 2099 * 256, got.list.items[4].slot);
    // visit 5 is global: one run per head from position 0, its ring the 8,192 context
    var global_at: usize = 0;
    for (s.p.visits[0..5]) |visit| global_at += if (s.p.at(visit.layer).kind == .global) 4 else 8;
    try t.expectEqual(s.p.at(s.p.visits[5].layer).kind, .global);
    const v5 = l.at(5);
    try t.expectEqual(v5.kv_offset, got.list.items[global_at].slot);
    try t.expectEqual(at * 256, got.list.items[global_at].len);
    try t.expectEqual(v5.kv_offset + 8192 * 256, got.list.items[global_at + 1].slot);
    // the pieces tile the snapshot in order, no gap, no overlap; the last is every conv state
    var off: u64 = 0;
    for (got.list.items) |p| {
        try t.expectEqual(off, p.saved);
        off += p.len;
    }
    try t.expectEqual(total, off);
    const last = got.list.items[got.list.items.len - 1];
    try t.expectEqual(Piece{ .slot = l.at(0).conv_offset, .saved = total - 368_640, .len = 368_640 }, last);
}

test "hip snapshot walk: below the window every sliding position is kept, in one run" {
    var s: Shape = undefined;
    try s.init(config_test.tiny_mini);
    defer s.arena.deinit();
    const l = try loop.CacheLayout.init(&s.c.text, &s.p, 4096);
    var got: Pieces = .{};
    defer got.list.deinit(t.allocator);
    _ = try walk(&s.c.text, &s.p, &l, 100, &got);
    try t.expectEqual(@as(usize, 30 * 2 * 2 + 1), got.list.items.len);
    try t.expectEqual(Piece{ .slot = l.at(0).kv_offset, .saved = 0, .len = 100 * 256 }, got.list.items[0]);
}
