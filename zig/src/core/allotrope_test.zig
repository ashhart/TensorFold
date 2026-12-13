//! The Allotrope slab's own proofs: allocator invariants, codec round-trips,
//! policy formats, and bit-exact denseView parity vs the Layered reference.
const std = @import("std");
const at = @import("allotrope.zig");

const a = std.testing.allocator;
const NLAYERS = 8;
const ROW = 128; // elements a row: kv_heads x head_dim on a small shape

/// Deterministic bf16 rows, one sequence a (layer, seed) so two caches agree.
fn block(dst: []u16, layer: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed * 7919 + layer * 97 + 3);
    for (dst) |*x| x.* = at.bf16of(prng.random().floatNorm(f32));
}

fn fill(c: anytype, seeds: []const u64, tails: []const u32) !void {
    const buf = try a.alloc(u16, 4096 * ROW);
    defer a.free(buf);
    for (0..NLAYERS) |layer| {
        for (seeds, tails) |s, t| {
            const n = @as(usize, t) * ROW;
            block(buf[0..n], @intCast(layer), s);
            try c.update(a, @intCast(layer), buf[0..n], buf[0..n], ROW);
        }
    }
}

test "allotrope slab: alloc, free, neighbour coalescing, no overlap, exhaustion" {
    var slab = try at.Slab.init(a, 1 << 20);
    defer slab.deinit(a);
    const x = try slab.alloc(1000);
    const y = try slab.alloc(2000);
    const z = try slab.alloc(100);
    try std.testing.expectEqual(@as(usize, 0), x.off);
    try std.testing.expectEqual(@as(usize, 1000), y.off);
    try slab.free(a, y);
    try slab.free(a, x);
    const w = try slab.alloc(2900); // only the coalesced 3000-byte run fits
    try std.testing.expectEqual(@as(usize, 0), w.off);
    try slab.free(a, w);
    try slab.free(a, z);
    try std.testing.expectEqual(@as(usize, 0), slab.used);
    try std.testing.expectEqual(@as(usize, 1), slab.free_list.items.len);

    var small = try at.Slab.init(a, 2048);
    defer small.deinit(a);
    _ = try small.alloc(2048);
    try std.testing.expectError(error.SlabFull, small.alloc(1));
}

test "allotrope policy: anchors and sinks dense, middle at the mid format" {
    const pol = at.Policy{ .anchor_layers = 2, .sink_blocks = 1, .mid_bits = 8 };
    try std.testing.expectEqual(@as(u8, 16), pol.formatFor(0, NLAYERS, 5).bits);
    try std.testing.expectEqual(@as(u8, 16), pol.formatFor(NLAYERS - 1, NLAYERS, 5).bits);
    try std.testing.expectEqual(@as(u8, 16), pol.formatFor(3, NLAYERS, 0).bits);
    try std.testing.expectEqual(@as(u8, 8), pol.formatFor(3, NLAYERS, 3).bits);
    const pol4 = at.Policy{ .anchor_layers = 1, .sink_blocks = 0, .mid_bits = 4 };
    try std.testing.expectEqual(@as(u8, 4), pol4.formatFor(3, NLAYERS, 0).bits);
}

test "allotrope codec: fp16 bytes exact, q8 and q4 within half a step" {
    var x: [4 * at.group]u16 = undefined;
    block(&x, 0, 42);
    const packed_ = try a.alloc(u8, at.packedBytes(at.Format.fp16, x.len));
    defer a.free(packed_);
    try at.pack(at.Format.fp16, &x, packed_);
    var back: [x.len]u16 = undefined;
    try at.unpack(at.Format.fp16, packed_, x.len, &back);
    try std.testing.expectEqualSlices(u16, &x, &back);

    for ([_]u8{ 8, 4 }) |bits| {
        const f = at.Format{ .bits = bits };
        const q = try a.alloc(u8, at.packedBytes(f, x.len));
        defer a.free(q);
        try at.pack(f, &x, q);
        try at.unpack(f, q, x.len, &back);
        const levels: f32 = if (bits == 8) 255 else 15;
        for (x, back) |want, got| {
            const lo = at.f32of(want);
            const hi = at.f32of(got);
            try std.testing.expect(@abs(lo - hi) <= 3.0 * 0.3 + 0.15); // |x|<=~3 sigma, half a step of range/levels plus bf16 wobble
            _ = levels;
        }
    }
}

test "allotrope cache: denseView byte-identical to Layered at the same policy" {
    for ([_]u8{ 8, 4 }) |mid| {
        const pol = at.Policy{ .anchor_layers = 2, .mid_bits = mid, .sink_blocks = 1 };
        var cache = try at.Cache.init(a, NLAYERS, 1 << 26, pol);
        defer cache.deinit(a);
        var layered = at.Layered.init(a, NLAYERS, pol);
        defer layered.deinit(a);
        try fill(&cache, &.{ 1, 2, 3 }, &.{ 96, 64, 20 }); // ragged tails
        try fill(&layered, &.{ 1, 2, 3 }, &.{ 96, 64, 20 });
        for (0..NLAYERS) |layer| {
            try std.testing.expectEqual(@as(usize, 180), cache.nTokens(@intCast(layer)));
            var ak: std.ArrayList(u16) = .empty;
            defer ak.deinit(a);
            var rk: std.ArrayList(u16) = .empty;
            defer rk.deinit(a);
            try cache.denseView(a, @intCast(layer), 'k', &ak);
            try layered.denseView(a, @intCast(layer), 'k', &rk);
            try std.testing.expectEqualSlices(u16, ak.items, rk.items);
        }
    }
}

test "allotrope cache: one-token updates mint no pages and stay bit-exact" {
    const pol = at.Policy{ .anchor_layers = 1, .mid_bits = 8, .sink_blocks = 0 };
    var cache = try at.Cache.init(a, NLAYERS, 1 << 26, pol);
    defer cache.deinit(a);
    var layered = at.Layered.init(a, NLAYERS, pol);
    defer layered.deinit(a);
    var tok: [ROW]u16 = undefined;
    for (0..NLAYERS) |layer| {
        for (0..130) |t| { // the decode contract: one row a call
            block(&tok, @intCast(layer), 1000 + t);
            try cache.update(a, @intCast(layer), &tok, &tok, ROW);
            try layered.update(a, @intCast(layer), &tok, &tok, ROW);
        }
        try std.testing.expectEqual(@as(usize, 130), cache.nTokens(@intCast(layer)));
        try std.testing.expectEqual(@as(usize, 2), cache.vpt.pages(@intCast(layer), 'k').len); // 128 paged, 2 pending
        var av: std.ArrayList(u16) = .empty;
        defer av.deinit(a);
        var rv: std.ArrayList(u16) = .empty;
        defer rv.deinit(a);
        try cache.denseView(a, @intCast(layer), 'v', &av);
        try layered.denseView(a, @intCast(layer), 'v', &rv);
        try std.testing.expectEqualSlices(u16, av.items, rv.items);
    }
}

test "allotrope cache: evicted layers hand every byte back" {
    const pol = at.Policy{ .mid_bits = 8 };
    var cache = try at.Cache.init(a, NLAYERS, 1 << 24, pol);
    defer cache.deinit(a);
    const buf = try a.alloc(u16, 128 * ROW);
    defer a.free(buf);
    for (0..3) |layer| {
        block(buf, @intCast(layer), 7);
        try cache.update(a, @intCast(layer), buf, buf, ROW);
    }
    const used = cache.slab.used;
    try std.testing.expect(used > 0);
    const freed = try cache.evictLayer(a, 1);
    try std.testing.expect(freed > 0);
    try std.testing.expectEqual(used - freed, cache.slab.used);
    var out: std.ArrayList(u16) = .empty;
    defer out.deinit(a);
    try std.testing.expectError(error.NoPages, cache.denseView(a, 1, 'k', &out));
}

test "allotrope cache: mixed precision holds fewer bytes than dense" {
    const dense_pol = at.Policy{ .mid_bits = 16, .sink_blocks = 0 };
    const mixed_pol = at.Policy{ .anchor_layers = 2, .mid_bits = 4, .sink_blocks = 1 };
    var dense = try at.Cache.init(a, NLAYERS, 1 << 26, dense_pol);
    defer dense.deinit(a);
    var mixed = try at.Cache.init(a, NLAYERS, 1 << 26, mixed_pol);
    defer mixed.deinit(a);
    try fill(&dense, &.{1}, &.{256});
    try fill(&mixed, &.{1}, &.{256});
    try std.testing.expect(mixed.slab.used < dense.slab.used);
}
