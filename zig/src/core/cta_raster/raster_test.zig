//! Raster proofs: tile bijection for every grid and strip width, inverse, and exact traffic.
const std = @import("std");
const raster = @import("raster.zig");
const tiles = @import("tiles.zig");
const Raster = raster.Raster;

/// Fails unless the CTAs 0..tiles()-1 map onto the grid one to one, each tile mapping back to its CTA.
pub fn expectBijection(gpa: std.mem.Allocator, r: Raster) !void {
    var seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, @intCast(r.tiles()));
    defer seen.deinit(gpa);
    var cta: u64 = 0;
    while (cta < r.tiles()) : (cta += 1) {
        const t = r.tileOf(cta);
        if (t.m >= r.grid_m or t.n >= r.grid_n) return error.TileOutOfGrid;
        const at: usize = @intCast(@as(u64, t.m) * r.grid_n + t.n);
        if (seen.isSet(at)) return error.TileTwice;
        seen.set(at);
        if (r.ctaOf(t) != cta) return error.InverseMismatch;
    }
    if (seen.count() != r.tiles()) return error.TileDropped;
}

/// Unique rows and columns the CTAs lo..hi-1 touch, counted one tile at a time.
fn bruteWindow(gpa: std.mem.Allocator, r: Raster, lo: u64, hi: u64) !raster.Traffic {
    var rows = try std.DynamicBitSetUnmanaged.initEmpty(gpa, r.grid_m);
    defer rows.deinit(gpa);
    var cols = try std.DynamicBitSetUnmanaged.initEmpty(gpa, r.grid_n);
    defer cols.deinit(gpa);
    var cta = lo;
    while (cta < hi) : (cta += 1) {
        const t = r.tileOf(cta);
        rows.set(t.m);
        cols.set(t.n);
    }
    return .{ .a_tiles = rows.count(), .b_tiles = cols.count() };
}

fn bruteTraffic(gpa: std.mem.Allocator, r: Raster, slots: u64) !raster.Traffic {
    var t: raster.Traffic = .{};
    var lo: u64 = 0;
    while (lo < r.tiles()) : (lo += slots) {
        const w = try bruteWindow(gpa, r, lo, @min(r.tiles(), lo + slots));
        t.a_tiles += w.a_tiles;
        t.b_tiles += w.b_tiles;
    }
    return t;
}

test "cta raster: every grid up to 24 x 24 with every strip width visits each tile exactly once" {
    var gm: u32 = 1;
    while (gm <= 24) : (gm += 1) {
        var gn: u32 = 1;
        while (gn <= 24) : (gn += 1) {
            var g: u32 = 1;
            while (g <= gn) : (g += 1) try expectBijection(std.testing.allocator, Raster.init(gm, gn, g));
        }
    }
}

test "cta raster: strip widths outside 1..grid_n clamp, and grid_n is plain row-major order" {
    try std.testing.expectEqual(@as(u32, 1), Raster.init(5, 7, 0).group);
    try std.testing.expectEqual(@as(u32, 7), Raster.init(5, 7, 99).group);
    const r = Raster.rowMajor(5, 7);
    var cta: u64 = 0;
    while (cta < r.tiles()) : (cta += 1) {
        const t = r.tileOf(cta);
        try std.testing.expectEqual(cta / 7, t.m);
        try std.testing.expectEqual(cta % 7, t.n);
    }
}

test "cta raster: fuzzed prime, odd and ragged grids up to 512 x 512 are bijections" {
    var prng = std.Random.DefaultPrng.init(0x7a11_c0de);
    const rand = prng.random();
    const edges = [_]u32{ 1, 2, 3, 7, 31, 61, 127, 251, 257, 331, 509, 512 };
    var i: usize = 0;
    while (i < 160) : (i += 1) {
        const gm = if (i % 2 == 0) edges[rand.uintLessThan(usize, edges.len)] else rand.intRangeAtMost(u32, 1, 512);
        const gn = if (i % 3 == 0) edges[rand.uintLessThan(usize, edges.len)] else rand.intRangeAtMost(u32, 1, 512);
        try expectBijection(std.testing.allocator, Raster.init(gm, gn, rand.intRangeAtMost(u32, 1, gn)));
    }
}

test "cta raster: planned grids for M 1..8192, N 128..32768 on 20..170 SMs are bijections" {
    var prng = std.Random.DefaultPrng.init(0x5eed_0170);
    const rand = prng.random();
    var i: usize = 0;
    while (i < 400) : (i += 1) {
        const sms = rand.intRangeAtMost(u32, 20, 170);
        const d = tiles.Device{ .sms = sms, .ctas_per_sm = rand.intRangeAtMost(u32, 1, 2) };
        const p = tiles.plan(rand.intRangeAtMost(u64, 1, 8192), rand.intRangeAtMost(u64, 128, 32768), 64, d, .{});
        try expectBijection(std.testing.allocator, p.raster);
    }
}

test "cta raster: closed-form wave traffic equals a tile-by-tile count" {
    var prng = std.Random.DefaultPrng.init(0xb10c_5);
    const rand = prng.random();
    var i: usize = 0;
    while (i < 1500) : (i += 1) {
        const gm = rand.intRangeAtMost(u32, 1, 40);
        const gn = rand.intRangeAtMost(u32, 1, 70);
        const r = Raster.init(gm, gn, rand.intRangeAtMost(u32, 1, gn));
        const slots = rand.intRangeAtMost(u64, 1, 180);
        const want = try bruteTraffic(std.testing.allocator, r, slots);
        try std.testing.expectEqualDeep(want, r.traffic(slots));
    }
}

test "cta raster: the chosen strip width never moves more L2 bytes than row-major" {
    var prng = std.Random.DefaultPrng.init(0x12_ba57);
    const rand = prng.random();
    var i: usize = 0;
    while (i < 1200) : (i += 1) {
        const gm = rand.intRangeAtMost(u32, 1, 64);
        const gn = rand.intRangeAtMost(u32, 1, 128);
        const slots = rand.intRangeAtMost(u64, 20, 170);
        const ab = rand.intRangeAtMost(u64, 16, 512);
        const bb = rand.intRangeAtMost(u64, 16, 512);
        const g = raster.bestGroup(gm, gn, slots, ab, bb);
        const chosen = raster.trafficBytes(Raster.init(gm, gn, g).traffic(slots), ab, bb);
        const plain = raster.trafficBytes(Raster.rowMajor(gm, gn).traffic(slots), ab, bb);
        try std.testing.expect(chosen <= plain);
        if (chosen == plain) try std.testing.expectEqual(gn, g);
    }
}
