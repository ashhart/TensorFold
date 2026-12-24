//! Planner proofs: no tail-wave regression against the static tile, less B traffic a wave, K split untouched.
const std = @import("std");
const raster = @import("raster.zig");
const tiles = @import("tiles.zig");

const named = [_]tiles.Device{ tiles.devices.gb10, tiles.devices.rtx5090, tiles.devices.rtx4090, tiles.devices.sm80 };

fn nextM(m: u64) u64 {
    return if (m < 64) m + 1 else if (m == 8192) 8193 else @min(8192, m + m / 8 + 3);
}

fn nextN(n: u64) u64 {
    return if (n == 32768) 32769 else @min(32768, n + n / 6 + 1);
}

fn expectNoTailRegression(d: tiles.Device) !void {
    var m: u64 = 1;
    while (m <= 8192) : (m = nextM(m)) {
        var n: u64 = 128;
        while (n <= 32768) : (n = nextN(n)) {
            const s = tiles.pickShape(m, n, d);
            try std.testing.expect(tiles.waves(m, n, s, d) <= tiles.waves(m, n, tiles.default_shape, d));
            try std.testing.expect(tiles.waveCost(m, n, s, d) <= tiles.waveCost(m, n, tiles.default_shape, d));
        }
    }
}

test "cta tiles: the picked shape never needs more waves or wave time than 128 x 128 on GB10, 5090, 4090, sm_80" {
    for (named) |d| {
        try expectNoTailRegression(d);
        try expectNoTailRegression(.{ .sms = d.sms, .ctas_per_sm = 2 });
    }
}

test "cta tiles: no tail-wave regression on any SM count from 20 to 170" {
    var sms: u32 = 20;
    while (sms <= 170) : (sms += 1) try expectNoTailRegression(.{ .sms = sms });
}

test "cta tiles: the planner strictly cuts wave time where the static tile quantizes badly" {
    const Case = struct { m: u64, n: u64, d: tiles.Device, waves: u64, default_waves: u64 };
    const cases = [_]Case{
        .{ .m = 1, .n = 4096, .d = tiles.devices.gb10, .waves = 1, .default_waves = 1 },
        .{ .m = 16, .n = 14336, .d = tiles.devices.rtx5090, .waves = 1, .default_waves = 1 },
        .{ .m = 2048, .n = 4096, .d = tiles.devices.rtx5090, .waves = 2, .default_waves = 4 },
        .{ .m = 8192, .n = 14336, .d = tiles.devices.rtx5090, .waves = 22, .default_waves = 43 },
        .{ .m = 4096, .n = 4096, .d = tiles.devices.rtx4090, .waves = 4, .default_waves = 8 },
    };
    for (cases) |c| {
        const s = tiles.pickShape(c.m, c.n, c.d);
        try std.testing.expectEqual(c.waves, tiles.waves(c.m, c.n, s, c.d));
        try std.testing.expectEqual(c.default_waves, tiles.waves(c.m, c.n, tiles.default_shape, c.d));
        try std.testing.expect(tiles.waveCost(c.m, c.n, s, c.d) < tiles.waveCost(c.m, c.n, tiles.default_shape, c.d));
    }
}

test "cta tiles: weight-stationary order moves fewer B tiles a wave on decode and prefill shapes" {
    const Case = struct { m: u64, n: u64, d: tiles.Device, b_tiles: u64, row_major_b_tiles: u64 };
    const cases = [_]Case{
        .{ .m = 256, .n = 32768, .d = tiles.devices.gb10, .b_tiles = 256, .row_major_b_tiles = 512 },
        .{ .m = 300, .n = 5000, .d = tiles.devices.gb10, .b_tiles = 40, .row_major_b_tiles = 104 },
        .{ .m = 1024, .n = 14336, .d = tiles.devices.gb10, .b_tiles = 56, .row_major_b_tiles = 448 },
        .{ .m = 2048, .n = 4096, .d = tiles.devices.rtx5090, .b_tiles = 17, .row_major_b_tiles = 32 },
        .{ .m = 8192, .n = 14336, .d = tiles.devices.rtx5090, .b_tiles = 212, .row_major_b_tiles = 1190 },
        .{ .m = 4096, .n = 4096, .d = tiles.devices.rtx4090, .b_tiles = 32, .row_major_b_tiles = 64 },
        .{ .m = 2048, .n = 11008, .d = tiles.devices.rtx4090, .b_tiles = 86, .row_major_b_tiles = 946 },
        .{ .m = 512, .n = 11008, .d = tiles.devices.sm80, .b_tiles = 43, .row_major_b_tiles = 86 },
    };
    for (cases) |c| {
        const p = tiles.plan(c.m, c.n, 64, c.d, .{});
        const plain = raster.Raster.rowMajor(p.raster.grid_m, p.raster.grid_n);
        const swz = p.raster.traffic(tiles.slots(c.d));
        const rm = plain.traffic(tiles.slots(c.d));
        try std.testing.expect(p.raster.group < p.raster.grid_n);
        try std.testing.expectEqual(c.b_tiles, swz.b_tiles);
        try std.testing.expectEqual(c.row_major_b_tiles, rm.b_tiles);
        const ab = @as(u64, p.shape.bm) * 2;
        const bb = @as(u64, p.shape.bn) * 2;
        try std.testing.expect(raster.trafficBytes(swz, ab, bb) < raster.trafficBytes(rm, ab, bb));
    }
}

test "cta tiles: one row of tiles (decode at M <= bm) keeps row-major order, which is already weight-stationary" {
    for (named) |d| {
        const p = tiles.plan(1, 32768, 64, d, .{});
        try std.testing.expectEqual(@as(u32, 1), p.raster.grid_m);
        try std.testing.expectEqual(p.raster.grid_n, p.raster.group);
    }
}

test "cta tiles: the plan returns the caller's K step for every shape and device" {
    var prng = std.Random.DefaultPrng.init(0x0c_7e57);
    const rand = prng.random();
    var i: usize = 0;
    while (i < 600) : (i += 1) {
        const d = tiles.Device{ .sms = rand.intRangeAtMost(u32, 20, 170) };
        const k_tile = rand.intRangeAtMost(u32, 1, 256);
        const p = tiles.plan(rand.intRangeAtMost(u64, 1, 8192), rand.intRangeAtMost(u64, 128, 32768), k_tile, d, .{});
        try std.testing.expectEqual(k_tile, p.k_tile);
    }
}

test "cta tiles: every candidate shape and the default are distinct, and the default is a candidate" {
    var found = false;
    for (tiles.shapes, 0..) |a, i| {
        if (std.meta.eql(a, tiles.default_shape)) found = true;
        for (tiles.shapes[i + 1 ..]) |b| try std.testing.expect(!std.meta.eql(a, b));
    }
    try std.testing.expect(found);
}
