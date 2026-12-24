//! 0-ULP proof: a tiled matmul run in raster order writes the same bytes as row-major order and a plain loop.
const std = @import("std");
const raster = @import("raster.zig");
const tiles = @import("tiles.zig");

const Kind = enum { f16, bf16, f32 };
const sentinel: u32 = 0x7fc0_dead; // a quiet NaN no product writes, left by a tile no CTA computed

fn widen(comptime kind: Kind, bits: u32) f32 {
    return switch (kind) {
        .f16 => @floatCast(@as(f16, @bitCast(@as(u16, @truncate(bits))))),
        .bf16 => @bitCast(bits << 16),
        .f32 => @bitCast(bits),
    };
}

/// Inputs for one kind: wide exponents plus NaN, Inf, subnormals, and -0.0.
fn fill(comptime kind: Kind, rand: std.Random, out: []u32, specials_every: usize) void {
    const specials = switch (kind) {
        .f16 => [_]u32{ 0x7e00, 0x7c00, 0xfc00, 0x0001, 0x83ff, 0x8000, 0x0000, 0x7d55 },
        .bf16 => [_]u32{ 0x7fc0, 0x7f80, 0xff80, 0x0001, 0x807f, 0x8000, 0x0000, 0x7fa1 },
        .f32 => [_]u32{ 0x7fc0_0000, 0x7f80_0000, 0xff80_0000, 0x0000_0001, 0x807f_ffff, 0x8000_0000, 0, 0x7fa0_0001 },
    };
    for (out, 0..) |*x, i| {
        if (specials_every != 0 and i % specials_every == 0) {
            x.* = specials[rand.uintLessThan(usize, specials.len)];
            continue;
        }
        const v = (rand.float(f32) * 2 - 1) * std.math.pow(f32, 2, @floatFromInt(rand.intRangeAtMost(i32, -9, 9)));
        x.* = switch (kind) {
            .f16 => @as(u16, @bitCast(@as(f16, @floatCast(v)))),
            .bf16 => @as(u32, @bitCast(v)) >> 16,
            .f32 => @bitCast(v),
        };
    }
}

/// One output element: K in ascending k_tile steps, each step summed on its own, then added to the total.
fn dot(comptime kind: Kind, a: []const u32, b: []const u32, n: usize, k: usize, k_tile: usize, i: usize, j: usize) u32 {
    var acc: f32 = 0;
    var k0: usize = 0;
    while (k0 < k) : (k0 += k_tile) {
        var part: f32 = 0;
        var kk = k0;
        while (kk < @min(k, k0 + k_tile)) : (kk += 1) part += widen(kind, a[i * k + kk]) * widen(kind, b[kk * n + j]);
        acc += part;
    }
    return @bitCast(acc);
}

const Gemm = struct { m: usize, n: usize, k: usize, a: []const u32, b: []const u32 };

/// Every CTA in launch order computes its tile; fails if any element is written twice.
fn launch(comptime kind: Kind, g: Gemm, s: tiles.Shape, r: raster.Raster, k_tile: u32, c: []u32, hits: []u8) !void {
    @memset(c, sentinel);
    @memset(hits, 0);
    var cta: u64 = 0;
    while (cta < r.tiles()) : (cta += 1) {
        const t = r.tileOf(cta);
        const m0 = @as(usize, t.m) * s.bm;
        const n0 = @as(usize, t.n) * s.bn;
        for (m0..@min(g.m, m0 + s.bm)) |i| for (n0..@min(g.n, n0 + s.bn)) |j| {
            if (hits[i * g.n + j] != 0) return error.ElementTwice;
            hits[i * g.n + j] = 1;
            c[i * g.n + j] = dot(kind, g.a, g.b, g.n, g.k, k_tile, i, j);
        };
    }
}

fn reference(comptime kind: Kind, g: Gemm, k_tile: u32, c: []u32) void {
    for (0..g.m) |i| for (0..g.n) |j| {
        c[i * g.n + j] = dot(kind, g.a, g.b, g.n, g.k, k_tile, i, j);
    };
}

/// Output rounded to the input's own width: f16 by cast, bf16 to nearest even, NaN kept quiet.
fn narrow(comptime kind: Kind, bits: u32) u32 {
    const x: f32 = @bitCast(bits);
    return switch (kind) {
        .f16 => @as(u16, @bitCast(@as(f16, @floatCast(x)))),
        .bf16 => if (std.math.isNan(x)) (bits >> 16) | 0x40 else (bits + 0x7fff + ((bits >> 16) & 1)) >> 16,
        .f32 => bits,
    };
}

fn expectSameBytes(comptime kind: Kind, want: []const u32, got: []const u32) !void {
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) return error.NotBitExact;
    for (want, got) |w, x| if (narrow(kind, w) != narrow(kind, x)) return error.NotBitExact;
}

const Size = struct { m: usize, n: usize, k: usize };
/// A launch to prove and the K step its caller asked for, which the reference sums in.
const Run = struct { plan: tiles.Plan, k_tile: u32 };

fn proveKind(comptime kind: Kind, gpa: std.mem.Allocator, z: Size, runs: []const Run) !void {
    const m = z.m;
    const n = z.n;
    const k = z.k;
    var prng = std.Random.DefaultPrng.init(0xe4ac7 + m * 31 + n);
    const a = try gpa.alloc(u32, m * k);
    defer gpa.free(a);
    const b = try gpa.alloc(u32, k * n);
    defer gpa.free(b);
    fill(kind, prng.random(), a, 0);
    fill(kind, prng.random(), b, 0);
    fill(kind, prng.random(), a[0 .. @min(m - 1, 3) * k], 7); // rows of NaN, Inf, subnormals and -0.0, one clean
    if (m == 1) for (0..k) |kk| fill(kind, prng.random(), b[kk * n ..][0..3], 2); // specials in B
    const want = try gpa.alloc(u32, m * n);
    defer gpa.free(want);
    const plain = try gpa.alloc(u32, m * n);
    defer gpa.free(plain);
    const got = try gpa.alloc(u32, m * n);
    defer gpa.free(got);
    const hits = try gpa.alloc(u8, m * n);
    defer gpa.free(hits);
    const g = Gemm{ .m = m, .n = n, .k = k, .a = a, .b = b };
    for (runs) |run| {
        const p = run.plan;
        reference(kind, g, run.k_tile, want);
        try launch(kind, g, p.shape, raster.Raster.rowMajor(p.raster.grid_m, p.raster.grid_n), p.k_tile, plain, hits);
        try launch(kind, g, p.shape, p.raster, p.k_tile, got, hits);
        try expectSameBytes(kind, want, plain);
        try expectSameBytes(kind, want, got);
        // the check can see K order: summing in other steps changes some element's bits
        reference(kind, g, run.k_tile + 1, plain);
        try std.testing.expect(!std.mem.eql(u32, want, plain));
    }
}

fn prove(gpa: std.mem.Allocator, m: usize, n: usize, k: usize, runs: []const Run) !void {
    const z = Size{ .m = m, .n = n, .k = k };
    try proveKind(.f16, gpa, z, runs);
    try proveKind(.bf16, gpa, z, runs);
    try proveKind(.f32, gpa, z, runs);
}

test "cta exact: every strip width on odd small grids is bit-identical to row-major for f16, bf16 and f32" {
    const Case = struct { m: usize, n: usize, k: usize, bm: u32, bn: u32 };
    const cases = [_]Case{
        .{ .m = 37, .n = 53, .k = 96, .bm = 8, .bn = 8 },
        .{ .m = 1, .n = 61, .k = 77, .bm = 4, .bn = 16 },
        .{ .m = 97, .n = 31, .k = 40, .bm = 16, .bn = 4 },
        .{ .m = 64, .n = 128, .k = 33, .bm = 16, .bn = 16 },
    };
    for (cases) |c| {
        const s = tiles.Shape{ .bm = c.bm, .bn = c.bn };
        const gm = tiles.gridM(c.m, s);
        const gn = tiles.gridN(c.n, s);
        var runs: [64]Run = undefined;
        var count: usize = 0;
        var g: u32 = 1;
        while (g <= gn) : (g += 1) {
            const p = tiles.Plan{ .shape = s, .raster = raster.Raster.init(gm, gn, g), .k_tile = 8 + g % 5 };
            runs[count] = .{ .plan = p, .k_tile = p.k_tile };
            count += 1;
        }
        try prove(std.testing.allocator, c.m, c.n, c.k, runs[0..count]);
    }
}

test "cta exact: planned weight-stationary launches on 20 and 48 SMs are bit-identical for f16, bf16 and f32" {
    const Case = struct { m: usize, n: usize, d: tiles.Device };
    const cases = [_]Case{
        .{ .m = 130, .n = 3000, .d = .{ .sms = 20 } },
        .{ .m = 262, .n = 2359, .d = tiles.devices.gb10 },
    };
    for (cases) |c| {
        const p = tiles.plan(c.m, c.n, 16, c.d, .{});
        try std.testing.expect(p.raster.group < p.raster.grid_n); // a real swizzle, not row-major again
        try prove(std.testing.allocator, c.m, c.n, 32, &.{.{ .plan = p, .k_tile = 16 }});
    }
}
