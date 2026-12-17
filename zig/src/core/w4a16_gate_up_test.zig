//! W4A16 gate/up contract tests: decodes, K16 step rounding, refusals, and tiled sums against scalar sums.
const std = @import("std");
const w4 = @import("w4a16_gate_up.zig");

const t = std.testing;
const Shape = w4.Shape;

/// An E2M1 nibble's value from the format's table, independent of fp4pair's shift.
fn e2m1(n: u4) f64 {
    const mag = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    return (if (n & 8 != 0) @as(f64, -1) else 1) * mag[n & 7];
}

/// An E4M3 byte's value from sign, exponent (bias 7) and mantissa.
fn e4m3(b: u8) f64 {
    const sign: f64 = if (b & 0x80 != 0) -1 else 1;
    const e: i32 = (b >> 3) & 0xf;
    const m: f64 = @floatFromInt(b & 7);
    return sign * if (e == 0) std.math.ldexp(m / 8, -6) else std.math.ldexp(1 + m / 8, e - 7);
}

fn value(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

fn negative(h: u16) bool {
    return h & 0x8000 != 0;
}

test "W4A16 gate/up: E2M1 codes decode as fp4pair does: +0, -0, the 0.5 subnormal and +-6" {
    const want = [16]u16{ 0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0, 0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0 };
    for (0..16) |i| {
        const n: u4 = @intCast(i);
        try t.expectEqual(want[i], w4.codeBits(n));
        try t.expectEqual(e2m1(n), value(w4.codeBits(n)));
        try t.expectEqual(n & 8 != 0, negative(w4.codeBits(n)));
    }
}

test "W4A16 gate/up: every E4M3 scale decodes exactly, subnormals and 448 included; NaN bytes are refused" {
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        if (b & 0x7f == 0x7f) {
            try t.expectError(error.W4a16ScaleNan, w4.scaleBits(b));
            continue;
        }
        const h = try w4.scaleBits(b);
        try t.expectEqual(e4m3(b), value(h));
        try t.expectEqual(b & 0x80 != 0, negative(h));
    }
    try t.expectEqual(@as(f64, 448), value(try w4.scaleBits(0x7E)));
    try t.expectEqual(std.math.ldexp(@as(f64, 1), -9), value(try w4.scaleBits(0x01)));
    try t.expectEqual(std.math.ldexp(@as(f64, 7), -9), value(try w4.scaleBits(0x07)));
    try t.expectEqual(@as(f64, 1), value(try w4.scaleBits(0x38)));
}

test "W4A16 gate/up: a code times its block scale never rounds in bf16, for every code and finite scale" {
    var seen_min: f64 = std.math.inf(f64);
    var seen_max: f64 = 0;
    for (0..16) |c| for (0..256) |s| {
        const code: u4 = @intCast(c);
        const b: u8 = @intCast(s);
        if (b & 0x7f == 0x7f) {
            try t.expectError(error.W4a16ScaleNan, w4.weightBits(code, b));
            continue;
        }
        const exact = e2m1(code) * e4m3(b);
        const got = value(try w4.weightBits(code, b));
        try t.expectEqual(exact, got);
        if (exact != 0) seen_min = @min(seen_min, @abs(exact));
        seen_max = @max(seen_max, @abs(exact));
    };
    try t.expectEqual(std.math.ldexp(@as(f64, 1), -10), seen_min); // 0.5 x 2^-9: still a bf16 normal
    try t.expectEqual(@as(f64, 6 * 448), seen_max);
    try t.expectEqual(@as(u16, 0x8000), try w4.weightBits(8, 0x38)); // -0 code keeps its sign
    try t.expectEqual(@as(u16, 0x0000), try w4.weightBits(3, 0x00)); // a zero scale zeroes the block
}

test "W4A16 gate/up: fp32 to bf16 rounds to nearest, ties to even, and overflows to inf" {
    const cases = [_][2]u32{
        .{ 0x3F80_8000, 0x3F80 }, .{ 0x3F81_8000, 0x3F82 }, .{ 0x3F80_8001, 0x3F81 }, .{ 0x3F80_7FFF, 0x3F80 },
        .{ 0xBF81_8000, 0xBF82 }, .{ 0x7F7F_FFFF, 0x7F80 }, .{ 0x7F80_0000, 0x7F80 }, .{ 0x0000_8000, 0x0000 },
        .{ 0x0001_8000, 0x0002 }, .{ 0x8000_0000, 0x8000 },
    };
    for (cases) |c| try t.expectEqual(@as(u16, @intCast(c[1])), w4.bf16Bits(@bitCast(c[0])));
}

fn bf16Of(v: f64) u16 {
    const h = w4.bf16Bits(@floatCast(v));
    std.debug.assert(value(h) == v);
    return h;
}

/// One K16 step's operands: `x` and `w` as exact bf16 values, zero past the listed ones.
fn stepOf(acc: f32, xs: []const f64, ws: []const f64) f32 {
    var x: [w4.k_step]u16 = @splat(0);
    var w: [w4.k_step]u16 = @splat(0);
    for (xs, ws, 0..) |a, b, i| {
        x[i] = bf16Of(a);
        w[i] = bf16Of(b);
    }
    return w4.step(acc, &x, &w);
}

test "W4A16 gate/up: a K16 step rounds the exact sum of the accumulator and its products once" {
    const big = 0x1p24;
    // in one step +big, +1, -big is exactly 1; an fp32 chain would round big + 1 back to big and give 0
    try t.expectEqual(@as(f32, 1), stepOf(0, &.{ big, 1, -big }, &.{ 1, 1, 1 }));
    // across two steps the first rounds big + 1 to big (a tie, to even), so the second leaves 0
    const first = stepOf(0, &.{ big, 1 }, &.{ 1, 1 });
    try t.expectEqual(@as(f32, big), first);
    try t.expectEqual(@as(f32, 0), stepOf(first, &.{-big}, &.{1}));
    // ties go to even: big + 3 lies between big + 2 and big + 4
    try t.expectEqual(@as(f32, big + 4), stepOf(0, &.{ big, 2, 1 }, &.{ 1, 1, 1 }));
    try t.expectEqual(@as(f32, big + 4), stepOf(big + 2, &.{1}, &.{1}));
    try t.expectEqual(@as(f32, big + 2), stepOf(big, &.{ 1, 0.5, 0.5 }, &.{ 1, 1, 1 }));
    // the order of products inside a step does not matter
    try t.expectEqual(@as(f32, 1), stepOf(0, &.{ -big, 1, big }, &.{ 1, 1, 1 }));
    try t.expectEqual(@as(f32, 0), stepOf(0, &.{ 0, -0.0 }, &.{ -6, 6 }));
    try t.expect(!std.math.signbit(stepOf(0, &.{-0.0}, &.{6})));
}

test "W4A16 gate/up: sticky bits below fp32's subnormal step, ties to even, overflow to inf, and inf kept" {
    var x: [w4.k_step]u16 = @splat(0);
    var w: [w4.k_step]u16 = @splat(0);
    x[0] = 0x0001; // 2^-133 x 2^-17: 2^-150, half of fp32's smallest step
    w[0] = 0x3700;
    try t.expectEqual(@as(f32, 0x1p-148), w4.step(0x1p-148, &x, &w)); // a tie: 2^-148 is even
    try t.expectEqual(@as(f32, 0x1p-148), w4.step(0x1p-149, &x, &w)); // a tie: 2^-149 is odd, so up
    x[1] = 0x0001; // 2^-133 x 2^-133: 2^-266, far below the step, yet it breaks the tie
    w[1] = 0x0001;
    try t.expectEqual(@as(f32, 0x3p-149), w4.step(0x1p-148, &x, &w));
    x[0] = 0;
    try t.expectEqual(@as(f32, 0), w4.step(0, &x, &w)); // 2^-266 alone rounds to +0
    try t.expect(!std.math.signbit(w4.step(0, &x, &w)));
    x[2] = 0x8001;
    w[2] = 0x0001;
    try t.expect(!std.math.signbit(w4.step(0, &x, &w))); // an exact zero sum is +0
    const most = std.math.floatMax(f32);
    try t.expectEqual(most, stepOf(most, &.{0x1p102}, &.{1})); // under half an ulp
    try t.expectEqual(std.math.inf(f32), stepOf(most, &.{0x1p103}, &.{1})); // a tie: the even neighbour is 2^128
    try t.expectEqual(-std.math.inf(f32), stepOf(-most, &.{-0x1p104}, &.{1}));
    try t.expectEqual(std.math.inf(f32), stepOf(std.math.inf(f32), &.{-0x1p120}, &.{448}));
}

const Fixture = struct {
    s: Shape,
    ldx: usize,
    x: []u16,
    codes: []u8,
    scales: []u8,
    words: []u32,
    tiles: []u8,

    fn init(a: std.mem.Allocator, s: Shape, ldx: usize, seed: u64) !Fixture {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const f: Fixture = .{
            .s = s,
            .ldx = ldx,
            .x = try a.alloc(u16, (s.rows - 1) * ldx + s.k),
            .codes = try a.alloc(u8, s.codeBytes()),
            .scales = try a.alloc(u8, s.scaleBytes()),
            .words = try a.alloc(u32, s.words()),
            .tiles = try a.alloc(u8, s.tileBytes()),
        };
        r.bytes(f.codes);
        for (f.scales) |*b| b.* = switch (r.uintLessThan(u8, 8)) {
            0 => r.uintLessThan(u8, 8), // zero and subnormal scales
            1 => 0x7E, // the largest
            else => 0x20 + r.uintLessThan(u8, 0x30),
        };
        for (f.x, 0..) |*h, i| {
            const col = i % ldx;
            // in-row values span most of bf16's finite range; the stride's padding holds NaN, never read
            h.* = if (col >= s.k) 0x7FC0 else switch (r.uintLessThan(u8, 6)) {
                0 => r.int(u16) & 0x807F, // subnormals and zeros
                1 => (r.int(u16) & 0x80FF) | 0x3F00,
                else => (r.int(u16) & 0x807F) | (@as(u16, 0x70 + r.uintLessThan(u8, 0x20)) << 7),
            };
        }
        try w4.pack(s, f.codes, f.scales, f.words, f.tiles);
        return f;
    }

    fn deinit(f: Fixture, a: std.mem.Allocator) void {
        a.free(f.x);
        a.free(f.codes);
        a.free(f.scales);
        a.free(f.words);
        a.free(f.tiles);
    }
};

fn expectSameBits(a: []const f32, b: []const f32) !void {
    for (a, b) |p, q| try t.expectEqual(@as(u32, @bitCast(p)), @as(u32, @bitCast(q)));
}

test "W4A16 gate/up: tiled sums equal scalar sums bit for bit on ragged rows, features and K" {
    const a = t.allocator;
    const shapes = [_]Shape{
        .{ .rows = 1, .n = 1, .k = 64 },    .{ .rows = 3, .n = 63, .k = 128 },  .{ .rows = 5, .n = 64, .k = 64 },
        .{ .rows = 2, .n = 65, .k = 192 },  .{ .rows = 7, .n = 130, .k = 320 }, .{ .rows = 4, .n = 128, .k = 64 },
        .{ .rows = 1, .n = 257, .k = 128 },
    };
    for (shapes, 0..) |s, i| {
        const f = try Fixture.init(a, s, s.k + 8 * (i % 3), 0x7431 + i);
        defer f.deinit(a);
        const scalar = try a.alloc(f32, s.rows * s.n);
        defer a.free(scalar);
        const tiled = try a.alloc(f32, s.rows * s.n);
        defer a.free(tiled);
        try w4.sumsScalar(s, f.x, f.ldx, f.codes, f.scales, scalar);
        @memset(tiled, std.math.nan(f32));
        try w4.sumsTiled(s, f.x, f.ldx, f.words, f.tiles, tiled);
        try expectSameBits(scalar, tiled);
        for (scalar) |v| try t.expect(!std.math.isNan(v));
    }
}

/// An independent oracle for small integer data: sums in units of 2^-14, each K16 step rounded once through f64.
fn integerSums(s: Shape, x: []const i64, codes: []const u8, scales: []const u8, out: []f32) void {
    for (0..s.rows) |m| for (0..s.n) |r| {
        var acc: f32 = 0;
        for (0..s.k / w4.k_step) |st| {
            var units: i64 = @intFromFloat(@as(f64, acc) * 0x1p14);
            for (0..w4.k_step) |j| {
                const i = st * w4.k_step + j;
                const byte = codes[r * (s.k / 2) + i / 2];
                const nib: u4 = @truncate(if (i & 1 == 0) byte else byte >> 4);
                const wv = e2m1(nib) * e4m3(scales[r * (s.k / 16) + st]); // a multiple of 2^-10
                units += x[m * s.k + i] * @as(i64, @intFromFloat(wv * 0x1p10));
            }
            acc = @floatCast(@as(f64, @floatFromInt(units)) * 0x1p-14);
        }
        out[m * s.n + r] = acc;
    };
}

test "W4A16 gate/up: scalar sums match an integer oracle on 2^-4-grid activations" {
    const a = t.allocator;
    const s: Shape = .{ .rows = 6, .n = 40, .k = 256 };
    var f = try Fixture.init(a, s, s.k, 99);
    defer f.deinit(a);
    var prng = std.Random.DefaultPrng.init(5);
    const xi = try a.alloc(i64, s.rows * s.k);
    defer a.free(xi);
    for (xi, f.x) |*q, *h| {
        q.* = prng.random().intRangeAtMost(i64, -255, 255); // |x| < 16 on a 2^-4 grid: exact in bf16
        h.* = bf16Of(@as(f64, @floatFromInt(q.*)) * 0x1p-4);
    }
    const want = try a.alloc(f32, s.rows * s.n);
    defer a.free(want);
    const got = try a.alloc(f32, s.rows * s.n);
    defer a.free(got);
    integerSums(s, xi, f.codes, f.scales, want);
    try w4.sumsScalar(s, f.x, s.k, f.codes, f.scales, got);
    try expectSameBits(want, got);
}

test "W4A16 gate/up: K must be whole 64-input tiles; empty and oversized shapes are refused" {
    for ([_]usize{ 16, 32, 48, 80, 96, 112, 5120 + 16, 5120 - 32, 17408 + 48 }) |k|
        try t.expectError(error.W4a16NonMultipleK, (Shape{ .rows = 1, .n = 128, .k = k }).check());
    for ([_]usize{ 64, 128, 5120, 17408 }) |k| try (Shape{ .rows = 1, .n = 128, .k = k }).check();
    try t.expectError(error.W4a16Shape, (Shape{ .rows = 0, .n = 1, .k = 64 }).check());
    try t.expectError(error.W4a16Shape, (Shape{ .rows = 1, .n = 0, .k = 64 }).check());
    try t.expectError(error.W4a16Shape, (Shape{ .rows = 1, .n = 1, .k = 0 }).check());
    const big: usize = std.math.maxInt(i32);
    try t.expectError(error.W4a16Shape, (Shape{ .rows = big + 1, .n = 1, .k = 64 }).check());
    try t.expectError(error.W4a16Shape, (Shape{ .rows = 1, .n = big - 63, .k = 64 }).check()); // padded past i32
    try (Shape{ .rows = big, .n = big - 127, .k = 64 }).check();
    const x: [64]u16 = @splat(0);
    const codes: [24]u8 = @splat(0);
    const scales: [3]u8 = @splat(0);
    var out: [1]f32 = undefined;
    try t.expectError(error.W4a16NonMultipleK, w4.sumsScalar(.{ .rows = 1, .n = 1, .k = 48 }, &x, 48, &codes, &scales, &out));
}

test "W4A16 gate/up: pairs need one shape in whole 128-feature tiles; global scales must be finite and nonzero" {
    const s: Shape = .{ .rows = 4, .n = 256, .k = 64 };
    try w4.checkPair(s, s);
    try t.expectError(error.W4a16Pair, w4.checkPair(s, .{ .rows = 4, .n = 384, .k = 64 }));
    try t.expectError(error.W4a16Pair, w4.checkPair(s, .{ .rows = 4, .n = 256, .k = 128 }));
    try t.expectError(error.W4a16Pair, w4.checkPair(s, .{ .rows = 3, .n = 256, .k = 64 }));
    for ([_]usize{ 64, 130, 192, 17408 + 64 }) |n| {
        const odd: Shape = .{ .rows = 4, .n = n, .k = 64 };
        try t.expectError(error.W4a16Pair, w4.checkPair(odd, odd));
    }
    try t.expectError(error.W4a16NonMultipleK, w4.checkPair(.{ .rows = 4, .n = 256, .k = 32 }, .{ .rows = 4, .n = 256, .k = 32 }));
    for ([_]f32{ 0, -0.0, std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32) }) |g|
        try t.expectError(error.W4a16Global, w4.checkGlobal(g));
    try w4.checkGlobal(-0.5);
    try w4.checkGlobal(0x1p-149);
}

test {
    _ = @import("w4a16_gate_up_layout_test.zig");
}
