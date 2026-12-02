//! Shared W32 host model (HIP-RMS-W32, HIP-RETRIEVE-W32, HIP-ZETA-W32) for Inkling 2's loop and norm contracts.
const std = @import("std");
const bf = @import("bf16_round");
const core = @import("core");

/// Lanes of a W32 sum and elements of a chunk: element e goes to lane (e / 8) % 32.
pub const lanes = 32;
pub const chunk = 8;

/// A sum's order: the W32 baseline, or a control's (one serial unfused chain, butterfly reversed, unfused products).
pub const Order = enum { w32, serial, w32_desc, w32_unfused };

/// The longest chain of roundings in a W32 sum of n terms: n / 32 lane steps, then 5 butterfly adds.
pub fn depthW32(n: usize) usize {
    return n / lanes + 5;
}

/// Sum of a[e] * b[e] in `order`; W32: lane chains ascending from +0 by @mulAdd, then the xor butterfly 1, 2, 4, 8, 16.
pub fn sumIn(order: Order, a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len and a.len % (lanes * chunk) == 0);
    if (order == .serial) {
        var s: f32 = 0;
        for (a, b) |x, y| s = s + x * y;
        return s;
    }
    var v: [lanes]f32 = @splat(0);
    for (0..a.len / chunk) |c| for (c * chunk..(c + 1) * chunk) |e| {
        const l = c % lanes;
        v[l] = if (order == .w32_unfused) v[l] + a[e] * b[e] else @mulAdd(f32, a[e], b[e], v[l]);
    };
    const up = [5]usize{ 1, 2, 4, 8, 16 };
    const down = [5]usize{ 16, 8, 4, 2, 1 };
    for (if (order == .w32_desc) down else up) |o| {
        var n: [lanes]f32 = undefined;
        for (&n, 0..) |*x, l| x.* = v[l] + v[l ^ o];
        v = n;
    }
    return v[0];
}

/// HIP-RMS-W32 and HIP-RETRIEVE-W32's sum.
pub fn w32Sum(a: []const f32, b: []const f32) f32 {
    return sumIn(.w32, a, b);
}

/// rho's inverse from the sum of squares of a row of n: the mean, plus eps, then 1 / sqrt, each an fp32 step.
pub fn inverseAt(squares: f32, n: usize, eps: f32) f32 {
    const mean = squares / @as(f32, @floatFromInt(n));
    return 1 / @sqrt(mean + eps);
}

/// The dot order cell's terms: +1, +2^24, +1, -2^24 at elements 0, 8, 16 and 24 (lanes 0-3), every other term 0.
pub fn dotCell(q: []f32) void {
    @memset(q, 0);
    for ([4]usize{ 0, 8, 16, 24 }, [4]f32{ 1, 0x1p24, 1, -0x1p24 }) |e, v| q[e] = v;
}

/// The rho cell's row: 2^12, then ones (serial keeps only 2^24, W32 loses lane 0's other unit squares).
pub fn rhoCellBank(bank: []u16) void {
    @memset(bank, bf.bits(1));
    bank[0] = bf.bits(4096);
}

/// The two hidden sizes the cells run at: Inkling 2 Mini's and tiny-inkling2-mini's.
const widths = [_]usize{ 2304, 256 };

test "a W32 sum sends element e to lane (e / 8) % 32, each lane ascending, then the butterfly 1, 2, 4, 8, 16" {
    var a: [256]f32 = undefined;
    var ones: [256]f32 = @splat(1);
    for (&a, 0..) |*v, e| v.* = @floatFromInt(e);
    var lane: [lanes]f32 = @splat(0);
    for (a, 0..) |v, e| lane[(e / chunk) % lanes] = @mulAdd(f32, v, 1, lane[(e / chunk) % lanes]);
    var want: f32 = 0;
    for ([5]usize{ 1, 2, 4, 8, 16 }) |o| {
        var n: [lanes]f32 = undefined;
        for (&n, 0..) |*x, l| x.* = lane[l] + lane[l ^ o];
        lane = n;
    }
    want = lane[0];
    try std.testing.expectEqual(want, w32Sum(&a, &ones));
    try std.testing.expectEqual(@as(f32, 32640), w32Sum(&a, &ones));
}

test "the dot cell: W32 gives 1, one serial chain 0, the reversed butterfly 2" {
    inline for (widths) |H| {
        var q: [H]f32 = undefined;
        dotCell(&q);
        const one: [H]f32 = @splat(1);
        try std.testing.expectEqual(@as(f32, 1), sumIn(.w32, &q, &one));
        try std.testing.expectEqual(@as(f32, 0), sumIn(.serial, &q, &one));
        try std.testing.expectEqual(@as(f32, 2), sumIn(.w32_desc, &q, &one));
        try std.testing.expectEqual(@as(f32, 1), sumIn(.w32_unfused, &q, &one));
    }
}

test "the rho cell: W32 sums the squares to 2^24 + 31 x H / 32, one serial chain to 2^24, so the inverses differ" {
    inline for (widths) |H| {
        var bank: [H]u16 = undefined;
        rhoCellBank(&bank);
        var x: [H]f32 = undefined;
        for (&x, bank) |*v, b| v.* = bf.value(b);
        // lane 0 holds H / 32 squares: 2^24 absorbs its ones, the other 31 lanes keep theirs
        try std.testing.expectEqual(@as(f32, @floatFromInt((1 << 24) + 31 * (H / 32))), sumIn(.w32, &x, &x));
        try std.testing.expectEqual(@as(f32, 0x1p24), sumIn(.serial, &x, &x));
        try std.testing.expectEqual(sumIn(.w32, &x, &x), sumIn(.w32_desc, &x, &x));
        const eps: f32 = @floatCast(@as(f64, 1e-6));
        try std.testing.expect(inverseAt(sumIn(.w32, &x, &x), H, eps) != inverseAt(sumIn(.serial, &x, &x), H, eps));
    }
}

test "rho's inverse is 1 / sqrt(s / n + eps), each an fp32 step, and follows the eps it is given" {
    try std.testing.expectEqual(@as(f32, 1.0 / 32.0), inverseAt(1024 * 256, 256, 0));
    const s: f32 = 2304 * 1.5;
    const mean = s / 2304;
    try std.testing.expectEqual(1 / @sqrt(mean + 0.25), inverseAt(s, 2304, 0.25));
    try std.testing.expect(inverseAt(s, 2304, 0.25) != inverseAt(s, 2304, @floatCast(@as(f64, 1e-6))));
}

/// |W32 - exact| over |terms| for one row, and the fp32 bound for its depth (gamma(depth) plus float64's own error).
fn w32Miss(a: []const f32, b: []const f32) [2]f64 {
    var exact: f64 = 0;
    var mag: f64 = 0;
    for (a, b) |x, y| {
        const p = @as(f64, x) * @as(f64, y);
        exact += p;
        mag += @abs(p);
    }
    const allow = core.contract.spec.gamma(@floatFromInt(depthW32(a.len)), 0x1p-24) * mag + core.contract.spec.gamma(@floatFromInt(a.len), 0x1p-53) * mag;
    return .{ @abs(@as(f64, w32Sum(a, b)) - exact), allow };
}

test "W32 sums of 256, 512, 2,304 and 4,608 stay within fp32's bound for depth n / 32 + 5 against float64, random, wide and cancelling rows" {
    const H = 2304;
    var prng = std.Random.DefaultPrng.init(0x773332);
    const r = prng.random();
    var a: [2 * H]f32 = undefined;
    var b: [2 * H]f32 = undefined;
    var worst: f64 = 0;
    for (0..60) |trial| {
        for (&a, &b, 0..) |*x, *y, e| {
            x.* = switch (trial % 3) {
                0 => r.floatNorm(f32),
                1 => std.math.ldexp(r.floatNorm(f32), @as(i32, @intCast(r.uintLessThan(u32, 41))) - 20),
                else => if (e % 2 == 0) 1 + r.float(f32) * 0x1p-10 else -1 - r.float(f32) * 0x1p-10,
            };
            y.* = if (trial % 3 == 2) 1 else r.floatNorm(f32);
        }
        for ([4]usize{ 256, 512, H, 2 * H }) |n| {
            const miss, const allow = w32Miss(a[0..n], b[0..n]);
            try std.testing.expect(miss <= allow);
            worst = @max(worst, miss / allow);
        }
    }
    try std.testing.expect(worst > 0);
}
