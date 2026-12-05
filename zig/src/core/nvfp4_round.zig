//! NVFP4 round trip, 16 values a group, as Kolibri 1.1's reference (transformers kolibri1_1 L45-58 @3df5bbbfa2).
const std = @import("std");

pub const group = 16;
/// The smallest scale (T2 L52): e4m3's smallest subnormal, so an all-zero group stays zero.
pub const min_scale: f32 = 1.0 / 512.0;

/// x to the nearest multiple of 1, ties to the even one (Zig's @round breaks ties away from zero).
fn rne(x: f64) f64 {
    const f = @floor(x);
    const d = x - f;
    return if (d > 0.5 or (d == 0.5 and @mod(f, 2) == 1)) f + 1 else f;
}

/// A group's scale (T2 L52): amax / 6 in fp32, clamped to [2^-9, 448], rounded to e4m3 (nearest, ties to even).
pub fn scaleOf(amax: f32) f32 {
    const s: f64 = std.math.clamp(amax / 6.0, min_scale, 448);
    // e4m3: 3 mantissa bits from 2^-6 up, a fixed 2^-9 quantum below; the clamp keeps it finite
    const q: f64 = if (s < 1.0 / 64.0) 1.0 / 512.0 else std.math.ldexp(@as(f64, 1), std.math.frexp(s).exponent - 4);
    return @floatCast(rne(s / q) * q);
}

/// One group in place (T2 L51-58): x / scale in fp32, the nearest e2m1 (ties even, |q| <= 6), times the scale.
pub fn roundGroup(v: *[group]f32) void {
    var amax: f32 = 0;
    for (v) |x| { // a NaN makes the whole group NaN (its amax is NaN); an infinity saturates at 6 * 448
        if (std.math.isNan(x)) {
            @memset(v, std.math.nan(f32));
            return;
        }
        amax = @max(amax, @abs(x));
    }
    const s = scaleOf(amax);
    for (v) |*x| {
        const q: f64 = x.* / s; // fp32 division (T2 L53), then e2m1's spacing: 0.5 below 2, 1 below 4, 2 up to 6
        const m = @min(@abs(q), 6);
        const step: f64 = if (m < 2) 0.5 else if (m < 4) 1 else 2;
        x.* = @as(f32, @floatCast(std.math.copysign(rne(m / step) * step, q))) * s;
    }
}

/// A row of whole groups in place.
pub fn roundRow(x: []f32) void {
    std.debug.assert(x.len % group == 0);
    var i: usize = 0;
    while (i < x.len) : (i += group) roundGroup(x[i..][0..group]);
}

/// bf16 values in place (whole groups): widened, rounded as `roundGroup`, back to bf16 (exact; NaN: 0x7fc0).
pub fn roundBf16(x: []u16) void {
    std.debug.assert(x.len % group == 0);
    var i: usize = 0;
    while (i < x.len) : (i += group) {
        var v: [group]f32 = undefined;
        for (&v, x[i..][0..group]) |*f, b| f.* = @bitCast(@as(u32, b) << 16);
        roundGroup(&v);
        for (v, x[i..][0..group]) |f, *b| b.* = if (std.math.isNan(f)) 0x7fc0 else @intCast(@as(u32, @bitCast(f)) >> 16);
    }
}

/// The rule from its definition, apart from the code above: e4m3 and e2m1 as value lists, nearest with ties to even.
const Model = struct {
    away: bool = false, // planted: e2m1 ties away from zero (T2 rounds ties to even)

    fn nearest(grid: []const f64, a: f64, away: bool) f64 {
        var best: usize = 0;
        for (grid, 0..) |g, i| {
            const d = @abs(a - g);
            const bd = @abs(a - grid[best]);
            if (d < bd or (d == bd and (if (away) g > grid[best] else i % 2 == 0))) best = i;
        }
        return grid[best];
    }

    fn e4m3Grid() [127]f64 {
        var out: [127]f64 = undefined; // ascending, code order: 8 subnormals k * 2^-9, then (1 + m / 8) * 2^e up to 448
        for (&out, 0..) |*o, b| {
            const e: i32 = @intCast(b / 8);
            const m: f64 = @floatFromInt(b % 8);
            o.* = if (e == 0) m / 512.0 else (1 + m / 8) * std.math.pow(f64, 2, @floatFromInt(e - 7));
        }
        return out;
    }

    fn group_(m: Model, v: *[group]f32) void {
        var amax: f64 = 0;
        for (v) |x| amax = @max(amax, @abs(@as(f64, x)));
        const raw: f32 = @floatCast(@as(f64, @as(f32, @floatCast(amax))) / 6.0); // T2 divides in fp32: one rounding
        const grid = e4m3Grid();
        const s: f32 = @floatCast(nearest(&grid, std.math.clamp(@as(f64, raw), 1.0 / 512.0, 448), false));
        const e2m1 = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
        for (v) |*x| {
            const q: f32 = x.* / s;
            const mag = nearest(&e2m1, @min(@abs(@as(f64, q)), 6), m.away);
            x.* = @as(f32, @floatCast(std.math.copysign(mag, @as(f64, q)))) * s;
        }
    }
};

test "nvfp4 round: equal to the rule's model on random, tied and edge groups; ties away from zero is a different rule" {
    var prng = std.Random.DefaultPrng.init(1126);
    const r = prng.random();
    var groups: usize = 0;
    var tested: usize = 0;
    while (groups < 4000) : (groups += 1) {
        var a: [group]f32 = undefined;
        const spread = std.math.pow(f32, 2, @floatFromInt(r.intRangeAtMost(i32, -14, 12)));
        for (&a) |*x| x.* = @floatCast(r.floatNorm(f64) * spread);
        if (groups % 7 == 0) a[r.uintLessThan(usize, group)] = 0;
        if (groups % 5 == 0) { // exact e2m1 midpoints under a scale of 1: amax 6, then 0.25, 0.75, 1.25, 2.5, 3.5, 5
            const mids = [_]f32{ 6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -0.25, -2.5, -5 };
            for (mids, 0..) |m_, i| a[i] = m_;
        }
        var b = a;
        roundGroup(&a);
        (Model{}).group_(&b);
        for (a, b) |x, y| try std.testing.expectEqual(@as(u32, @bitCast(y)), @as(u32, @bitCast(x)));
        tested += 1;
    }
    try std.testing.expect(tested == 4000);
    var zero: [group]f32 = @splat(0);
    roundGroup(&zero);
    for (zero) |x| try std.testing.expectEqual(@as(f32, 0), x);
    var loud: [group]f32 = @splat(1);
    loud[3] = std.math.inf(f32);
    roundGroup(&loud);
    try std.testing.expectEqual(@as(f32, 6 * 448), loud[3]);
    var nan: [group]f32 = @splat(1);
    nan[9] = std.math.nan(f32);
    roundGroup(&nan);
    for (nan) |x| try std.testing.expect(std.math.isNan(x));
    // planted: ties away from zero rounds 0.25 to 0.5 and 2.5 to 3 under a scale of 1; the rule gives 0 and 2
    var tie: [group]f32 = @splat(0);
    tie[0] = 6;
    tie[1] = 0.25;
    tie[2] = 2.5;
    var away = tie;
    roundGroup(&tie);
    (Model{ .away = true }).group_(&away);
    try std.testing.expect(tie[1] == 0 and tie[2] == 2 and away[1] == 0.5 and away[2] == 3);
}
