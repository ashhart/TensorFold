//! kv_fp8.cuh's actual row quantizer on host rows: no NaN code or non-normal scale, and old bytes wherever finite.
const std = @import("std");
extern fn tf_kv_fp8_host_row(x: [*]const f32, width: c_int, finite: c_int, q: [*]u8, s: *f32) c_int;

/// The CUDA conversion's E4M3 code: nearest, ties to even, subnormals kept, past 448 saturated, NaN as 0x7f.
fn e4m3(y: f32) u8 {
    if (std.math.isNan(y)) return 0x7f;
    const sign: u8 = if (std.math.signbit(y)) 0x80 else 0;
    const a: f64 = @abs(@as(f64, y));
    if (a >= 448) return sign | 0x7e;
    if (a < 0x1p-6) return sign | @as(u8, @intFromFloat(@round(even(a * 512))));
    const e: i32 = std.math.frexp(a).exponent - 1;
    var q = even((std.math.ldexp(a, -e) - 1) * 8);
    var up: i32 = e;
    if (q == 8) {
        up += 1;
        q = 0;
    }
    const code: i32 = ((up + 7) << 3) | @as(i32, @intFromFloat(q));
    return sign | @as(u8, @intCast(@min(code, 0x7e)));
}

fn even(y: f64) f64 {
    const f = @floor(y);
    const d = y - f;
    if (d != 0.5) return if (d > 0.5) f + 1 else f;
    return if (@mod(f, 2) == 0) f else f + 1;
}

/// The row as the kernel wrote it before #7688's guard, in f32 operations: a scale of amax / 448, codes x * 448 / amax.
fn before(row: []const f32, codes: []u8) f32 {
    var amax: f32 = 0;
    for (row) |x| amax = @max(amax, @abs(x));
    const inv: f32 = if (amax > 0) 448.0 / amax else 1;
    for (row, codes) |x, *c| c.* = e4m3(x * inv);
    return if (amax > 0) amax / 448.0 else 1;
}

fn kernel(row: []const f32, finite: bool, codes: []u8) !f32 {
    var s: f32 = std.math.nan(f32);
    if (tf_kv_fp8_host_row(row.ptr, @intCast(row.len), @intFromBool(finite), codes.ptr, &s) != 0) return error.Width;
    return s;
}

/// A row of `n` values at most `amax` in magnitude: zeros of both signs, negatives, and amax itself once.
fn fill(row: []f32, amax: f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (row, 0..) |*x, i| x.* = switch (i % 7) {
        0 => 0.0,
        3 => -0.0,
        else => amax * (r.float(f32) * 2 - 1),
    };
    row[row.len / 2 + 1] = -amax;
}

test "kv fp8 rows: a maximum below 448 / FLT_MAX stores finite codes and a normal scale, not 0 * inf NaN codes" {
    for ([_]f32{ 1e-37, 0x1p-120, 0x1p-126, 0x1p-140, std.math.floatTrueMin(f32) }) |amax| {
        for ([_]usize{ 128, 256 }) |n| {
            var row: [256]f32 = undefined;
            var codes: [256]u8 = undefined;
            fill(row[0..n], amax, n);
            try std.testing.expect(std.math.isInf(448.0 / amax));
            const s = try kernel(row[0..n], false, codes[0..n]);
            for (codes[0..n]) |c| if (c & 0x7f == 0x7f) return error.NanCode;
            try std.testing.expectEqual(@as(f32, 0x1p-126), s);
            for (row[0..n], codes[0..n]) |x, c| try std.testing.expectEqual(e4m3(x * 0x1p126), c);
        }
    }
}

test "kv fp8 rows: every row whose 448 / amax is finite keeps its codes and scale bit for bit" {
    var amax: f32 = 0x1p-119;
    var rows: usize = 0;
    var seed: u64 = 1;
    while (amax < 0x1p40) : (amax *= 1.37) {
        for ([_]usize{ 128, 256 }) |n| {
            var row: [256]f32 = undefined;
            var got: [256]u8 = undefined;
            var want: [256]u8 = undefined;
            seed += 1;
            fill(row[0..n], amax, seed);
            try std.testing.expect(!std.math.isInf(448.0 / amax));
            const s = try kernel(row[0..n], false, got[0..n]);
            try std.testing.expectEqual(@as(u32, @bitCast(before(row[0..n], want[0..n]))), @as(u32, @bitCast(s)));
            try std.testing.expectEqualSlices(u8, want[0..n], got[0..n]);
            rows += 1;
        }
    }
    var zero: [256]f32 = @splat(0.0);
    zero[5] = -0.0;
    var got: [256]u8 = undefined;
    try std.testing.expectEqual(@as(f32, 1), try kernel(&zero, false, &got));
    for (got, 0..) |c, i| try std.testing.expectEqual(@as(u8, if (i == 5) 0x80 else 0), c);
    try std.testing.expect(rows > 300);
}

test "kv fp8 rows: the finite-scale rows GLM's latent cache writes are unchanged" {
    for ([_]f32{ 1e-37, 0x1p-126, 0x1p-100, 1e-3, 1, 300, 1e30 }) |amax| {
        var row: [512]f32 = undefined;
        var got: [512]u8 = undefined;
        fill(&row, amax, 9);
        var scale: f32 = amax / 448.0;
        var inv: f32 = 448.0 / amax;
        if (scale < 0x1p-126) {
            scale = 0x1p-126;
            inv = 1 / scale;
        }
        try std.testing.expectEqual(@as(u32, @bitCast(scale)), @as(u32, @bitCast(try kernel(&row, true, &got))));
        for (row, got) |x, c| try std.testing.expectEqual(e4m3(x * inv), c);
    }
}
