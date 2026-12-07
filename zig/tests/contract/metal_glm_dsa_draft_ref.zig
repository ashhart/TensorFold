//! Scalar references for GLM DSA's drafter stages and their declared BF16 rounding points.
const std = @import("std");
const c = @import("contract").spec;
pub fn bf(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}
pub fn h(v: u16) f64 {
    return c.fromBf16(v);
}
pub fn nearest(v: f64) f64 {
    const low = @floor(v);
    const fraction = v - low;
    return if (fraction < 0.5 or (fraction == 0.5 and @mod(low, 2) == 0)) low else low + 1;
}
pub fn norm(x: []const f64, w: []const u16, out: []f64) void {
    var square: f64 = 0;
    for (x) |v| square += v * v;
    const inverse = 1 / @sqrt(square / @as(f64, @floatFromInt(x.len)) + 1e-6);
    for (out, x, w) |*v, f, weight| v.* = bf(bf(f * inverse) * h(weight));
}
pub fn conv(x: []const u16, delta: []const u16, base: []const u16, row: usize, col: usize, width: usize, branch: usize) f64 {
    const group = col / (width / 4);
    const c0 = bf(h(base[branch * 2 * width + col]) + h(delta[row * 16 + branch * 8 + group]));
    const c1 = bf(h(base[(branch * 2 + 1) * width + col]) + h(delta[row * 16 + branch * 8 + 4 + group]));
    const current = bf(c0 * h(x[row * width + col]));
    return if (row % 8 == 0) current else bf(current + bf(c1 * h(x[(row - 1) * width + col])));
}
pub fn rope(x: *const [128]f64, pos: usize, out: *[128]f64) void {
    for (out, 0..) |*v, i| {
        const angle: f32 = @as(f32, @floatFromInt(pos)) * (1 / std.math.pow(f32, 10000, @as(f32, @floatFromInt(2 * (i % 64))) / 128));
        const cosine = bf(@cos(angle));
        const sine = bf(@sin(angle));
        const other = if (i < 64) -x[i + 64] else x[i - 64];
        v.* = bf(bf(x[i] * cosine) + bf(other * sine));
    }
}
pub fn q4(weight: []const u16, cols: usize, row: usize, col: usize) f64 {
    const group = row * cols + col / 32 * 32;
    var maximum: f64 = 0;
    for (weight[group..][0..32]) |v| maximum = @max(maximum, @abs(h(v)));
    const scale: f64 = @as(f16, @floatCast(maximum / 7));
    const inverse: f32 = if (scale > 0) 1 / @as(f32, @floatCast(scale)) else 0;
    const code = nearest(@as(f32, @floatCast(h(weight[row * cols + col]))) * inverse);
    return @min(7, @max(-7, code)) * scale;
}

test "GLM DSA drafter formula: block boundary excludes the previous block and Q4 ties use even rounding" {
    try std.testing.expectEqual(@as(f64, 2), nearest(2.5));
    try std.testing.expectEqual(@as(f64, -4), nearest(-3.5));
    const x: [9 * 8]u16 = @splat(0x3f80);
    const delta: [9 * 16]u16 = @splat(0);
    const base: [32]u16 = @splat(0x3f80);
    try std.testing.expectEqual(@as(f64, 1), conv(&x, &delta, &base, 8, 0, 8, 0));
    try std.testing.expectEqual(@as(f64, 2), conv(&x, &delta, &base, 7, 0, 8, 0));
}
