//! Independent one-block stored-code MoE formula, including each explicit half/INT8 rounding point.
const std = @import("std");
const tf5 = @import("tfq3_format").tfq5;
pub const width = 128;
pub fn half(v: f64) f64 {
    return @as(f16, @floatCast(v));
}
pub fn nearest(v: f64) f64 {
    const lo = @floor(v);
    const fraction = v - lo;
    return if (fraction < 0.5 or (fraction == 0.5 and @mod(lo, 2) == 0)) lo else lo + 1;
}
pub fn quantize(block: *[width]f64) f64 {
    var maximum: f64 = 0;
    for (block) |v| maximum = @max(maximum, @abs(v));
    const inv: f32 = if (maximum > 0) 127 / @as(f32, @floatCast(maximum)) else 0;
    for (block) |*v| v.* = @min(127, @max(-127, nearest(@as(f32, @floatCast(v.*)) * inv)));
    return @as(f32, @floatCast(maximum)) * @as(f32, 1.0 / 127.0);
}
pub fn decode(words: []const u32, rate: u32, lut: []const u16, out: []f64) !void {
    const rp = try tf5.rateParams(rate);
    var tile: [256]u16 = undefined;
    for (0..8) |column| for (0..8) |row| {
        const off = (column * 8 + row) * rp.tile_words;
        try tf5.decodeTileFp16Bits(words[off..][0..rp.tile_words], rate, lut, &tile);
        for (0..16) |i| for (0..16) |j| {
            out[(row * 16 + i) * width + column * 16 + j] = @as(f16, @bitCast(tile[i * 16 + j]));
        };
    };
}
pub fn project(matrix: []const f64, input: *const [width]f64, scale: f64, prompt: bool, int8: bool, output: *[width]f64, magnitudes: *[width]f64) void {
    var rotated = input.*;
    tf5.fwht128(&rotated);
    var factor = scale;
    if (int8) {
        factor *= quantize(&rotated);
    } else {
        for (&rotated) |*v| v.* = half(v.*);
    }
    for (0..width) |row| {
        var sum: f64 = 0;
        var mag: f64 = 0;
        for (0..width) |col| {
            const term = matrix[row * width + col] * rotated[col];
            sum += term;
            mag += @abs(term);
        }
        output[row] = if (prompt) half(sum * factor) else sum * factor;
        magnitudes[row] = mag * @abs(factor);
    }
    tf5.fwht128(output);
    var maximum: f64 = 0;
    for (magnitudes) |v| maximum += v;
    @memset(magnitudes, maximum / @sqrt(128.0));
}
pub fn expert(matrices: [3][]const f64, input: *const [width]f64, scale: f64, prompt: bool, int8: bool, out: *[width]f64, magnitude: *[width]f64) void {
    var gate: [width]f64 = undefined;
    var up: [width]f64 = undefined;
    var gm: [width]f64 = undefined;
    var um: [width]f64 = undefined;
    project(matrices[0], input, scale, prompt, int8, &gate, &gm);
    project(matrices[1], input, scale, prompt, int8, &up, &um);
    for (&gate, up) |*g, u| g.* = @as(f32, @floatCast(g.* / (1 + @exp(-g.*)) * u));
    project(matrices[2], &gate, scale, prompt, int8, out, magnitude);
}

test "GLM DSA MoE formula: ties round to even and both signs retain the block maximum" {
    try std.testing.expectEqual(@as(f64, 2), nearest(2.5));
    try std.testing.expectEqual(@as(f64, 4), nearest(3.5));
    try std.testing.expectEqual(@as(f64, -2), nearest(-2.5));
    var block: [128]f64 = @splat(0);
    block[0] = 1;
    block[1] = -1;
    _ = quantize(&block);
    try std.testing.expectEqual(@as(f64, 127), block[0]);
    try std.testing.expectEqual(@as(f64, -127), block[1]);
}
