//! FP64 2x2 spatial merge, affine LayerNorm and projection, independent of device accumulation order.
const std = @import("std");
const Config = @import("config.zig").Config;
const weights = @import("weights.zig");

fn at(input: []const f64, cols: usize, width: usize, row: usize, col: usize, feature: usize) f64 {
    const patch = feature / width;
    return input[((row + patch / 2) * cols + col + patch % 2) * width + feature % width];
}

fn overlaps(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    return @intFromPtr(a.ptr) < @intFromPtr(b.ptr) + b.len and @intFromPtr(b.ptr) < @intFromPtr(a.ptr) + a.len;
}

pub fn project(c: Config, w: weights.Weights, input: []const f64, rows: usize, cols: usize, output: []f64) !void {
    @setFloatMode(.strict);
    const tokens = try c.imageTokens(rows, cols);
    try w.validate(c);
    const patches = std.math.mul(usize, rows, cols) catch return error.InputShape;
    const expected = std.math.mul(usize, patches, c.vision.hidden) catch return error.InputShape;
    if (input.len != expected or output.len != (std.math.mul(usize, tokens, c.text.hidden) catch return error.OutputShape))
        return error.InputShape;
    const out_bytes = std.mem.sliceAsBytes(output);
    if (overlaps(std.mem.sliceAsBytes(input), out_bytes)) return error.Aliasing;
    for ([_][]const u8{ w.norm_weight.bytes, w.norm_bias.bytes, w.projection.bytes, w.bias.bytes }) |bytes|
        if (overlaps(bytes, out_bytes)) return error.Aliasing;
    for (input) |v| if (!std.math.isFinite(v)) return error.NonFiniteInput;
    const merged = try c.mergedWidth();
    const norm = try c.normWidth();
    for (0..rows / 2) |r| for (0..cols / 2) |col| {
        const row = r * 2;
        const column = col * 2;
        const token = r * (cols / 2) + col;
        for (0..c.text.hidden) |out| {
            var sum: f64 = weights.value(w.bias, out);
            for (0..merged / norm) |group| {
                var mean: f64 = 0;
                for (0..norm) |i| mean += at(input, cols, c.vision.hidden, row, column, group * norm + i);
                mean /= @as(f64, @floatFromInt(norm));
                var variance: f64 = 0;
                for (0..norm) |i| {
                    const delta = at(input, cols, c.vision.hidden, row, column, group * norm + i) - mean;
                    variance += delta * delta;
                }
                variance /= @as(f64, @floatFromInt(norm));
                const inv = 1 / @sqrt(variance + c.eps);
                for (0..norm) |i| {
                    const feature = group * norm + i;
                    const normalized = (at(input, cols, c.vision.hidden, row, column, feature) - mean) * inv;
                    const affine = normalized * weights.value(w.norm_weight, i) + weights.value(w.norm_bias, i);
                    sum += affine * weights.value(w.projection, out * merged + feature);
                }
            }
            output[token * c.text.hidden + out] = sum;
        }
    };
}
