const std = @import("std");
const t = std.testing;
const p = @import("project.zig");

fn encode(comptime n: usize, values: [n]f32) [n]u16 {
    var out: [n]u16 = undefined;
    for (&out, values) |*h, value| h.* = p.f32ToBf16Rne(value);
    return out;
}

fn dot(row: []const f32, direction: []const f32) f32 {
    @setFloatMode(.strict);
    var sum: f32 = 0;
    for (row, direction) |h, d| sum = sum + h * d;
    return sum;
}

fn expectFold(before: []const f32, after: []const f32, direction: []const f32) !void {
    @setFloatMode(.strict);
    var mean_dot: f32 = 0;
    for (direction, 0..) |d, j| {
        var sum: f32 = 0;
        for (0..4) |s| {
            sum = sum + after[s * direction.len + j];
            for (0..4) |other| {
                const x = s * direction.len + j;
                const y = other * direction.len + j;
                try t.expectEqual(before[x] - before[y], after[x] - after[y]);
            }
        }
        const mean: f32 = 0.25 * sum;
        mean_dot = mean_dot + mean * d;
    }
    try t.expectEqual(@as(f32, 0), mean_dot);
}

fn expectQuantized(value: f32, actual: u16) !void {
    const bits: u32 = @bitCast(value);
    const magnitude: f64 = @abs(@as(f64, value));
    const lower_bits: u16 = @intCast((bits & 0x7fffffff) >> 16);
    const lower: f64 = p.bf16ToF32(lower_bits);
    const upper: f64 = if (lower_bits == 0x7f7f) 0x1p128 else p.bf16ToF32(lower_bits + 1);
    const down = magnitude - lower;
    const up = upper - magnitude;
    const chosen = if (down < up or (down == up and lower_bits & 1 == 0)) lower_bits else lower_bits + 1;
    const sign: u16 = @intCast(bits >> 16 & 0x8000);
    try t.expectEqual(chosen | sign, actual);
    if (chosen == 0x7f80) return;
    const rounding_error = @abs(@as(f64, p.bf16ToF32(actual)) - @as(f64, value));
    try t.expect(rounding_error <= 0.5 * (upper - lower));
    try t.expect(rounding_error <= upper - lower);
}

test "GLP contract: exact FP32 orthogonality precedes the preserved BF16 counterexample" {
    const direction = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    const input = [_]f32{ 1.203125, 3.40625, 5.59375, 7.8125 };
    var fp32 = input;
    var bf16 = encode(4, input);
    try p.projectStreamsF32(true, &fp32, 1, &direction, 1);
    try t.expectEqualSlices(f32, &.{ -3.30078125, -1.09765625, 1.08984375, 3.30859375 }, &fp32);
    try t.expectEqual(@as(f32, 0), dot(&fp32, &direction));
    try p.projectStreamsBf16(true, &bf16, 1, &direction, 1);
    var rounded_dot: f32 = 0;
    for (fp32, bf16) |reference, actual| {
        try expectQuantized(reference, actual);
        rounded_dot += p.bf16ToF32(actual) * 0.5;
    }
    try t.expectEqual(@as(f32, 0.0078125), rounded_dot);
}

test "GLP contract: exact FP32 fold differences precede the preserved BF16 counterexample" {
    const input = [_]f32{ 256, 1, 1, 1 };
    var fp32 = input;
    var bf16 = encode(4, input);
    try p.projectMeanFoldF32(true, &fp32, &.{1}, 1);
    try t.expectEqualSlices(f32, &.{ 191.25, -63.75, -63.75, -63.75 }, &fp32);
    try expectFold(&input, &fp32, &.{1});
    try p.projectMeanFoldBf16(true, &bf16, &.{1}, 1);
    for (fp32, bf16) |reference, actual| try expectQuantized(reference, actual);
    try t.expectEqual(@as(f32, 254.75), p.bf16ToF32(bf16[0]) - p.bf16ToF32(bf16[1]));
}

test "GLP contract: FP32 non-axis rows and mean fold enforce exact zero and all pairwise differences" {
    const direction = [_]f32{ 0.5, -0.5, 0.5, -0.5 };
    var rows = [_]f32{ 8, 4, 2, 6, -4, 8, 12, 0, 1, 3, 5, 7 };
    try p.projectStreamsF32(true, &rows, 3, &direction, 1);
    for (0..3) |s| try t.expectEqual(@as(f32, 0), dot(rows[s * 4 ..][0..4], &direction));
    const input = [_]f32{ 2, 0, 2, 0, 4, 0, 4, 0, 6, 0, 6, 0, 8, 0, 8, 0 };
    var fold = input;
    try p.projectMeanFoldF32(true, &fold, &direction, 1);
    try expectFold(&input, &fold, &direction);
}

test "GLP contract: FP32 cancellation and norm residual refuse atomically before any row changes" {
    const input = [_]f32{ 1, 3, 5, 7, 33554432, 1, -33554432, 1 };
    var rows = input;
    try t.expectError(error.InexactProjection, p.projectStreamsF32(true, &rows, 2, &.{ 0.5, 0.5, 0.5, 0.5 }, 1));
    try t.expectEqualSlices(f32, &input, &rows);
    var nonunit = [_]f32{4};
    try t.expectError(error.InexactProjection, p.projectStreamsF32(true, &nonunit, 1, &.{1.0004}, 1));
    try t.expectEqual(@as(f32, 4), nonunit[0]);
    var nonunit_fold = [_]f32{ 4, 4, 4, 4 };
    try t.expectError(error.InexactProjection, p.projectMeanFoldF32(true, &nonunit_fold, &.{1.0004}, 1));
    try t.expectEqualSlices(f32, &.{ 4, 4, 4, 4 }, &nonunit_fold);
    const before = [_]f32{ 1073741824, 1, 2, 3 };
    for ([_]f32{ 0.5, 1, 2, 8 }) |alpha| {
        var fold = before;
        try t.expectError(error.InexactProjection, p.projectMeanFoldF32(true, &fold, &.{1}, alpha));
        try t.expectEqualSlices(f32, &before, &fold);
    }
}

test "GLP contract: inactive FP32 preserves signed zeros and arbitrary payload bits without geometry" {
    var rows: [65536]f32 = undefined;
    for (&rows, 0..) |*h, i| h.* = @bitCast(@as(u32, @intCast(i)) << 16 | 0x1234);
    rows[0] = 0;
    rows[1] = -0.0;
    for ([_]f32{ 0.0, -0.0 }) |alpha| {
        try p.projectStreamsF32(true, &rows, 0, &.{}, alpha);
        try p.projectMeanFoldF32(true, &rows, &.{}, alpha);
    }
    try p.projectStreamsF32(false, &rows, 0, &.{}, std.math.nan(f32));
    try p.projectMeanFoldF32(false, &rows, &.{}, std.math.nan(f32));
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(rows[0])));
    try t.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(rows[1])));
    for (rows[2..], 2..) |h, i| try t.expectEqual(@as(u32, @intCast(i)) << 16 | 0x1234, @as(u32, @bitCast(h)));
}

test "GLP contract: FP32 active invalid alpha and shape refuse before mutation" {
    const before = [_]f32{ 4, 2, -2, 8 };
    var rows = before;
    try t.expectError(error.InvalidShape, p.projectStreamsF32(true, &rows, 2, &.{ 1, 0, 0, 0 }, 1));
    try t.expectError(error.InvalidShape, p.projectMeanFoldF32(true, &rows, &.{ 1, 0 }, 1));
    try t.expectError(error.InvalidAlpha, p.projectStreamsF32(true, &rows, 1, &.{ 1, 0, 0, 0 }, -1));
    try t.expectError(error.InvalidAlpha, p.projectMeanFoldF32(true, &rows, &.{1}, std.math.nan(f32)));
    try t.expectEqualSlices(f32, &before, &rows);
}

test "GLP contract: BF16 enclosing intervals enforce exact RNE and at most one ULP across both signs" {
    for (0..0x7f7f) |i| {
        const lower_bits: u16 = @intCast(i);
        const lower = p.bf16ToF32(lower_bits);
        const upper = p.bf16ToF32(lower_bits + 1);
        const midpoint: f32 = @floatCast((@as(f64, lower) + @as(f64, upper)) * 0.5);
        const midpoint_bits: u32 = @bitCast(midpoint);
        for ([_]u32{ midpoint_bits - 1, midpoint_bits, midpoint_bits + 1 }) |bits| {
            for ([_]u32{ 0, 0x80000000 }) |sign| {
                const value: f32 = @bitCast(bits | sign);
                try expectQuantized(value, p.f32ToBf16Rne(value));
            }
        }
    }
}

test "GLP contract: stream and fold BF16 outputs match their exact FP32 intermediates at varied alpha" {
    const direction = [_]f32{ 0.5, -0.5, 0.5, -0.5 };
    for (0..32) |seed| {
        var input: [16]f32 = undefined;
        for (&input, 0..) |*h, i| {
            const numerator: i32 = @as(i32, @intCast((seed * 8191 + i * 1019) % 65536)) - 32768;
            h.* = p.bf16ToF32(p.f32ToBf16Rne(@as(f32, @floatFromInt(numerator)) / 128));
        }
        for ([_]f32{ 0.5, 1, 2, 8 }) |alpha| {
            var fp32 = input;
            var bf16 = encode(16, input);
            try p.projectStreamsF32(true, &fp32, 4, &direction, alpha);
            try p.projectStreamsBf16(true, &bf16, 4, &direction, alpha);
            for (fp32, bf16) |reference, actual| try expectQuantized(reference, actual);
            fp32 = input;
            bf16 = encode(16, input);
            try p.projectMeanFoldF32(true, &fp32, &direction, alpha);
            try p.projectMeanFoldBf16(true, &bf16, &direction, alpha);
            for (fp32, bf16) |reference, actual| try expectQuantized(reference, actual);
        }
    }
}
