const std = @import("std");

extern fn tf_test_fp8_half_exact(bits: c_uint) bool;

test "Metal FP8 NAX: all BF16 encodings match the finite, bit-exact half conversion oracle" {
    for (0..1 << 16) |bits| {
        const original: u32 = @as(u32, @intCast(bits)) << 16;
        const value: f32 = @bitCast(original);
        const half: f16 = @floatCast(value);
        const restored: f32 = @floatCast(half);
        const exact = std.math.isFinite(value) and @as(u32, @bitCast(restored)) == original;
        errdefer std.debug.print("BF16 encoding: 0x{x:0>4}\n", .{bits});
        try std.testing.expectEqual(exact, tf_test_fp8_half_exact(@intCast(bits)));
    }
}

test "Dory FP8 head folds scaled blocks in baseline order" {
    const dots = [_]f32{ 0x1p24, 1, 0, 0, -0x1p24 };
    const baseline = @mulAdd(f32, 1, dots[4], @mulAdd(f32, 1, dots[3], @mulAdd(f32, 1, dots[2], @mulAdd(f32, 1, dots[1], @mulAdd(f32, 1, dots[0], 0)))));
    var ascending: f32 = 0;
    var split: [4]f32 = @splat(0);
    for (dots, 0..) |dot, block| {
        ascending = @mulAdd(f32, 1, dot, ascending);
        split[block % 4] = @mulAdd(f32, 1, dot, split[block % 4]);
    }
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 0))), @as(u32, @bitCast(baseline)));
    try std.testing.expectEqual(@as(u32, @bitCast(baseline)), @as(u32, @bitCast(ascending)));
    try std.testing.expectEqual(@as(f32, 1), split[0] + split[1] + split[2] + split[3]);
}

test "Inkling2 FP8 ascending block fold preserves baseline cancellation bits" {
    const dots = [_]f32{ 0x1p24, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -0x1p24 };
    const scale: f32 = 0.5;
    const baseline = @mulAdd(f32, scale, dots[12], @mulAdd(f32, scale, dots[1], @mulAdd(f32, scale, dots[0], 0)));
    var ordered: f32 = 0;
    for (dots) |dot| ordered = @mulAdd(f32, scale, dot, ordered);
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(baseline)));
    try std.testing.expectEqual(@as(u32, @bitCast(baseline)), @as(u32, @bitCast(ordered)));
    inline for (.{ 3, 4 }) |ways| {
        var partials: [ways]f32 = @splat(0);
        for (dots, 0..) |dot, block| partials[block % ways] = @mulAdd(f32, scale, dot, partials[block % ways]);
        var merged: f32 = 0;
        for (partials) |partial| merged += partial;
        try std.testing.expectEqual(@as(f32, 0.5), merged);
    }
}
