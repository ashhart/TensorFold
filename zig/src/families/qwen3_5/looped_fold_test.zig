const std = @import("std");
const fold = @import("looped_fold.zig");
const t = std.testing;

test "looped fold: BF16 rounds to nearest even and keeps NaN" {
    try t.expectEqual(@as(u16, 0x3f80), fold.bf16(1.0));
    try t.expectEqual(@as(u16, 0x3f80), fold.bf16(@bitCast(@as(u32, 0x3f808000)))); // a tie rounds to the even 0x3f80
    try t.expectEqual(@as(u16, 0x3f82), fold.bf16(@bitCast(@as(u32, 0x3f818000)))); // a tie rounds up to the even 0x3f82
    try t.expectEqual(@as(u16, 0x3f81), fold.bf16(@bitCast(@as(u32, 0x3f808001))));
    try t.expect(std.math.isNan(@as(f32, @bitCast(@as(u32, fold.bf16(std.math.nan(f32))) << 16))));
}

test "looped fold: gates add base, pass row and remaining-pass row" {
    const base = [_]f32{ 1, 2 };
    const pass = [_]f32{ 10, 20, 100, 200, 1000, 2000 }; // 3 rows of 2
    const rem = [_]f32{ 0.5, 0.25, 0.125, 0.0625, 0, 0 };
    var out: [2]f32 = undefined;
    fold.gate(&base, &pass, &rem, .{ .pass = 1, .rem = 0 }, &out);
    try t.expectEqualSlices(f32, &.{ 101.5, 202.25 }, &out);
    fold.gate(&base, &pass, &rem, .{ .pass = 0, .rem = 1 }, &out);
    try t.expectEqualSlices(f32, &.{ 11.125, 22.0625 }, &out);
}

test "looped fold: entry gates take tanh of the state gate and leave the mix gate" {
    const zero = [_]f32{ 0, 0 };
    const one = [_]f32{ 1, -1 };
    var gs: [2]f32 = undefined;
    var gm: [2]f32 = undefined;
    fold.entryGates(.{ &zero, &one, &zero }, .{ &one, &zero, &one }, .{ .pass = 0, .rem = 0 }, &gs, &gm);
    try t.expectApproxEqAbs(std.math.tanh(@as(f32, 1)), gs[0], 1e-7);
    try t.expectApproxEqAbs(std.math.tanh(@as(f32, -1)), gs[1], 1e-7);
    try t.expectEqualSlices(f32, &.{ 2, -2 }, &gm);
}

test "looped fold: a LoRA's matrices are transposed and rounded for the kernels" {
    // a: [rank 2][in 3] -> [in 3][rank 2]
    var a_t: [6]u16 = undefined;
    fold.loraA(&.{ 1, 2, 3, 4, 5, 6 }, 2, 3, &a_t);
    const want_a = [_]f32{ 1, 4, 2, 5, 3, 6 };
    for (want_a, a_t) |w, g| try t.expectEqual(fold.bf16(w), g);
    // b: [out 3][rank 2] times gates (1, 0.5) and scale 2 -> [rank 2][out 3]
    var b_t: [6]u16 = undefined;
    fold.loraB(&.{ 1, 2, 3, 4, 5, 6 }, &.{ 1, 0.5 }, 2, 3, &b_t);
    const want_b = [_]f32{ 2, 6, 10, 2, 4, 6 }; // column 0 x 2, column 1 x 1
    for (want_b, b_t) |w, g| try t.expectEqual(fold.bf16(w), g);
}

test "looped fold: LoRA gates are one plus the pass and remaining rows, or all ones without tables" {
    var out: [2]f32 = undefined;
    fold.loraGates(&.{ 0.5, -0.5, 9, 9 }, &.{ 0.25, 0.25, 0.5, 0.5 }, .{ .pass = 0, .rem = 1 }, &out);
    try t.expectEqualSlices(f32, &.{ 2.0, 1.0 }, &out);
    fold.loraGates(null, null, .{ .pass = 0, .rem = 0 }, &out);
    try t.expectEqualSlices(f32, &.{ 1, 1 }, &out);
}
