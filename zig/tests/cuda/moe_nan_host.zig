//! The NaN-preserving clamps against the fminf/fmaxf forms they replace; nan_safety_tests.zig runs the kernels.
const std = @import("std");
const t = std.testing;
extern fn tf_clamp_hi_host(f32, f32) f32;
extern fn tf_clamp_lo_hi_host(f32, f32, f32) f32;
extern fn old_clamp_hi(f32, f32) f32;
extern fn old_clamp_lo_hi(f32, f32, f32) f32;

test "clamps: NaN passes through where fminf dropped it" {
    const nan = std.math.nan(f32);
    try t.expect(std.math.isNan(tf_clamp_hi_host(nan, 10.0)));
    try t.expect(std.math.isNan(tf_clamp_lo_hi_host(nan, -10.0, 10.0)));
    // The old forms silently returned the limit.
    try t.expectEqual(@as(f32, 10.0), old_clamp_hi(nan, 10.0));
    try t.expectEqual(@as(f32, -10.0), old_clamp_lo_hi(nan, -10.0, 10.0));
}

test "clamps: finite inputs identical to fminf/fmaxf forms" {
    const cases = [_]f32{ -1e30, -10.5, -10.0, -0.0, 0.0, 3.25, 10.0, 10.5, 1e30, std.math.inf(f32), -std.math.inf(f32) };
    for (cases) |v| {
        try t.expectEqual(old_clamp_hi(v, 10.0), tf_clamp_hi_host(v, 10.0));
        try t.expectEqual(old_clamp_lo_hi(v, -10.0, 10.0), tf_clamp_lo_hi_host(v, -10.0, 10.0));
    }
}
