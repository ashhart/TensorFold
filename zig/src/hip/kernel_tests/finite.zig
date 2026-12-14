//! Finite-reference checks must not let an unordered comparison count as success.
const std = @import("std");

pub fn within(got: f64, want: f64, tolerance: f64) bool {
    return std.math.isFinite(got) and std.math.isFinite(want) and std.math.isFinite(tolerance) and
        tolerance >= 0 and @abs(got - want) <= tolerance;
}

test "finite fixtures reject quiet NaNs, infinities and invalid bounds" {
    const nan = std.math.nan(f64);
    try std.testing.expect(!(@abs(nan - 1) > 0.1));
    try std.testing.expect(!within(nan, 1, 0.1));
    try std.testing.expect(!within(1, nan, 0.1));
    try std.testing.expect(!within(1, 1, nan));
    try std.testing.expect(!within(std.math.inf(f64), 1, 0.1));
    try std.testing.expect(!within(1, 1, std.math.inf(f64)));
    try std.testing.expect(!within(1, 1, -1));
    try std.testing.expect(within(1, 1, 0));
    try std.testing.expect(within(1.125, 1, 0.125));
    try std.testing.expect(!within(1.25, 1, 0.125));
}
