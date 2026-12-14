//! The shared schedule arithmetic: shift endpoints, the terminal stretch and the finiteness guards.
const std = @import("std");
const sched = @import("schedulers.zig");

test "the static shift pins 0 and 1 and moves the middle toward the terminal" {
    try std.testing.expectEqual(@as(f64, 0), sched.staticShiftF64(0, 3));
    try std.testing.expectEqual(@as(f64, 1), sched.staticShiftF64(1, 3));
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), sched.staticShiftF64(0.5, 3), 1e-15);
    try std.testing.expectEqual(@as(f32, 0), sched.staticShiftF32(0, 5));
    try std.testing.expectEqual(@as(f32, 1), sched.staticShiftF32(1, 5));
    try std.testing.expectApproxEqAbs(@as(f32, 0.8333333), sched.staticShiftF32(0.5, 5), 1e-6);
}

test "the terminal stretch lands the last sigma on the terminal" {
    var values = [_]f64{ 1.0, 0.5, 0.2, 0.05 };
    try sched.stretchToTerminalF64(&values, 0.1);
    try std.testing.expectEqual(@as(f64, 1), values[0]);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), values[3], 1e-12);
    for (values, 0..) |v, i| {
        if (i == 0) continue;
        try std.testing.expect(v < values[i - 1]);
    }
    var small = [_]f32{ 1.0, 0.5, 0.05 };
    try sched.stretchToTerminalF32(&small, 0.1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), small[2], 1e-6);
}

test "the terminal stretch refuses a last sigma of one instead of dividing by zero" {
    var flat = [_]f64{1.0};
    try std.testing.expectError(error.InvalidShiftTerminal, sched.stretchToTerminalF64(&flat, 0.1));
    var flat32 = [_]f32{1.0};
    try std.testing.expectError(error.InvalidShiftTerminal, sched.stretchToTerminalF32(&flat32, 0.1));
    var none: [0]f64 = .{};
    try std.testing.expectError(error.InvalidShiftTerminal, sched.stretchToTerminalF64(&none, 0.1));
}

test "finiteness guards reject NaN and both infinities" {
    try std.testing.expect(sched.allFinite(&.{ 0, -1, 1e30 }));
    try std.testing.expect(!sched.allFinite(&.{ 0, std.math.nan(f32) }));
    try std.testing.expect(!sched.allFinite(&.{std.math.inf(f32)}));
    try std.testing.expect(sched.allFiniteF64(&.{ 0, -1, 1e300 }));
    try std.testing.expect(!sched.allFiniteF64(&.{ 0, std.math.nan(f64) }));
    try std.testing.expect(!sched.allFiniteF64(&[_]f64{std.math.inf(f64)}));
}
