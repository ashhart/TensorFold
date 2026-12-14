//! Exhaustive published-head phases against independent FP64 trig, with FP32 coefficients.
const std = @import("std");
const phase = @import("ergo_rope64.zig");

test "Ergo exhaustive: all published head phases narrow like FP64 trig throughout the native window" {
    var frequencies: [64]f32 = undefined;
    for (&frequencies, 0..) |*f, i| f.* = @floatCast(1.0 / std.math.pow(f64, 1_000_000, @as(f64, @floatFromInt(i)) / 64));
    var mismatches: usize = 0;
    for (0..1_048_576) |pos| for (frequencies) |f| {
        const angle = @as(f64, @floatFromInt(pos)) * @as(f64, f);
        const cs = phase.scaledTrig(phase.Host{}, angle, phase.default_attention_scaling);
        const want = [_]f32{ @floatCast(@cos(angle) * phase.default_attention_scaling), @floatCast(@sin(angle) * phase.default_attention_scaling) };
        const got = [_]f32{ @floatCast(cs.cos), @floatCast(cs.sin) };
        if (!std.mem.eql(u8, std.mem.asBytes(&want), std.mem.asBytes(&got))) {
            if (mismatches < 8) std.debug.print("phase mismatch pos={d} freq={e} want={any} got={any}\n", .{ pos, f, want, got });
            mismatches += 1;
        }
    };
    std.debug.print("ERGO_PHASES 67108864 pairs, 134217728 FP32 outputs, mismatches={d}\n", .{mismatches});
    try std.testing.expectEqual(@as(usize, 0), mismatches);
}

test "Ergo scaled coefficients multiply in FP64 before narrowing to FP32" {
    for ([_]f64{ 1.0, 0.75, 1.25, 2.8284271247461903 }) |scale| {
        for ([_]f64{ 1.0, 844985.9441578388, 1048575.0 }) |angle| {
            const cs = phase.scaledTrig(phase.Host{}, angle, scale);
            try std.testing.expectEqual(@as(f32, @floatCast(@cos(angle) * scale)), @as(f32, @floatCast(cs.cos)));
            try std.testing.expectEqual(@as(f32, @floatCast(@sin(angle) * scale)), @as(f32, @floatCast(cs.sin)));
        }
    }
}
