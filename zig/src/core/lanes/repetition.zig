//! Hugging Face repetition processing, once per distinct ID, in FP32 and never rounded back to BF16.
const std = @import("std");

/// The shared host reference: negative values are multiplied by `factor`, others divided, once per distinct ID.
pub fn apply(a: std.mem.Allocator, values: []f32, factor: f32, ids: []const u32) !void {
    if (!(factor > 0) or !std.math.isFinite(factor)) return error.BadRepetitionPenalty;
    if (factor == 1) return;
    const words = (values.len + 63) / 64;
    const seen = try a.alloc(u64, words);
    defer a.free(seen);
    @memset(seen, 0);
    for (ids) |id| {
        if (id >= values.len) return error.BadHistoryToken;
        const bit = @as(u64, 1) << @intCast(id % 64);
        if (seen[id / 64] & bit != 0) continue;
        seen[id / 64] |= bit;
        const v = &values[id];
        v.* = if (v.* < 0) v.* * factor else v.* / factor;
    }
}

test "repetition: sign, zero, duplicates, prompt-only IDs and identity" {
    var values = [_]f32{ 1.5, -2, 0, -0.0, 4 };
    try apply(std.testing.allocator, &values, 1.1, &.{ 0, 0, 1, 2 });
    try std.testing.expectEqual(@as(f32, 1.5) / @as(f32, 1.1), values[0]);
    try std.testing.expectEqual(@as(f32, -2) * @as(f32, 1.1), values[1]);
    try std.testing.expectEqual(@as(f32, 0), values[2]);
    try std.testing.expect(std.math.signbit(values[3]));
    try std.testing.expectEqual(@as(f32, 4), values[4]);
    try apply(std.testing.allocator, &values, 1, &.{});
    try std.testing.expectEqual(@as(f32, 1.5) / @as(f32, 1.1), values[0]);
    try std.testing.expectError(error.BadHistoryToken, apply(std.testing.allocator, &values, 1.1, &.{5}));
    try std.testing.expectError(error.BadRepetitionPenalty, apply(std.testing.allocator, &values, 0, &.{}));
    try std.testing.expectError(error.BadRepetitionPenalty, apply(std.testing.allocator, &values, std.math.nan(f32), &.{}));
}

test "repetition: factors above and below one keep FP32 division and multiplication" {
    var values = [_]f32{ 1.0, -1.0, 0.1 };
    try apply(std.testing.allocator, &values, 0.9, &.{ 0, 1, 2 });
    try std.testing.expectEqual(@as(f32, 1.0) / @as(f32, 0.9), values[0]);
    try std.testing.expectEqual(@as(f32, -1.0) * @as(f32, 0.9), values[1]);
    try std.testing.expectEqual(@as(f32, 0.1) / @as(f32, 0.9), values[2]);
    var back = [_]f32{ 1.1, -1.1 };
    try apply(std.testing.allocator, &back, 1.1, &.{ 0, 1 });
    try std.testing.expectEqual(@as(f32, 1.1) / @as(f32, 1.1), back[0]);
    try std.testing.expectEqual(@as(f32, -1.1) * @as(f32, 1.1), back[1]);
}

test "repetition: the transformed value is the FP32 quotient, not a BF16 round trip" {
    var values = [_]f32{1.0};
    try apply(std.testing.allocator, &values, 1.1, &.{0});
    const exact = @as(f32, 1.0) / @as(f32, 1.1);
    try std.testing.expectEqual(exact, values[0]);
    const rounded: f32 = @bitCast(@as(u32, @bitCast(exact)) & 0xffff0000);
    try std.testing.expect(rounded != values[0]);
}

test "repetition: the transformed FP32 values drive greedy and keyed selection" {
    var values = [_]f32{ 1.0, -2.0 };
    try apply(std.testing.allocator, &values, 1.1, &.{ 0, 1 });
    try std.testing.expect(values[0] > values[1]);
    const ids = [_]u64{ 0, 1 };
    const wide = [_]f64{ values[0], values[1] };
    try std.testing.expectEqual(@as(u64, 0), try @import("sampling.zig").choose(std.testing.allocator, &wide, &ids, 7, .{ .seed = 1, .temperature = 0 }));
    const one = try @import("sampling.zig").choose(std.testing.allocator, &wide, &ids, 7, .{ .seed = 1, .temperature = 0.5, .top_k = 1 });
    try std.testing.expectEqual(@as(u64, 0), one);
}
