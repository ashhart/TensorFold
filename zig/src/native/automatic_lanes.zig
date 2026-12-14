//! A family-specific ceiling on an automatic request; an explicit count stays exact for admission to refuse.
const std = @import("std");

pub fn bounded(lanes: u32, fixed: bool, limit: u32) u32 {
    return if (fixed) lanes else @min(lanes, limit);
}

/// Automatic requests shrink to the largest complete memory fit; explicit requests stay unchanged for refusal.
pub fn fitting(bytes: u64, base: u64, window: usize, requested: u64, fixed: bool, stream_fixed: u64, stream_token: u64, shared_token: u64) u64 {
    var streams = requested;
    if (!fixed) {
        const tokens: u64 = @intCast(window);
        while (streams > 1 and base + streams * (stream_fixed + stream_token * tokens) + shared_token * tokens > bytes) streams -= 1;
    }
    return streams;
}

test "automatic lane ceilings preserve explicit admission requests" {
    try std.testing.expectEqual(@as(u32, 8), bounded(64, false, 8));
    try std.testing.expectEqual(@as(u32, 32), bounded(64, false, 32));
    try std.testing.expectEqual(@as(u32, 8), bounded(8, true, 8));
    try std.testing.expectEqual(@as(u32, 9), bounded(9, true, 8));
    try std.testing.expectEqual(@as(u32, 32), bounded(32, true, 32));
    try std.testing.expectEqual(@as(u32, 33), bounded(33, true, 32));

    try std.testing.expectEqual(@as(u32, 0), bounded(0, false, 8));
}

test "automatic lane memory fit preserves explicit admission requests" {
    const budget = 100 + 8 * (100 + 10) + 20;
    try std.testing.expect(100 + 64 * (100 + 10) + 20 > budget);
    try std.testing.expectEqual(@as(u64, 8), fitting(budget, 100, 1, 64, false, 100, 10, 20));
    try std.testing.expectEqual(@as(u64, 64), fitting(budget, 100, 1, 64, true, 100, 10, 20));
}
