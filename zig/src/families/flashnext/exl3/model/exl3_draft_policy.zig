//! Shared-round draft depth and confidence caps for offloaded EXL3 expert pools.
const std = @import("std");

pub const tight_lines: usize = 48;
pub const medium_lines: usize = 128;
pub const sampled_shared_stop: f64 = 0.6;

/// Greedy chain depth cap on shared rounds for offloaded EXL3 pools.
pub fn greedyDepth(pool_lines: usize, shared: bool, depth_greedy: usize) usize {
    if (!shared or pool_lines == 0) return depth_greedy;
    if (pool_lines <= tight_lines) return @min(depth_greedy, 4);
    if (pool_lines <= medium_lines) return @min(depth_greedy, 6);
    return depth_greedy;
}

/// Sampled chain depth cap on shared rounds for offloaded EXL3 pools.
pub fn sampledDepth(pool_lines: usize, shared: bool, depth: usize) usize {
    if (!shared or pool_lines == 0) return depth;
    if (pool_lines <= tight_lines) return @min(depth, 3);
    if (pool_lines <= medium_lines) return @min(depth, 4);
    return depth;
}

/// Sampled chain confidence floor on offloaded shared rounds (never loosens a stricter user floor).
pub fn sampledStop(pool_lines: usize, shared: bool, confidence: f64) f64 {
    if (!shared or pool_lines == 0 or pool_lines > medium_lines) return confidence;
    if (confidence > sampled_shared_stop) return confidence;
    return sampled_shared_stop;
}

test "exl3: draft policy preserves lone-stream and resident limits" {
    try std.testing.expectEqual(@as(usize, 8), greedyDepth(32, false, 8));
    try std.testing.expectEqual(@as(usize, 8), greedyDepth(0, true, 8));
    try std.testing.expectEqual(@as(usize, 6), sampledDepth(32, false, 6));
    try std.testing.expectEqual(@as(usize, 6), sampledDepth(0, true, 6));
    try std.testing.expectEqual(@as(f64, -0.4), sampledStop(32, false, -0.4));
    try std.testing.expectEqual(@as(f64, -0.4), sampledStop(0, true, -0.4));
}

test "exl3: shared-round caps scale across tight, medium, and wide pool tiers" {
    try std.testing.expectEqual(@as(usize, 4), greedyDepth(32, true, 8));
    try std.testing.expectEqual(@as(usize, 6), greedyDepth(64, true, 8));
    try std.testing.expectEqual(@as(usize, 8), greedyDepth(256, true, 8));

    try std.testing.expectEqual(@as(usize, 3), sampledDepth(32, true, 6));
    try std.testing.expectEqual(@as(usize, 4), sampledDepth(64, true, 6));
    try std.testing.expectEqual(@as(usize, 6), sampledDepth(256, true, 6));

    try std.testing.expectEqual(@as(f64, 0.6), sampledStop(32, true, -0.4));
    try std.testing.expectEqual(@as(f64, 0.6), sampledStop(64, true, -0.4));
    try std.testing.expectEqual(@as(f64, -0.4), sampledStop(256, true, -0.4));
    try std.testing.expectEqual(@as(f64, 0.75), sampledStop(32, true, 0.75));
}
