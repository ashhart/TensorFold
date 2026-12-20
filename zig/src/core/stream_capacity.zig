//! Estimated concurrent streams at 4K, 16K and 32K tokens of context, and the advised request queue depth.
const std = @import("std");

/// The contexts each estimate is for, in tokens.
pub const contexts = [_]u32{ 4096, 16384, 32768 };

/// Streams that fit at each of `contexts`; 0: none fits there (past the model's context or the memory left).
pub const Estimate = struct {
    streams: [contexts.len]u32,
    /// The most streams one engine serves; an estimate never passes it.
    ceiling: u32,
};

/// Streams of `per_stream[i]` bytes each that fit in `free` bytes, at most `ceiling`; a 0-byte stream fits none.
pub fn estimate(free: u64, per_stream: [contexts.len]u64, ceiling: u32) Estimate {
    var out: Estimate = .{ .streams = undefined, .ceiling = ceiling };
    for (&out.streams, per_stream) |*n, bytes| n.* = if (bytes == 0) 0 else @intCast(@min(free / bytes, ceiling));
    return out;
}

/// The advised queue of waiting requests: twice the lanes, and never under 32.
pub fn advisedQueueDepth(lanes: u32) u32 {
    return @max(32, lanes *| 2);
}

/// `--queue-depth`'s in-flight cap: the lanes running plus that many waiting; null: no cap set.
pub fn inflightCap(lanes: u32, queue_depth: ?u32) ?u32 {
    const depth = queue_depth orelse return null;
    return lanes +| depth;
}

/// One startup line: the three estimates, the queue depth in force or advised, and the decode gap.
pub fn line(buf: []u8, e: ?Estimate, lanes: u32, queue_depth: ?u32, gap_ms: u32) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    w.writeAll("capacity:") catch return "";
    if (e) |est| {
        w.writeAll(" estimated streams") catch return "";
        for (contexts, est.streams) |ctx, n| w.print(" {d}K={d}", .{ ctx / 1024, n }) catch return "";
        w.writeAll(";") catch return "";
    }
    w.print(" lanes {d};", .{lanes}) catch return "";
    if (queue_depth) |q| w.print(" queue depth {d};", .{q}) catch return "" else w.print(" queue depth advised {d} (unset: unbounded);", .{advisedQueueDepth(lanes)}) catch return "";
    if (gap_ms > 0) w.print(" decode gap {d} ms", .{gap_ms}) catch return "" else w.writeAll(" decode gap off") catch return "";
    return w.buffered();
}

test "stream capacity: whole streams that fit, held to the ceiling; a 0-byte cost fits none" {
    const e = estimate(100, .{ 10, 30, 0 }, 8);
    try std.testing.expectEqual([_]u32{ 8, 3, 0 }, e.streams);
    try std.testing.expectEqual(@as(u32, 8), e.ceiling);
    try std.testing.expectEqual([_]u32{ 0, 0, 0 }, estimate(5, .{ 10, 30, 60 }, 64).streams);
    try std.testing.expectEqual([_]u32{ 64, 64, 64 }, estimate(std.math.maxInt(u64), .{ 1, 1, 1 }, 64).streams);
}

test "stream capacity: queue depth advice is max(32, 2 x lanes); a set depth caps lanes plus depth" {
    try std.testing.expectEqual(@as(u32, 32), advisedQueueDepth(1));
    try std.testing.expectEqual(@as(u32, 32), advisedQueueDepth(16));
    try std.testing.expectEqual(@as(u32, 34), advisedQueueDepth(17));
    try std.testing.expectEqual(@as(u32, 128), advisedQueueDepth(64));
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), advisedQueueDepth(std.math.maxInt(u32)));
    try std.testing.expectEqual(@as(?u32, null), inflightCap(64, null));
    try std.testing.expectEqual(@as(?u32, 64), inflightCap(64, 0));
    try std.testing.expectEqual(@as(?u32, 192), inflightCap(64, 128));
}

test "stream capacity: the startup line names each estimate, the queue and the gap" {
    var buf: [256]u8 = undefined;
    const e = estimate(1000, .{ 10, 40, 80 }, 64);
    try std.testing.expectEqualStrings("capacity: estimated streams 4K=64 16K=25 32K=12; lanes 64; queue depth advised 128 (unset: unbounded); decode gap off", line(&buf, e, 64, null, 0));
    try std.testing.expectEqualStrings("capacity: lanes 8; queue depth 4; decode gap 500 ms", line(&buf, null, 8, 4, 500));
}
