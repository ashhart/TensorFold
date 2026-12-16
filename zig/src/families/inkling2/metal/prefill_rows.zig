//! Inkling 2 Metal prompt chunk rows: main's 256 unless TF_INK2_PREFILL_1024=1; buffers hold 1024.
const std = @import("std");

pub const env = "TF_INK2_PREFILL_1024";
/// main's chunk and prompt-cache grid.
pub const default_rows = 256;
/// The scratch capacity and the opt-in chunk.
pub const wide_rows = 1024;

/// Beside other streams a chunk is at most 256 rows whatever the width: their rounds wait no longer than a short chunk.
pub const busy_rows = 256;

pub fn step(wide: bool) u32 {
    return if (wide) wide_rows else default_rows;
}

/// prefill.step's chunk cap: the caller's `max_rows` (0: none), held to `busy_rows` while another stream is open.
pub fn stepCap(max_rows: u32, streams: usize) u32 {
    const busy: u32 = if (streams > 1) busy_rows else 0;
    return if (max_rows > 0 and busy > 0) @min(max_rows, busy) else @max(max_rows, busy);
}

/// prefill.feedChunk's cut at `base` with `left` ids to go: `rows` (or a smaller `cap`), ended at the first stop.
pub fn cut(base: usize, left: usize, rows: u32, cap: u32, stops: []const []const u32) usize {
    var end: usize = @min(left, if (cap > 0) @min(rows, cap) else rows);
    for (stops) |list| for (list) |x| if (x > base and x < base + end) {
        end = x - base;
    };
    return end;
}

test "inkling2 prefill rows: unset keeps main's 256-row chunk, the opt-in takes the 1024-row capacity" {
    try std.testing.expectEqual(@as(u32, 256), step(false));
    try std.testing.expectEqual(@as(u32, 1024), step(true));
    try std.testing.expect(default_rows <= wide_rows and wide_rows % default_rows == 0);
}

test "inkling2 prefill rows: a cut takes the width, the cap and the first stop inside it, and the busy cap is 256" {
    const stops = [_][]const u32{ &.{ 300, 40 }, &.{1100} };
    try std.testing.expectEqual(@as(usize, 40), cut(0, 5000, wide_rows, 0, &stops));
    try std.testing.expectEqual(@as(usize, 260), cut(40, 5000, wide_rows, 0, &stops));
    try std.testing.expectEqual(@as(usize, 256), cut(300, 5000, default_rows, 0, &stops));
    try std.testing.expectEqual(@as(usize, 800), cut(300, 5000, wide_rows, 0, &stops));
    try std.testing.expectEqual(@as(usize, 7), cut(1100, 7, wide_rows, 0, &stops));
    try std.testing.expectEqual(@as(usize, 100), cut(1100, 5000, wide_rows, 100, &stops));
    try std.testing.expectEqual(@as(u32, 0), stepCap(0, 1));
    try std.testing.expectEqual(@as(u32, 256), stepCap(0, 2));
    try std.testing.expectEqual(@as(u32, 64), stepCap(64, 3));
    try std.testing.expectEqual(@as(u32, 256), stepCap(1024, 2));
    try std.testing.expectEqual(@as(u32, 1024), stepCap(1024, 1));
}
