//! Payload ranges inside a quantized shard's sections: two records may not share words, scales or table bytes.
const std = @import("std");

/// A record's range in one section, in that section's units (words, halves or bytes); `end` is bounds-checked first.
pub const Range = struct { section: u8, off: u64, len: u64 };

/// Whether `a` and `b` share a unit of one section without being the same range (an exact copy may be deduplicated).
pub fn partlyShared(a: Range, b: Range) bool {
    if (a.section != b.section or a.len == 0 or b.len == 0) return false;
    if (a.off == b.off and a.len == b.len) return false;
    return a.off < b.off + b.len and b.off < a.off + a.len;
}

/// The first record (by index) whose `k` ranges partly share a unit with its own or an earlier record's, else null.
pub fn firstShared(n: usize, ctx: anytype, comptime k: usize, comptime rangesOf: fn (@TypeOf(ctx), usize) [k]Range) ?usize {
    for (0..n) |i| {
        const a = rangesOf(ctx, i);
        for (0..k) |x| for (x + 1..k) |y| if (partlyShared(a[x], a[y])) return i;
        for (0..i) |j| {
            const b = rangesOf(ctx, j);
            for (a) |ra| for (b) |rb| if (partlyShared(ra, rb)) return i;
        }
    }
    return null;
}

test "ranges: a partial overlap is shared, an exact copy, a neighbour, another section or an empty range is not" {
    const w = 0;
    try std.testing.expect(partlyShared(.{ .section = w, .off = 0, .len = 8 }, .{ .section = w, .off = 4, .len = 8 }));
    try std.testing.expect(partlyShared(.{ .section = w, .off = 0, .len = 8 }, .{ .section = w, .off = 0, .len = 4 }));
    try std.testing.expect(!partlyShared(.{ .section = w, .off = 0, .len = 8 }, .{ .section = w, .off = 0, .len = 8 }));
    try std.testing.expect(!partlyShared(.{ .section = w, .off = 0, .len = 8 }, .{ .section = w, .off = 8, .len = 8 }));
    try std.testing.expect(!partlyShared(.{ .section = w, .off = 0, .len = 8 }, .{ .section = 1, .off = 4, .len = 8 }));
    try std.testing.expect(!partlyShared(.{ .section = w, .off = 0, .len = 0 }, .{ .section = w, .off = 0, .len = 8 }));
}
