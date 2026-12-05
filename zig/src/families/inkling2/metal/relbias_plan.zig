//! Pure dispatch policy and scratch geometry for Metal's reusable relative-bias table.
const std = @import("std");

pub const extent = 1024;
pub const heads = 24;
pub const kv_heads = 8;
pub const default_min_context = 15 * 16384 + 1;
pub const Kind = enum { scalar, gqa, other };
pub const Args = extern struct { heads: u32, kv_heads: u32 };

pub fn enabled(
    min_context: u32,
    context: usize,
    query_heads: u32,
    key_value_heads: u32,
    window: u32,
    segments: usize,
    tree: bool,
    kind: Kind,
) bool {
    return query_heads == heads and
        key_value_heads == kv_heads and
        min_context > 0 and context >= min_context and window == 0 and segments == 1 and !tree and kind != .other;
}

pub fn scratchBytes(rows: usize) usize {
    return rows * heads * extent * 2;
}

pub fn offset(row: usize, head: usize, distance: usize) usize {
    std.debug.assert(head < heads and distance < extent);
    return (row * heads + head) * extent + distance;
}

/// One warp projects three query heads over a 32-key distance tile.
pub fn grid(rows: usize) error{Inkling2RelBiasHeads}![3]u32 {
    if (rows == 0) return error.Inkling2RelBiasHeads;
    return .{ @intCast(rows * kv_heads), extent / 32, 1 };
}

test "the table gate follows sixteen active global chunks" {
    try std.testing.expectEqual(@as(u32, 245761), default_min_context);
    try std.testing.expect(!enabled(default_min_context, 245760, heads, kv_heads, 0, 1, false, .gqa));
    try std.testing.expect(enabled(default_min_context, 245761, heads, kv_heads, 0, 1, false, .gqa));
}
