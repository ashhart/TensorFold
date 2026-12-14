//! Remap tree grammar masks to the chain rows selected by the resolver.
const std = @import("std");

pub fn chain(gpa: std.mem.Allocator, masks: []const u32, tree_rows: usize, rows: []const u8) ![]u32 {
    if (masks.len == 0) return &.{};
    if (tree_rows == 0 or masks.len % tree_rows != 0) return error.InvalidGrammarMasks;
    const words = masks.len / tree_rows;
    const out = try gpa.alloc(u32, rows.len * words);
    for (rows, 0..) |row, i| @memcpy(out[i * words ..][0..words], masks[@as(usize, row) * words ..][0..words]);
    return out;
}
