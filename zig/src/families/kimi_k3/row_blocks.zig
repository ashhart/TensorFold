//! Rows a pass of K3's scalar split-K row kernels: a verify window of 9 to 15 rows reads each weight once.
const std = @import("std");

/// The row blocks dense.metal instantiates for k3_rows (bf16 and fp32 out) and k3_glu, smallest first.
pub const sizes = [_]u32{ 1, 2, 4, 8, 16 };

/// The block `rows` runs on: the smallest that holds them, else the largest (several passes).
pub fn index(rows: u32) usize {
    for (sizes, 0..) |rb, i| if (rows <= rb) return i;
    return sizes.len - 1;
}

/// Passes over the weights for `rows` rows; each pass reads every weight row once.
pub fn passes(rows: u32) u32 {
    return std.math.divCeil(u32, rows, sizes[index(rows)]) catch unreachable;
}

test "a verify window reads each weight once" {
    for (1..17) |r| try std.testing.expectEqual(@as(u32, 1), passes(@intCast(r)));
    try std.testing.expectEqual(@as(usize, 4), index(9));
    try std.testing.expectEqual(@as(u32, 2), passes(17));
    try std.testing.expectEqual(@as(u32, 16), passes(256));
}
