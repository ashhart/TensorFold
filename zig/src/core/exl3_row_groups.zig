//! Shared serial-order EXL3 row-group geometry.
const std = @import("std");
const mtl = @import("metal");
/// A launch of 2 to 16 rows: rows each lane keeps (rp) and lanes that share a column's decode (q).
pub const RowGroup = struct {
    rp: u32,
    q: u32,

    /// One-simdgroup threadgroups for `count` rows of `n` columns.
    pub fn groups(g: RowGroup, n: usize, count: usize) mtl.Size {
        return .{ .width = n * g.q / 32, .height = (count + g.rp * g.q - 1) / (g.rp * g.q) };
    }

    /// Its kernel's host name, `tf_exl3_matmul_rows{rp}x{q}`.
    pub fn name(g: RowGroup, buf: *[32]u8) []const u8 {
        return std.fmt.bufPrint(buf, "tf_exl3_matmul_rows{d}x{d}", .{ g.rp, g.q }) catch unreachable;
    }
};

/// The launches of 2, 3-4, 5-8 and 9-16 rows (`tf_exl3_matmul_rows{rp}x{q}`).
pub const row_groups = [_]RowGroup{ .{ .rp = 1, .q = 2 }, .{ .rp = 1, .q = 4 }, .{ .rp = 1, .q = 8 }, .{ .rp = 2, .q = 8 } };

/// The group of `row_groups` that takes `count` rows.
pub fn rowsGroup(count: usize) usize {
    return std.math.log2_int_ceil(usize, count) - 1;
}

pub const small = RowGroup{ .rp = 4, .q = 8 };
pub fn group(count: usize) RowGroup {
    return if (count > 16) small else row_groups[rowsGroup(count)];
}
