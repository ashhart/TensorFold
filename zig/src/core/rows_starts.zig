//! Planned-prompt start predicates shared by row lookup and page policy.
const std = @import("std");

pub fn sameBelow(starts: []const u32, kept: []const u32, at: u32) bool {
    var n: usize = 0;
    while (n < starts.len and starts[n] < at) n += 1;
    return std.mem.eql(u32, starts[0..n], kept) and std.mem.indexOfScalar(u32, starts, at) != null;
}

pub fn onGrid(kept: []const u32, at: u32, grid: u32) bool {
    if (kept.len != (at -| 1) / grid) return false;
    for (kept, 1..) |k, i| if (k != i * grid) return false;
    return true;
}
