//! Round eligibility for Metal GDP chunking, independent of pipeline availability.
const std = @import("std");

pub fn eligible(single_commit_nokept: bool, rows: u32) bool {
    return single_commit_nokept and rows >= 32;
}

test "NemoChonk Metal GDP chunking starts at 32 rows for a single commit with no kept rows" {
    try std.testing.expectEqual(false, eligible(true, 31));
    try std.testing.expectEqual(true, eligible(true, 32));
    try std.testing.expectEqual(true, eligible(true, 33));
    try std.testing.expectEqual(false, eligible(false, 32));
}
