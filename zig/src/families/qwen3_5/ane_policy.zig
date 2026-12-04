//! The fp16 Neural Engine prompt share is selected explicitly, on any chip whose ANE answers.
const std = @import("std");
pub const default_rows: u32 = 0;
/// Loading the optional fp16 share does not establish exact output identity with the GPU path.
pub const exact_output_qualified = false;
/// 32 MiB is the 27B's measured bound; these programs hold less and it stays a safe price.
pub const build_runtime_overhead: ?u64 = 32 << 20;

pub fn rows(value: ?[]const u8) !u32 {
    return if (value) |text| std.fmt.parseInt(u32, text, 10) else default_rows;
}

/// Any Neural Engine can hold the row share; tensor units are not part of this family's gate.
pub fn requested(n: u32) bool {
    return n > 0;
}

test "ANE policy: the default is off and an explicit row count selects the opt-in" {
    try std.testing.expectEqual(@as(u32, 0), try rows(null));
    try std.testing.expectEqual(@as(u32, 0), try rows("0"));
    try std.testing.expectEqual(@as(u32, 12), try rows("12"));
    try std.testing.expect(!requested(0));
    try std.testing.expect(requested(12));
    try std.testing.expect(!exact_output_qualified);
}

test "ANE policy: malformed and overflowing overrides keep refusing" {
    try std.testing.expectError(error.InvalidCharacter, rows(""));
    try std.testing.expectError(error.Overflow, rows("-1"));
    try std.testing.expectError(error.InvalidCharacter, rows("no"));
    try std.testing.expectError(error.Overflow, rows("4294967296"));
}
