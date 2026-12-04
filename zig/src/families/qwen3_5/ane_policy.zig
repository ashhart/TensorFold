//! The fp16 Neural Engine prompt share is selected explicitly, on any chip whose ANE answers.
const std = @import("std");
pub const default_columns: u32 = 0;
/// Loading the optional fp16 share does not establish exact output identity with the GPU path.
pub const exact_output_qualified = false;
/// 32 MiB is the 27B's measured bound; these programs hold less and it stays a safe price.
pub const build_runtime_overhead: ?u64 = 32 << 20;

/// The intermediate columns a share may own: the GPU's rest must land on a compiled qmm pipeline
/// (intermediate 6144, so the rest is 4096, 2048 or 512).
pub const splits = [_]u32{ 2048, 4096, 5632 };

pub fn columns(value: ?[]const u8) !u32 {
    const n = if (value) |text| try std.fmt.parseInt(u32, text, 10) else default_columns;
    if (n != 0 and !requested(n)) return error.BadAneColumns;
    return n;
}

/// Any Neural Engine can hold the column share; tensor units are not part of this family's gate.
pub fn requested(n: u32) bool {
    for (splits) |s| if (s == n) return true;
    return false;
}

test "ANE policy: the default is off and an explicit column count selects the opt-in" {
    try std.testing.expectEqual(@as(u32, 0), try columns(null));
    try std.testing.expectEqual(@as(u32, 0), try columns("0"));
    try std.testing.expectEqual(@as(u32, 2048), try columns("2048"));
    try std.testing.expect(!requested(0));
    try std.testing.expect(requested(2048));
    try std.testing.expect(!exact_output_qualified);
}

test "ANE policy: malformed, overflowing and off-pipeline overrides keep refusing" {
    try std.testing.expectError(error.InvalidCharacter, columns(""));
    try std.testing.expectError(error.Overflow, columns("-1"));
    try std.testing.expectError(error.InvalidCharacter, columns("no"));
    try std.testing.expectError(error.Overflow, columns("4294967296"));
    try std.testing.expectError(error.BadAneColumns, columns("12"));
    try std.testing.expectError(error.BadAneColumns, columns("6144"));
}
