//! The fp16 Neural Engine prompt share is selected explicitly, on any chip whose ANE answers.
const std = @import("std");
pub const default_columns: u32 = 0;
/// Loading the optional fp16 share does not establish exact output identity with the GPU path.
pub const exact_output_qualified = false;
/// 32 MiB stays the measured bound; this family's programs hold no more and it remains a safe price.
pub const build_runtime_overhead: ?u64 = 32 << 20;

/// A share owns whole 512-column groups of the projection and always leaves the GPU a compilable tail.
pub fn requested(n: u32, intermediate: usize) bool {
    if (n == 0 or n >= intermediate or n % 512 != 0) return false;
    return (intermediate - n) % 64 == 0;
}

pub fn columns(value: ?[]const u8, intermediate: usize) !u32 {
    const n = if (value) |text| try std.fmt.parseInt(u32, text, 10) else default_columns;
    if (n != 0 and !requested(n, intermediate)) return error.BadAneColumns;
    return n;
}

test "ANE policy: the default is off and an explicit column count selects the opt-in" {
    try std.testing.expectEqual(@as(u32, 0), try columns(null, 6144));
    try std.testing.expectEqual(@as(u32, 0), try columns("0", 6144));
    try std.testing.expectEqual(@as(u32, 2048), try columns("2048", 6144));
    try std.testing.expect(!requested(0, 6144));
    try std.testing.expect(requested(2048, 6144));
    try std.testing.expect(!exact_output_qualified);
}

test "ANE policy: malformed, oversized and off-pipeline overrides keep refusing" {
    try std.testing.expectError(error.InvalidCharacter, columns("", 6144));
    try std.testing.expectError(error.Overflow, columns("-1", 6144));
    try std.testing.expectError(error.InvalidCharacter, columns("no", 6144));
    try std.testing.expectError(error.Overflow, columns("4294967296", 6144));
    try std.testing.expectError(error.BadAneColumns, columns("12", 6144));
    try std.testing.expectError(error.BadAneColumns, columns("6144", 6144));
    try std.testing.expectError(error.BadAneColumns, columns("6208", 6144));
}
