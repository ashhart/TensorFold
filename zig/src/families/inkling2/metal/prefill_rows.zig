//! Inkling 2 Metal prompt chunk rows: main's 256 unless TF_INK2_PREFILL_1024=1; buffers hold 1024.
const std = @import("std");

pub const env = "TF_INK2_PREFILL_1024";
/// main's chunk and prompt-cache grid.
pub const default_rows = 256;
/// The scratch capacity and the opt-in chunk.
pub const wide_rows = 1024;

pub fn step(wide: bool) u32 {
    return if (wide) wide_rows else default_rows;
}

test "inkling2 prefill rows: unset keeps main's 256-row chunk, the opt-in takes the 1024-row capacity" {
    try std.testing.expectEqual(@as(u32, 256), step(false));
    try std.testing.expectEqual(@as(u32, 1024), step(true));
    try std.testing.expect(default_rows <= wide_rows and wide_rows % default_rows == 0);
}
