//! Where a prompt's prefill chunks end: the rows of each chunk and the stream's cut points.
const std = @import("std");

/// A prompt whose cached and new rows are at most this many is fed in `small` steps.
pub const short_prompt_cap: usize = 256;

/// The next chunk's end past `at`: this Mac's `rows` (`small` for a short prompt), cut at the stream's first mark.
pub fn stepEnd(base: usize, at: usize, len: usize, rows: usize, small: usize, marks: []const []const u32) usize {
    const step = if (base + len <= short_prompt_cap) @min(rows, small) else rows;
    var end = @min(len, at + step);
    for (marks) |list| for (list) |x| if (x > base + at and x < base + end) {
        end = x - base;
    };
    return end;
}
