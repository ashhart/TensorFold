//! Where a prompt's prefill chunks end, so each row takes the same kernels whatever the Mac's prompt chunk (#5917).
const std = @import("std");

/// A prompt whose cached and new rows are at most this many is fed in `small` steps.
pub const short_prompt_cap: usize = 256;
/// Every prompt chunk (128, 512 or 4096 rows) is a multiple of this, so chunks keep their segment's query-tile grid.
pub const align_rows: usize = 128;
/// A chunk of at most this many rows takes the decode-shaped kernels (attention_plan.split_rows).
pub const small_rows: usize = 64;

/// The next chunk's end: a long segment's last remainder of at most `small_rows` past whole blocks is a chunk alone.
pub fn stepEnd(base: usize, at: usize, len: usize, rows: usize, small: usize, marks: []const []const u32) usize {
    const short = base + len <= short_prompt_cap;
    const step = if (short) @min(rows, small) else rows;
    var seg_end = len;
    for (marks) |list| for (list) |x| if (x > base + at and x < base + seg_end) {
        seg_end = x - base;
    };
    var end = @min(seg_end, at + step);
    if (!short) {
        const left = seg_end - at;
        const tail = left % align_rows;
        if (tail > 0 and tail <= small_rows and left > tail) end = @min(end, seg_end - tail);
    }
    return end;
}

test "a long prompt's small remainder is its own chunk at every chunk size; a short prompt keeps its steps" {
    const none = [_][]const u32{};
    // 2571 rows: 2560 in whole blocks, then 11 rows alone, at 128, 512 and 4096-row chunks alike
    try std.testing.expectEqual(@as(usize, 2560), stepEnd(0, 0, 2571, 4096, 64, &none));
    try std.testing.expectEqual(@as(usize, 2571), stepEnd(0, 2560, 2571, 4096, 64, &none));
    try std.testing.expectEqual(@as(usize, 2560), stepEnd(0, 2048, 2571, 512, 64, &none));
    // a remainder over 64 rows rides with its block; a prompt of 256 rows or fewer keeps 64-row steps
    try std.testing.expectEqual(@as(usize, 600), stepEnd(0, 512, 600, 512, 64, &none));
    try std.testing.expectEqual(@as(usize, 64), stepEnd(0, 0, 200, 4096, 64, &none));
    // a cut ends a segment; its remainder is counted from the cut
    const cuts = [_][]const u32{&.{900}};
    try std.testing.expectEqual(@as(usize, 896), stepEnd(0, 0, 3000, 4096, 64, &cuts));
    try std.testing.expectEqual(@as(usize, 900), stepEnd(0, 896, 3000, 4096, 64, &cuts));
}
