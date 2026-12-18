//! Where a prompt's prefill chunks end, so each row takes the same kernels whatever the Mac's prompt chunk (#5917).
const std = @import("std");

/// A prompt whose cached and new rows are at most this many is fed in `small` steps.
pub const short_prompt_cap: usize = 256;
/// Every prompt chunk (128, 512 or 4096 rows) is a multiple of this, so chunks keep their segment's query-tile grid.
pub const align_rows: usize = 128;
/// A chunk of at most this many rows takes the decode-shaped kernels (attention_plan.split_rows).
pub const small_rows: usize = 64;

/// The next chunk's end, past `at`: a long segment's last remainder of at most `small_rows` past whole blocks is alone.
pub fn stepEnd(base: usize, at: usize, len: usize, rows: usize, small: usize, marks: []const []const u32) usize {
    const short = base + len <= short_prompt_cap;
    const step = if (short) @min(rows, small) else rows;
    std.debug.assert(step > 0 and at < len);
    var seg_end = len;
    for (marks) |list| { // each list ascends, as `Stream.chunks` and `reuse.marks` do
        const i = firstAtLeast(list, base + at + 1);
        if (i < list.len and list[i] < base + seg_end) seg_end = list[i] - base;
    }
    var end = @min(seg_end, at + step);
    if (!short) {
        const left = seg_end - at;
        const tail = left % align_rows;
        if (tail > 0 and tail <= small_rows and left > tail) end = @min(end, seg_end - tail);
    }
    return end;
}

/// Whether ascending `list` holds `pos`, in O(log n) per chunk rather than a scan of every mark.
pub fn hasMark(list: []const u32, pos: usize) bool {
    const i = firstAtLeast(list, pos);
    return i < list.len and list[i] == pos;
}

/// The index of the first mark at or past `pos` in ascending `list` (its length when none is).
fn firstAtLeast(list: []const u32, pos: usize) usize {
    var lo: usize = 0;
    var hi = list.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (list[mid] < pos) lo = mid + 1 else hi = mid;
    }
    return lo;
}

test {
    _ = @import("prefill_steps_test.zig");
}
