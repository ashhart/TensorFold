//! Policy helpers for prefill tail-window tap gating and full-prompt DFlash2 warm absorb.
const std = @import("std");

/// First prompt token position DFlash2 can attend from after prefill: [prompt_len -| (window + block), prompt_len).
pub fn tailStart(prompt_len: usize, window: usize, block: usize) usize {
    return prompt_len -| (window + block);
}

/// Whether a prefill chunk ending at `chunk_end` overlaps DFlash2's active context window and needs tap capture.
pub fn chunkNeedsTaps(chunk_end: usize, prompt_len: usize, window: usize, block: usize) bool {
    if (prompt_len == 0 or chunk_end == 0) return false;
    return chunk_end > tailStart(prompt_len, window, block);
}

/// Prompt rows from `start` that `Drafted.take` absorbs: includes the last prompt row when `warm_last_row` is true.
pub fn takeRows(start: u64, chunk_rows: u32, prompt_len: usize, warm_last_row: bool) u32 {
    if (prompt_len == 0 or chunk_rows == 0) return 0;
    const limit: u64 = if (warm_last_row) prompt_len else prompt_len - 1;
    if (start >= limit) return 0;
    return @intCast(@min(@as(u64, chunk_rows), limit - start));
}

/// Whether absorbing `absorbed` rows starting at `start` warmed the final prompt row (`prompt_len - 1`).
pub fn reachedLastRow(start: u64, absorbed: u32, prompt_len: usize, warm_last_row: bool) bool {
    return warm_last_row and absorbed > 0 and prompt_len > 0 and start + absorbed == prompt_len;
}
