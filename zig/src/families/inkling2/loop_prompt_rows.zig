//! Opt-in CUDA Inkling 2 Mini prompt pass-row cap (`TF_INKLING2_PROMPT_ROWS`) for 32 GB VRAM budgets.
const std = @import("std");
const env = @import("sys").environment;

/// Read `TF_INKLING2_PROMPT_ROWS`, falling back to `max_rows` and 64-aligning within `[min_rows, max_rows]`.
pub fn read(min_rows: usize, max_rows: usize) usize {
    const raw = env.read(?u32, "TF_INKLING2_PROMPT_ROWS", null) catch return max_rows;
    return clamp(raw, min_rows, max_rows);
}

/// Clamp an optional row override into `[min_rows, max_rows]` and round down to a multiple of 64.
pub fn clamp(raw: ?u32, min_rows: usize, max_rows: usize) usize {
    const n: usize = raw orelse return max_rows;
    const clamped = std.math.clamp(n, min_rows, max_rows);
    return clamped - (clamped % 64);
}

test "loop_prompt_rows: clamp preserves default 8192 and 64-aligns TF_INKLING2_PROMPT_ROWS" {
    try std.testing.expectEqual(@as(usize, 8192), clamp(null, 2048, 8192));
    try std.testing.expectEqual(@as(usize, 4096), clamp(4096, 2048, 8192));
    try std.testing.expectEqual(@as(usize, 2048), clamp(1024, 2048, 8192));
    try std.testing.expectEqual(@as(usize, 8192), clamp(16384, 2048, 8192));
    try std.testing.expectEqual(@as(usize, 4096), clamp(4100, 2048, 8192));
}
