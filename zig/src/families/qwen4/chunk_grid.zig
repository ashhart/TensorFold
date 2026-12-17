//! Opt-in chunk-invariant Qwen4 Metal prefill cadence: every prompt forward ends on one fixed absolute grid.
const std = @import("std");

pub const env_name = "TF_QWEN4_METAL_CHUNK_INVARIANT_PREFILL";

/// A tile holds whole 128-key attention tiles, 64-row DeltaNet blocks and 16-row staging groups.
pub const quantum = 128;

/// Exactly 0 or 1 through the registry; unset is 0 and any other text is refused by name.
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// The fixed tile of an engine whose prompt window is `window` rows: whole quanta within it, or the window itself.
pub fn tileFor(window: usize) usize {
    if (window < quantum) return @max(window, 1);
    return window / quantum * quantum;
}

/// A forward ends at the next absolute grid point, a lane cap, a required cut or the prompt end.
pub fn end(tile: usize, filled: usize, prompt_len: usize, max_rows: usize, mark: ?usize) usize {
    std.debug.assert(tile > 0 and filled < prompt_len);
    var e = (filled / tile + 1) * tile;
    if (max_rows > 0 and max_rows < e - filled) {
        const capped = filled + max_rows;
        const snapped = capped / quantum * quantum; // a capped chunk keeps the quantum grid when it can
        e = if (snapped > filled) snapped else capped;
    }
    if (mark) |m| if (m > filled) {
        e = @min(e, m);
    };
    return @min(e, prompt_len);
}

/// The first of ascending `cuts` past `filled`, if any.
pub fn firstAfter(cuts: []const u32, filled: usize) ?usize {
    for (cuts) |c| if (c > filled) return c;
    return null;
}

/// Every forward's end for a prompt filled from `start`, as the adapter cuts it; for tests and footprint checks.
pub fn schedule(a: std.mem.Allocator, tile: usize, start: usize, prompt_len: usize, max_rows: usize, marks: []const u32) ![]usize {
    var out: std.ArrayList(usize) = .empty;
    errdefer out.deinit(a);
    var at = start;
    while (at < prompt_len) {
        at = end(tile, at, prompt_len, max_rows, firstAfter(marks, at));
        try out.append(a, at);
    }
    return out.toOwnedSlice(a);
}

/// The most rows any forward of `ends` (from `start`) takes: the working-buffer footprint of the schedule.
pub fn widest(start: usize, ends: []const usize) usize {
    var most: usize = 0;
    var at = start;
    for (ends) |e| {
        most = @max(most, e - at);
        at = e;
    }
    return most;
}
