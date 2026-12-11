//! Smaller grids over the unchanged TFP6 bucket prefix; no quantization, tile or reduction changes.
pub const default_on = false;
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN4_TFP6_TIGHT_TILES", default_on);
}

/// A nonempty tile holds at least one of rows * top slots; the remaining tail entries are zero-count no-ops.
pub fn gridTiles(capacity: usize, rows: usize, top: usize, on: bool) usize {
    if (!on or rows == 0 or rows > 16 or (top != 1 and top != 8)) return capacity;
    return @min(capacity, rows * top);
}
