//! The unchanged final normalization, feature capture and last-row unembedding geometry.
const std = @import("std");
pub const Plan = struct { work_rows: usize, logits_rows: usize, logits_row: usize, capture_rows: usize };

pub fn plan(rows: usize, all: bool, taps: bool) Plan {
    std.debug.assert(rows > 0);
    return .{
        .work_rows = if (all or taps) rows else 1,
        .logits_rows = if (all) rows else 1,
        .logits_row = if (!all and taps) rows - 1 else 0,
        .capture_rows = if (taps) rows else 0,
    };
}
