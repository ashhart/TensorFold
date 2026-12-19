//! Bounded raw QSA tail staging and canonical per-row persistence for compact CUDA indexed attention.
const std = @import("std");
const qsa = @import("cuda_attention.zig");
const state_layout = @import("state_layout.zig");

/// Temporary raw indexer staging bytes for `rows` incoming rows plus up to `ratio - 1` carried tail rows.
pub fn stageBytes(g: qsa.Geometry, rows: usize) !usize {
    const total_rows = try std.math.add(usize, g.ratio - 1, rows);
    return std.math.mul(usize, try std.math.mul(usize, total_rows, g.index_dim), 2);
}

/// Copy the committed incomplete QSA block tail `[base_block * ratio, start)` into `stage[0..pre_tail]`.
pub fn loadTail(
    backend: anytype,
    state: anytype,
    tail_range: state_layout.Range,
    stage_buf: anytype,
    stage_offset: usize,
    g: qsa.Geometry,
    start: usize,
) !void {
    const pre_tail = start % g.ratio;
    if (pre_tail == 0) return;
    const copy_bytes = try std.math.mul(usize, try std.math.mul(usize, pre_tail, g.index_dim), 2);
    const src = try state.current(tail_range);
    if (copy_bytes > src.len) return error.Qwen4StateRange;
    try backend.copy(stage_buf, stage_offset, src.buffer, src.offset, copy_bytes);
}

fn saveOne(
    backend: anytype,
    state: anytype,
    tail_range: state_layout.Range,
    row_index: usize,
    stage_buf: anytype,
    stage_offset: usize,
    pre_tail: usize,
    ratio: usize,
    row_bytes: usize,
    tail_bytes: usize,
) !void {
    const dst = try state.row(row_index, tail_range);
    if (dst.len < tail_bytes) return error.Qwen4StateRange;
    const end_in_stage = pre_tail + row_index + 1;
    const post_tail = end_in_stage % ratio;
    const keep_bytes = post_tail * row_bytes;
    if (keep_bytes > 0) {
        const src_off = stage_offset + (end_in_stage - post_tail) * row_bytes;
        try backend.copy(dst.buffer, dst.offset, stage_buf, src_off, keep_bytes);
    }
    if (keep_bytes < dst.len) {
        try backend.zero(dst.buffer, dst.offset + keep_bytes, dst.len - keep_bytes);
    }
}

/// Persist canonical post-row incomplete QSA tails into `state.row(...)` with unused tail slots zero-filled.
pub fn saveTails(
    backend: anytype,
    state: anytype,
    tail_range: state_layout.Range,
    stage_buf: anytype,
    stage_offset: usize,
    g: qsa.Geometry,
    start: usize,
    rows: usize,
) !void {
    if (g.ratio <= 1 or tail_range.bytes == 0 or rows == 0) return;
    const row_bytes = try std.math.mul(usize, g.index_dim, 2);
    const tail_bytes = try std.math.mul(usize, g.ratio - 1, row_bytes);
    const pre_tail = start % g.ratio;
    if (state.last_only_run) {
        try saveOne(backend, state, tail_range, rows - 1, stage_buf, stage_offset, pre_tail, g.ratio, row_bytes, tail_bytes);
        return;
    }
    for (0..rows) |r| {
        try saveOne(backend, state, tail_range, r, stage_buf, stage_offset, pre_tail, g.ratio, row_bytes, tail_bytes);
    }
}
