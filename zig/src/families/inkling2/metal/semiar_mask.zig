//! Semi-AR block-causal mask: which rows a pass fills, where they sit, and which keys each of its queries attends.
const c = @import("../semiar_config.zig");

/// Rows one pass fills for a stream: the pending row with its masks, then the block so far with the next masks.
pub fn passRows(pass: u32) usize {
    return if (pass == 0) c.block_size else 2 * c.block_size;
}

/// The position of a pass's row `j`: the pending row's own, or the block so far's, counted from the anchor.
pub fn ropePosition(anchor: i64, pass: u32, j: usize) i64 {
    const base = if (pass == 0) 0 else (@as(usize, pass) - 1) * c.block_size;
    return anchor + @as(i64, @intCast(base + j));
}

/// Rows of an earlier block a pass keeps as committed keys: none until a third pass carries the first block's.
pub fn committedRows(pass: u32) usize {
    return if (pass == 0) 0 else (@as(usize, pass) - 1) * c.block_size;
}

/// Whether query `q_j` of a pass attends key `key`: the context below the anchor, an earlier block, then its own rows.
pub fn canAttend(
    anchor: i64,
    from: i64,
    pass: u32,
    q_j: usize,
    key: usize,
    context: usize,
    lo0: i64,
    window: i64,
) bool {
    const committed = committedRows(pass);
    const here = ropePosition(anchor, pass, q_j);
    const lowest = @max(@as(i64, 0), @max(from, here - (window - 1)));
    if (key < context) {
        const position = lo0 + @as(i64, @intCast(key));
        return position >= lowest and position < anchor;
    }
    if (key < context + committed) return here - (anchor + @as(i64, @intCast(key - context))) < window;
    const own = key - context - committed;
    if (pass == 0) return own < c.block_size;
    if (q_j < c.block_size and own >= c.block_size) return false;
    return own < 2 * c.block_size;
}
