//! Allocation geometry shared by prompt admission and the actual attention scratch owner.
const planning = @import("attention_plan.zig");
pub const Layout = struct {
    tiles: u32,
    prefix_tiles: u32,
    chunks: u32,
    tail_chunks: u32,
    chunk_rows: usize,
    sizes: [17]usize,
    pub fn init(limits: anytype) Layout {
        const hk: usize = limits.geometry.kv_heads;
        const dim: usize = limits.geometry.dim;
        const tiles = (limits.rows * limits.geometry.group() + 15) / 16 + limits.streams;
        const chunks = @max((limits.keys + 511) / 512, (planning.fine_until + 128 + planning.fine_chunk - 1) / planning.fine_chunk); // fine chunks below fine_until
        const rp: usize = tiles * 16;
        // On tensor units (`shared_prefix`), prompt chains use streaming FlashAttention (zero PO scratch),
        // so `poa/pma/pla` only needs to cover decode/tree rows.
        const prefix_rows = if (limits.shared_prefix) @min(limits.rows, @max(planning.max_rows, limits.streams * 16)) else limits.rows;
        const prefix_tiles: u32 = @intCast((prefix_rows * limits.geometry.group() + 15) / 16 + limits.streams);
        const a: usize = if (limits.shared_prefix) hk * @as(usize, chunks) * (@as(usize, prefix_tiles) * 16) else 0;
        const tail_chunks = if (limits.shared_prefix) 3 else chunks; // a tail of up to 191 keys over 128-key chunks
        const tree_rows = if (limits.shared_prefix) limits.rows else @min(limits.rows, planning.max_rows);
        const chunk_rows = if (limits.shared_prefix) @as(usize, tree_rows) * 16 else @max(@as(usize, tree_rows) * 16, rp);
        const b: usize = hk * @as(usize, tail_chunks) * chunk_rows;
        const sizes = [_]usize{ tiles * 4, rp * 4, limits.rows * planning.node_words * 4, limits.rows * planning.path_width * 4, limits.rows * 4, hk * rp * dim * 2, hk * @as(usize, tree_rows) * 16 * dim * 2, a * dim * 4, a * 4, a * 4, b * dim * 4, b * 4, b * 4, limits.rows * hk * dim * 2, limits.rows * hk * dim * 2, 48, limits.rows * 3 * 4 }; // pick: the scan's flag, then two indirect grids
        return .{ .tiles = tiles, .prefix_tiles = prefix_tiles, .chunks = chunks, .tail_chunks = tail_chunks, .chunk_rows = chunk_rows, .sizes = sizes };
    }
};
